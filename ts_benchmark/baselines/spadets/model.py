import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class SpadeTS_Backbone(nn.Module):
    def __init__(self, dim, cycle, head, bias_init_scale=0.02):
        super(SpadeTS_Backbone, self).__init__()
        self.dim = dim
        self.attn = SpadeTS_Attention(dim, cycle, head, bias_init_scale=bias_init_scale)
        self.ffn = SwiGLU_FFN(dim, dim)

        self.attn_norm = RMSNorm(dim, bias=True)
        self.ffn_norm = RMSNorm(dim, bias=True)

    def forward(self, x):
        x = self.attn(self.attn_norm(x)) + x
        x = self.ffn(self.ffn_norm(x)) + x
        return x 

class SpadeTS_Attention(nn.Module):
    def __init__(self, dim, cycle=24, head=4, bias_init_scale=0.02):
        super(SpadeTS_Attention, self).__init__()
        # self.dim = dim
        self.head_num = head
        self.head_dim = dim // head
        assert dim % head == 0, "dim must be divisible by head"
        self.transformation = nn.Sequential(
                                nn.Linear(dim, 3*dim),
                                nn.Unflatten(dim=-1, unflattened_size=(self.head_num, 3*self.head_dim))
                            )
        self.outer = nn.Sequential(
                                nn.Flatten(start_dim=-2, end_dim=-1),
                                nn.Linear(dim, dim)
                            )

        # The rank-1 factors a1@a2 and b1@b2 must not be initialized at zero:
        # the gradient of each factor is proportional to the other factor, so
        # zero init is a gradient-deadlock fixed point.  A small random init
        # breaks the symmetry and makes the periodic delay center learnable.
        s = bias_init_scale
        _bias_init = lambda shp: torch.randn(shp) * s
        self.a_1 = nn.Parameter(_bias_init((1, cycle)))
        self.a_2 = nn.Parameter(_bias_init((cycle, 1)))
        self.b_1 = nn.Parameter(_bias_init((1, cycle)))
        self.b_2 = nn.Parameter(_bias_init((cycle, 1)))
        # kappa = exp(self.kappa_log) with kappa(0) = 1.
        self.kappa_log = nn.Parameter(torch.zeros(()))
        self.cycle = cycle

        distance = torch.abs(torch.arange(cycle).unsqueeze(1) - torch.arange(cycle).unsqueeze(0))
        self.diff = nn.Parameter(torch.abs(torch.min(distance%cycle, (-distance)%cycle)).float(),
                                 requires_grad=False)
        self.norm = self.head_dim**(-0.5)
    def forward(self, x): 
        query, key, value = torch.chunk(self.transformation(x), 3, dim=-1)
        attention = torch.softmax((query.transpose(1, 2)@key.permute(0, 2, 3, 1)*self.norm + torch.log(self.func())), 
                                  dim=-1) @ value.transpose(1, 2)
        return self.outer(attention.transpose(1, 2))  # -> (B*C, T_C, D)
    
    def func(self):
        a = torch.sigmoid((self.a_1 @ self.a_2))
        b = torch.sigmoid((self.b_1 @ self.b_2)) * self.cycle
        kappa = torch.exp(self.kappa_log)
        return 1 / (1 + torch.exp(a * (self.diff - b))) + kappa * torch.exp(-self.diff) / (1 + torch.exp(a * b))

class SwiGLU_FFN(nn.Module):
    def __init__(self, dim_in, dim_out, expand_ratio=4, dropout=0.3):
        super(SwiGLU_FFN, self).__init__()
        self.W1 = nn.Linear(dim_in, expand_ratio*dim_in)
        self.W2 = nn.Linear(dim_in, expand_ratio*dim_in)
        self.W3 = nn.Linear(expand_ratio*dim_in, dim_out)
        
        self.dropout =  nn.Dropout(dropout)
        
    def forward(self, x):
        return self.W3(self.dropout(F.silu(self.W1(x)) * self.W2(x)))


class RMSNorm(nn.Module):
    def __init__(self, d, p=-1., eps=1e-8, bias=False):
        super(RMSNorm, self).__init__()

        self.eps = eps
        self.d = d
        self.p = p
        self.bias = bias

        self.scale = nn.Parameter(torch.ones(d))
        self.register_parameter("scale", self.scale)

        if self.bias:
            self.offset = nn.Parameter(torch.zeros(d))
            self.register_parameter("offset", self.offset)

    def forward(self, x):
        if self.p < 0. or self.p > 1.:
            norm_x = x.norm(2, dim=-1, keepdim=True)
            d_x = self.d
        else:
            partial_size = int(self.d * self.p)
            partial_x, _ = torch.split(x, [partial_size, self.d - partial_size], dim=-1)

            norm_x = partial_x.norm(2, dim=-1, keepdim=True)
            d_x = partial_size

        rms_x = norm_x * d_x ** (-1. / 2)
        x_normed = x / (rms_x + self.eps)

        if self.bias:
            return self.scale * x_normed + self.offset

        return self.scale * x_normed



class SoftVariableGrouping(nn.Module):
    """Learnable soft assignment from N variables to G latent groups."""

    def __init__(self, num_variables, num_groups, temperature=1.0):
        super().__init__()
        self.num_variables = num_variables
        self.num_groups = num_groups
        self.temperature = temperature
        self.assignment_logits = nn.Parameter(
            torch.randn(num_variables, num_groups) * 0.01
        )

    def forward(self, H):
        # H: [B, N, p, d] -> X_g: [B, G, p, d], S: [N, G]
        S = F.softmax(self.assignment_logits / self.temperature, dim=-1)
        X_g = torch.einsum('bnpd,ng->bgpd', H, S)
        return X_g, S


class PropagationDelayGraphLearning(nn.Module):
    """FFT lag search and signed-delay reweighting on group-phase tokens.

    Inputs are group-level tokens with shape [B, G, p, d].  The output is a
    dense group-phase adjacency with shape [B, G, G, p, p].
    """

    def __init__(self, num_groups, d_model, num_patches, top_k_lags,
                 d_e=16, d_a=16):
        super().__init__()
        self.num_groups = num_groups
        self.d_model = d_model
        self.num_patches = num_patches
        self.top_k_lags = min(top_k_lags, num_patches - 1)
        self.d_e = d_e
        self.d_a = d_a

        self.E_Ni = nn.Parameter(torch.randn(num_groups, d_e) * 0.02)
        self.E_Ne = nn.Parameter(torch.randn(num_groups, d_e) * 0.02)
        self.E_P = nn.Parameter(torch.randn(num_patches, d_e) * 0.02)

        # Linear projections act on the hidden dimension of each phase token.
        self.W_Q = nn.Linear(d_model, d_a)
        self.W_K = nn.Linear(d_model, d_a)

        n_idx = torch.arange(num_patches).unsqueeze(1)
        m_idx = torch.arange(num_patches).unsqueeze(0)
        # delta[u, v] = v - u, i.e. target phase minus source phase.
        delta = (m_idx - n_idx).float().clamp(min=0)
        self.register_buffer('delta', delta)

    def forward(self, X_g):
        C = self.compute_cross_correlation_graph(X_g)
        Lambda = self.compute_decay_weights(X_g)
        return C * Lambda

    def compute_cross_correlation_graph(self, X_g):
        # Paper: r_{u,v} = IFFT(FFT(H_v) * conj(FFT(H_u))).
        B, G, P, _ = X_g.shape
        X_phase = X_g.mean(dim=-1)                 # [B, G, P]
        X_fft = torch.fft.rfft(X_phase, dim=-1)    # [B, G, F]
        # Output axes are [source u, target v]:
        # r_uv = IFFT(FFT(H_v) * conj(FFT(H_u))).
        X_fft_u = X_fft.unsqueeze(2)               # [B, G, 1, F]
        X_fft_v = X_fft.unsqueeze(1)               # [B, 1, G, F]
        cross_spec = X_fft_v * torch.conj(X_fft_u)  # [B, G(u), G(v), F]
        corr_all = torch.fft.irfft(cross_spec, n=P, dim=-1)

        corr_abs = corr_all.abs()
        corr_abs[..., 0] = 0.0
        K = min(self.top_k_lags, P - 1)
        _, top_k_indices = corr_abs.topk(K, dim=-1)

        lag_indicator = torch.zeros(B, G, G, P, device=X_g.device)
        lag_indicator.scatter_(-1, top_k_indices, 1.0)

        diff_int = self.delta.long().view(-1)
        upper_mask = (self.delta > 0).float()
        C = lag_indicator[..., diff_int].view(B, G, G, P, P)
        C = C * upper_mask.view(1, 1, P, P)
        return C

    def compute_decay_weights(self, X_g):
        B, G, P, _ = X_g.shape

        E_i = self.E_Ni.unsqueeze(1) + self.E_P.unsqueeze(0)
        E_e = self.E_Ne.unsqueeze(1) + self.E_P.unsqueeze(0)

        beta_e = torch.sigmoid(torch.einsum('gpe,hqe->ghpq', E_e, E_e))
        beta_i = torch.sigmoid(torch.einsum('gpe,hqe->ghpq', E_i, E_i))

        Q = self.W_Q(X_g)
        K = self.W_K(X_g)
        alpha = torch.einsum('bgpa,bhqa->bghpq', Q, K) / (self.d_a ** 0.5)
        alpha = torch.sigmoid(alpha)

        delta = self.delta.unsqueeze(0).unsqueeze(0)  # [1, 1, p, p]
        excitatory = torch.exp(-beta_e * delta).unsqueeze(0)
        inhibitory = torch.exp(-beta_i * delta).unsqueeze(0)
        return F.relu(excitatory - (1.0 - alpha) * inhibitory)


class GroupDelayMessagePassing(nn.Module):
    """Message passing on a group-phase graph.

    The adjacency is row-normalized as in the paper.  Each layer performs
    normalized neighbourhood aggregation followed by an MLP and residual add.
    """

    def __init__(self, d_model, num_patches, dropout=0.0, num_layers=1,
                 use_prenorm=False):
        super().__init__()
        self.d_model = d_model
        self.num_patches = num_patches
        self.num_layers = num_layers
        self.use_prenorm = use_prenorm

        self.theta = nn.ParameterList([
            nn.Parameter(torch.empty(d_model, d_model))
            for _ in range(num_layers)
        ])
        for theta in self.theta:
            nn.init.xavier_uniform_(theta)

        self.mlps = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_model, d_model),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            for _ in range(num_layers)
        ])
        self.dropout = nn.Dropout(dropout)

        if use_prenorm:
            self.pre_norms = nn.ModuleList(
                [RMSNorm(d_model) for _ in range(num_layers)]
            )
            self.post_norms = nn.ModuleList(
                [RMSNorm(d_model) for _ in range(num_layers)]
            )

    def forward(self, H_g, A):
        B, G, P, d = H_g.shape
        A_flat = A.permute(0, 2, 4, 1, 3).reshape(B, G * P, G * P)
        degree = A_flat.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        A_flat = A_flat / degree

        for layer in range(self.num_layers):
            H_in = self.pre_norms[layer](H_g) if self.use_prenorm else H_g
            H_flat = H_in.reshape(B, G * P, d)
            M = torch.bmm(A_flat, H_flat) @ self.theta[layer]
            M = M.reshape(B, G, P, d)
            M = self.dropout(F.relu(self.mlps[layer](M)))
            H_new = H_g + M
            H_g = self.post_norms[layer](H_new) if self.use_prenorm else H_new
        return H_g


class SpadeTSGNN(nn.Module):
    """Group-level propagation delay graph module from the paper."""

    def __init__(self, enc_in, periodic, dim, num_groups_list=(3,),
                 top_k_lags=5, d_e=16, d_a=16, dropout=0.1, num_layers=1,
                 use_prenorm=False):
        super().__init__()
        num_groups_list = list(num_groups_list) or [max(1, enc_in // 2)]
        self.num_groups = int(num_groups_list[0])
        self.grouping = SoftVariableGrouping(enc_in, self.num_groups)
        self.graph_learning = PropagationDelayGraphLearning(
            self.num_groups, d_model=dim, num_patches=periodic,
            top_k_lags=top_k_lags, d_e=d_e, d_a=d_a,
        )
        self.message_passing = GroupDelayMessagePassing(
            dim, num_patches=periodic, dropout=dropout,
            num_layers=num_layers, use_prenorm=use_prenorm,
        )
        self.out_proj = nn.Sequential(
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, H):
        # H: [B, N, p, d] -> group messages -> variable-level residual update.
        X_g, S = self.grouping(H)
        A = self.graph_learning(X_g)
        Z_g = self.message_passing(X_g, A)
        Z_inter = torch.einsum('ng,bgpd->bnpd', S, Z_g)
        Z_inter = self.out_proj(Z_inter)
        return H + Z_inter


class SpadeTS(nn.Module):
    """
    Normalization-Linear
    """

    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.channels = configs.enc_in
        self.dim = configs.d_model
        self.norm = RevIN(self.channels, eps=1e-5, affine=True)
        self.periodic = configs.periodic
        self.head = configs.head
        self.periodic_index = nn.Parameter(torch.arange(0, self.periodic), requires_grad=False)
        self.periodic_num = math.ceil(self.seq_len/self.periodic)
        self.layers = getattr(configs, "d_layers", 1)
        self.if_bias = configs.bias
        self.if_cias = configs.cias
        # Number of leading positions to pad so that T_p * p >= seq_len and
        # the last observed timestamp remains at the end of the sequence.
        self.padding_num = self.periodic_num * self.periodic - self.seq_len

        # Ablation flag: when False, use natural phase order instead of the
        # backward phase order defined in the paper.
        self.periodic_reshape = getattr(configs, 'periodic_reshape', True)
        self.input = nn.Linear(self.periodic_num, self.dim)
        if self.if_bias:
            self.bias = nn.Parameter(torch.empty(1, self.channels, 1, self.dim))
            nn.init.xavier_normal_(self.bias)
        if self.if_cias:
            self.fixed_phase = getattr(configs, 'fixed_phase', False)
            if self.fixed_phase:
                # Ablation: fixed sinusoidal phase embedding (not learnable).
                pos = torch.arange(self.periodic).unsqueeze(1).float()
                div = torch.exp(torch.arange(0, self.dim, 2).float() * (-math.log(10000.0) / self.dim))
                pe = torch.zeros(self.periodic, self.dim)
                pe[:, 0::2] = torch.sin(pos * div)
                pe[:, 1::2] = torch.cos(pos * div)
                self.register_buffer('cias', pe)
            else:
                self.cias = nn.Parameter(torch.empty(self.periodic, self.dim))
                nn.init.xavier_normal_(self.cias)
        self.output = nn.Sequential(
                nn.Flatten(start_dim=-2, end_dim=-1),
                nn.Linear(self.dim*self.periodic, self.pred_len),
                )
        self.SpadeTS_Backbone = nn.Sequential(*[
            SpadeTS_Backbone(self.dim, self.periodic, self.head,
                          bias_init_scale=getattr(configs, 'bias_init_scale', 0.02))
            for _ in range(self.layers)
            ])

        self.use_gnn = getattr(configs, 'use_gnn', False)
        if self.use_gnn:
            num_groups_list = getattr(configs, 'num_groups_list', [3])
            top_k_lags = getattr(configs, 'top_k_lags', 5)
            d_e = getattr(configs, 'd_e', 16)
            d_a = getattr(configs, 'd_a', 16)
            gnn_dropout = getattr(configs, 'gnn_dropout', 0.1)
            gnn_num_layers = getattr(configs, 'gnn_num_layers', 1)
            gnn_use_prenorm = getattr(configs, 'gnn_use_prenorm', False)
            self.gnn = SpadeTSGNN(
                enc_in=self.channels, periodic=self.periodic, dim=self.dim,
                num_groups_list=num_groups_list, top_k_lags=top_k_lags,
                d_e=d_e, d_a=d_a, dropout=gnn_dropout,
                num_layers=gnn_num_layers, use_prenorm=gnn_use_prenorm,
            )
            for m in self.gnn.modules():
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)

    def _phase_tokenize(self, x, periodic_position):
        """Build an absolute-calendar phase grid.

        x: [B, C, T], periodic_position: [B, 1] with the calendar phase of
        the last observed timestamp.  Returns [B, C, p, T_p].  Grid slot
        [n, phi, :] contains the history of variable n at absolute phase phi,
        ordered from older to newer cycles.  Missing leading cycles are
        zero-padded so that the most recent observation is always last.
        """
        B, C, T = x.shape
        p = self.periodic
        tp = self.periodic_num

        if not self.periodic_reshape:
            # Ablation path: keep contiguous patches instead of calendar-
            # aligned phases.
            if self.padding_num:
                x = F.pad(x, (self.padding_num, 0))
            return x.reshape(B, C, tp, p).transpose(-1, -2)

        tau = periodic_position.to(device=x.device).long().view(B, 1)
        time_idx = torch.arange(T, device=x.device).unsqueeze(0)
        phases = (tau - (T - 1 - time_idx)) % p          # [B, T]
        one_hot = F.one_hot(phases, num_classes=p).float()
        counts = one_hot.sum(dim=1).long()               # [B, p]
        rank = one_hot.cumsum(dim=1).gather(
            2, phases.unsqueeze(-1)
        ).squeeze(-1).long() - 1                         # [B, T]

        grid = x.new_zeros(B, C, p, tp)
        for b in range(B):
            phase_b = phases[b]                          # [T]
            dest_b = tp - counts[b].gather(0, phase_b) + rank[b]
            grid[b, :, phase_b, dest_b] = x[b]

        # Reorder rows from absolute calendar phase to the paper's backward
        # token order: token i carries phase phi_i = (tau - i) mod p.
        phase_idx = (tau - torch.arange(p, device=x.device).unsqueeze(0)) % p
        phase_idx = phase_idx.unsqueeze(1).unsqueeze(-1).expand(-1, C, -1, tp)
        return torch.gather(grid, 2, phase_idx)

    def encoder(self, x, periodic_position=None):
        B = x.shape[0]
        if periodic_position is None:
            periodic_position = torch.zeros(B, 1, dtype=torch.long, device=x.device)
        x = self.norm(x, mode='norm').permute(0, 2, 1)  # [B, C, T]
        x = self._phase_tokenize(x, periodic_position)
        x = self.input(x) + self._ias(self.periodic, periodic_position)

        if self.use_gnn:
            x = self.gnn(x)

        x = self.SpadeTS_Backbone(x.reshape(-1, self.periodic, self.dim))
        x = self.output(x)
        x = self.norm(x.reshape(-1, self.channels, self.pred_len).permute(0, 2, 1),
                           mode='denorm')
        return x

    def _calendar_phase(self, marks):
        """Map the last timestamp's time features to the periodic phase index.

        The time-feature layout follows ts_benchmark's timefeatures.py:
        hourly: [hour, weekday, monthday, yearday];
        second/minute: [second, minute, hour, weekday, monthday, yearday];
        daily: [weekday, monthday, yearday];
        weekly: [monthday, weekofyear].
        """
        f = marks.shape[-1]

        def scaled(idx, size):
            value = torch.round((marks[:, idx] + 0.5) * (size - 1)).long()
            return value.clamp(min=0, max=size - 1)

        # ts_benchmark's time_features layout depends on the sampling
        # frequency, not just on the number of columns:
        #   second: [second, minute, hour, weekday, monthday, yearday]
        #   minute: [minute, hour, weekday, monthday, yearday]
        #   hour:   [hour, weekday, monthday, yearday]
        #   day:    [weekday, monthday, yearday]
        #   week:   [monthday, weekofyear]
        if f == 6:
            minute_idx, hour_idx = 1, 2
        elif f == 5:
            minute_idx, hour_idx = 0, 1
        elif f == 4:
            minute_idx, hour_idx = None, 0
        else:
            minute_idx = hour_idx = None

        if self.periodic == 24:
            if hour_idx is None:
                return torch.zeros(marks.shape[0], 1, dtype=torch.long, device=marks.device)
            return scaled(hour_idx, 24).unsqueeze(-1)

        if self.periodic in (96, 144, 288):
            if minute_idx is None or hour_idx is None:
                return torch.zeros(marks.shape[0], 1, dtype=torch.long, device=marks.device)
            minute = scaled(minute_idx, 60)
            hour = scaled(hour_idx, 24)
            per_hour, step = {96: (4, 15), 144: (6, 10), 288: (12, 5)}[self.periodic]
            slot = torch.div(minute, step, rounding_mode='floor')
            return ((hour * per_hour + slot) % self.periodic).unsqueeze(-1)

        if self.periodic == 12:
            if minute_idx is None:
                return torch.zeros(marks.shape[0], 1, dtype=torch.long, device=marks.device)
            minute = scaled(minute_idx, 60)
            return (torch.div(minute, 5, rounding_mode='floor') % 12).unsqueeze(-1)

        if self.periodic == 7:
            if f == 6:
                day_idx = 3
            elif f == 5:
                day_idx = 2
            elif f == 4:
                day_idx = 1
            elif f == 3:
                day_idx = 0
            else:
                return torch.zeros(marks.shape[0], 1, dtype=torch.long, device=marks.device)
            return scaled(day_idx, 7).unsqueeze(-1)

        if self.periodic == 52:
            if f == 6:
                week_idx = 5
            elif f == 5:
                week_idx = 4
            elif f == 4:
                week_idx = 3
            elif f == 3:
                week_idx = 2
            elif f == 2:
                week_idx = 1
            else:
                return torch.zeros(marks.shape[0], 1, dtype=torch.long, device=marks.device)
            return (scaled(week_idx, self.periodic) % self.periodic).unsqueeze(-1)

        # Generic fallback: use the first phase-like feature if no calendar
        # mapping is known.  This is deliberately explicit rather than silently
        # using an unrelated time feature.
        return torch.zeros(marks.shape[0], 1, dtype=torch.long, device=marks.device)

    def _ias(self, p, periodic_position):
        out = 0
        if self.if_cias:
            if getattr(self, 'periodic_reshape', True):
                c_index = (periodic_position - self.periodic_index.unsqueeze(0)) % p  # calendar-phase aligned
            else:
                # w/o Periodic Reshape: no calendar-phase lookup — every token gets
                # the same position-independent bias (vanilla contiguous patches).
                c_index = torch.zeros_like(periodic_position)
            cias = self.cias[c_index.long()].unsqueeze(1)
            out = out + cias
        if self.if_bias:
            out = out + self.bias
        return out


    def forecast(self, x_enc, periodic_position):
        return self.encoder(x_enc, periodic_position)

    def forward(self, x_enc, x_mark_enc, x_dec=None, x_mark_dec=None, mask=None):
        periodic_position = self._calendar_phase(x_mark_enc[:, -1, :])
        return self.forecast(x_enc, periodic_position)[:, -self.pred_len :, :]


class RevIN(nn.Module):
    def __init__(self, num_features: int, eps=1e-5, affine=True):
        """
        :param num_features: the number of features or channels
        :param eps: a value added for numerical stability
        :param affine: if True, RevIN has learnable affine parameters
        """
        super(RevIN, self).__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        if self.affine:
            self._init_params()

    def forward(self, x, mode:str):
        if mode == 'norm':
            self._get_statistics(x)
            x = self._normalize(x)
        elif mode == 'denorm':
            x = self._denormalize(x)
        else: raise NotImplementedError
        return x

    def _init_params(self):
        # initialize RevIN params: (C,)
        self.affine_weight = nn.Parameter(torch.ones(self.num_features))
        self.affine_bias = nn.Parameter(torch.zeros(self.num_features))

    def _get_statistics(self, x):
        dim2reduce = tuple(range(1, x.ndim-1))
        self.mean = torch.mean(x, dim=dim2reduce, keepdim=True).detach()
        self.stdev = torch.sqrt(torch.var(x, dim=dim2reduce, keepdim=True, unbiased=False) + self.eps).detach()

    def _normalize(self, x):
        x = x - self.mean
        x = x / self.stdev
        if self.affine:
            x = x * self.affine_weight
            x = x + self.affine_bias
        return x

    def _denormalize(self, x):
        if self.affine:
            x = x - self.affine_bias
            x = x / (self.affine_weight + self.eps*self.eps)
        x = x * self.stdev
        x = x + self.mean
        return x
