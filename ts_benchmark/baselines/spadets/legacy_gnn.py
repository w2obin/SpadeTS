"""Pre-alignment multi-scale propagation-delay graph.

This module is retained as an explicitly selected ablation variant.  It mirrors
the graph implementation that produced the legacy Table 2 snapshot and is not
used by the default group-level implementation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class LegacyRMSNorm(nn.Module):
    def __init__(self, d, p=-1.0, eps=1e-8, bias=False):
        super().__init__()
        self.eps = eps
        self.d = d
        self.p = p
        self.bias = bias
        self.scale = nn.Parameter(torch.ones(d))
        if self.bias:
            self.offset = nn.Parameter(torch.zeros(d))

    def forward(self, x):
        if self.p < 0.0 or self.p > 1.0:
            norm_x = x.norm(2, dim=-1, keepdim=True)
            d_x = self.d
        else:
            partial_size = int(self.d * self.p)
            partial_x, _ = torch.split(x, [partial_size, self.d - partial_size], dim=-1)
            norm_x = partial_x.norm(2, dim=-1, keepdim=True)
            d_x = partial_size

        rms_x = norm_x * d_x ** (-1.0 / 2)
        x_normed = x / (rms_x + self.eps)
        if self.bias:
            return self.scale * x_normed + self.offset
        return self.scale * x_normed


class LegacyMultiScaleGrouping(nn.Module):
    def __init__(self, num_scales, num_groups_list, enc_in):
        super().__init__()
        self.num_scales = num_scales
        self.num_groups_list = list(num_groups_list)
        self.enc_in = enc_in
        self.assignment_logits = nn.ParameterList()
        num_prev = enc_in
        for s in range(1, num_scales):
            num_groups = (
                self.num_groups_list[s - 1]
                if s - 1 < len(self.num_groups_list)
                else max(1, num_prev // 2)
            )
            self.assignment_logits.append(nn.Parameter(torch.randn(num_prev, num_groups) * 0.01))
            num_prev = num_groups

    def get_assignment_matrices(self, temperature=1.0, hard=False):
        matrices = []
        for logits in self.assignment_logits:
            soft_assign = F.softmax(logits / temperature, dim=-1)
            if hard:
                hard_assign = torch.zeros_like(soft_assign)
                hard_assign.scatter_(1, soft_assign.argmax(dim=-1, keepdim=True), 1.0)
                assign = hard_assign - soft_assign.detach() + soft_assign
            else:
                assign = soft_assign
            matrices.append(assign)
        return matrices


class LegacyScaleSpecificLeadLagGraphLearning(nn.Module):
    def __init__(
        self,
        scale,
        num_groups,
        patch_len,
        num_patches,
        top_k_lags,
        d_e,
        d_a=16,
        dropout=0.0,
    ):
        super().__init__()
        self.scale = scale
        self.num_groups = num_groups
        self.patch_len = patch_len
        self.num_patches = num_patches
        self.top_k_lags = min(top_k_lags, num_patches - 1)
        self.d_e = d_e
        self.d_a = d_a

        self.E_Ni = nn.Parameter(torch.randn(num_groups, d_e) * 0.02)
        self.E_Ne = nn.Parameter(torch.randn(num_groups, d_e) * 0.02)
        self.E_P = nn.Parameter(torch.randn(num_patches, d_e) * 0.02)
        self.W_Q = nn.Linear(patch_len, d_a)
        self.W_K = nn.Linear(patch_len, d_a)

        n_idx = torch.arange(num_patches).unsqueeze(1)
        m_idx = torch.arange(num_patches).unsqueeze(0)
        delta = (m_idx - n_idx).float().clamp(min=0)
        self.register_buffer("delta", delta)

    def forward(self, X_s):
        corr = self.compute_cross_correlation_graph(X_s)
        decay = self.compute_decay_weights(X_s)
        return corr.unsqueeze(0) * decay

    def compute_cross_correlation_graph(self, X_s):
        _, num_nodes, num_patches, _ = X_s.shape
        x_pooled = X_s.mean(dim=-1).mean(dim=0)
        x_fft = torch.fft.rfft(x_pooled, dim=-1)
        cross_spec = x_fft.unsqueeze(0) * torch.conj(x_fft).unsqueeze(1)
        corr_all = torch.fft.irfft(cross_spec, n=num_patches, dim=-1)

        corr_abs = corr_all.abs()
        corr_abs[:, :, 0] = 0.0
        k = min(self.top_k_lags, num_patches - 1)
        _, top_k_indices = corr_abs.topk(k, dim=-1)

        lag_indicator = torch.zeros(num_nodes, num_nodes, num_patches, device=X_s.device)
        lag_indicator.scatter_(2, top_k_indices, 1.0)
        diff_int = self.delta.long()
        upper_mask = (self.delta > 0).float()
        corr = lag_indicator[:, :, diff_int.view(-1)].view(
            num_nodes, num_nodes, num_patches, num_patches
        )
        return corr * upper_mask.unsqueeze(0).unsqueeze(0)

    def compute_decay_weights(self, X_s):
        _, _num_nodes, _num_patches, _ = X_s.shape

        e_i = self.E_Ni.unsqueeze(1) + self.E_P.unsqueeze(0)
        e_e = self.E_Ne.unsqueeze(1) + self.E_P.unsqueeze(0)
        beta_e = torch.sigmoid(torch.einsum("npe,mqe->nmpq", e_e, e_e))
        beta_i = torch.sigmoid(torch.einsum("npe,mqe->nmpq", e_i, e_i))

        q = self.W_Q(X_s)
        k = self.W_K(X_s)
        alpha = torch.einsum("bnpa,bmqa->bnmpq", q, k) / (self.d_a**0.5)
        alpha = torch.sigmoid(alpha)

        delta = self.delta.unsqueeze(0).unsqueeze(0)
        excitatory = torch.exp(-beta_e * delta).unsqueeze(0)
        inhibitory = torch.exp(-beta_i * delta).unsqueeze(0)
        return F.relu(excitatory - (1.0 - alpha) * inhibitory)


class LegacyHierarchicalLeadLagMessagePassing(nn.Module):
    def __init__(
        self,
        num_scales,
        d_model,
        num_patches,
        dropout=0.0,
        num_layers=1,
        use_prenorm=False,
        use_patch_pe=False,
    ):
        super().__init__()
        self.num_scales = num_scales
        self.d_model = d_model
        self.num_patches = num_patches
        self.num_layers = num_layers
        self.use_prenorm = use_prenorm
        self.use_patch_pe = use_patch_pe

        self.mlps = nn.ModuleList([nn.Identity() for _ in range(num_scales)])
        if use_patch_pe:
            self.patch_pos_embed = nn.ParameterList(
                [
                    nn.Parameter(torch.randn(1, 1, num_patches, d_model) * 0.02)
                    for _ in range(num_scales)
                ]
            )

        self.theta = nn.ModuleList(
            [
                nn.ParameterList(
                    [nn.Parameter(torch.empty(d_model, d_model)) for _ in range(num_scales)]
                )
                for _ in range(num_layers)
            ]
        )
        for layer_theta in self.theta:
            for theta in layer_theta:
                nn.init.xavier_uniform_(theta)

        self.theta_update = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(d_model * 2, d_model),
                    nn.GELU(),
                    nn.Dropout(dropout),
                )
                for _ in range(num_layers)
            ]
        )

        if use_prenorm:
            self.pre_norms = nn.ModuleList([LegacyRMSNorm(d_model) for _ in range(num_layers)])
            self.post_norms = nn.ModuleList([LegacyRMSNorm(d_model) for _ in range(num_layers)])
        self.msg_dropout = nn.Dropout(dropout)

    def forward(self, x_multi_scale, a_multi_scale, assignment_matrices):
        h_multi_scale = []
        for s in range(self.num_scales):
            h_s = self.mlps[s](x_multi_scale[s])
            if self.use_patch_pe:
                h_s = h_s + self.patch_pos_embed[s]
            h_multi_scale.append(h_s)

        for layer in range(self.num_layers):
            h_input = (
                self.pre_norms[layer](h_multi_scale[0]) if self.use_prenorm else h_multi_scale[0]
            )
            m_intra = self._aggregate(h_input, a_multi_scale[0], layer, 0)

            m_inter = torch.zeros_like(m_intra)
            _, num_patches, _ = h_multi_scale[0].shape[1:]
            for s in range(1, self.num_scales):
                h_s = h_multi_scale[s]
                a_s = a_multi_scale[s]
                m_s = self._aggregate(h_s, a_s, layer, s)
                m_s_pooled = m_s.mean(dim=2)

                s_cum = assignment_matrices[0]
                for ell in range(1, s):
                    s_cum = s_cum @ assignment_matrices[ell]
                s_cum = s_cum.to(h_s.device)
                m_s_to_0 = torch.einsum("ij,bjd->bid", s_cum, m_s_pooled)
                group_sizes = s_cum.sum(dim=1, keepdim=True).clamp(min=1)
                m_s_to_0 = m_s_to_0 / group_sizes.unsqueeze(0)
                m_inter = m_inter + m_s_to_0.unsqueeze(2).expand(-1, -1, num_patches, -1)

            m = self.msg_dropout(F.relu(m_intra + m_inter))
            h_0 = h_multi_scale[0]
            h_new = self.theta_update[layer](torch.cat([h_0, m], dim=-1))
            if self.use_prenorm:
                h_multi_scale[0] = self.post_norms[layer](h_new + h_0)
            else:
                h_multi_scale[0] = h_new + h_0

        return h_multi_scale[0]

    def _aggregate(self, h_s, a_s, layer, scale):
        batch, num_nodes, num_patches, dim = h_s.shape
        a_flat = a_s.permute(0, 2, 4, 1, 3).reshape(
            batch, num_nodes * num_patches, num_nodes * num_patches
        )
        h_flat = h_s.reshape(batch, num_nodes * num_patches, dim)
        m = torch.bmm(a_flat, h_flat)
        m = m @ self.theta[layer][scale]
        return m.reshape(batch, num_nodes, num_patches, dim)


class LegacySpadeTSGNN(nn.Module):
    """Multi-scale variable/group delay graph used by the legacy snapshot."""

    def __init__(
        self,
        enc_in,
        periodic,
        dim,
        num_scales=2,
        num_groups_list=(3,),
        top_k_lags=5,
        d_e=16,
        d_a=16,
        dropout=0.1,
        num_layers=1,
        use_prenorm=False,
        use_patch_pe=False,
    ):
        super().__init__()
        self.num_scales = num_scales
        num_groups_list = list(num_groups_list)
        self.multi_scale_grouping = LegacyMultiScaleGrouping(num_scales, num_groups_list, enc_in)

        self.num_groups_at_scale = [enc_in]
        num_prev = enc_in
        for s in range(1, num_scales):
            num_groups = (
                num_groups_list[s - 1] if s - 1 < len(num_groups_list) else max(1, num_prev // 2)
            )
            self.num_groups_at_scale.append(num_groups)
            num_prev = num_groups

        self.sill_gl_modules = nn.ModuleList(
            [
                LegacyScaleSpecificLeadLagGraphLearning(
                    s,
                    self.num_groups_at_scale[s],
                    patch_len=dim,
                    num_patches=periodic,
                    top_k_lags=top_k_lags,
                    d_e=d_e,
                    d_a=d_a,
                    dropout=dropout,
                )
                for s in range(num_scales)
            ]
        )
        self.hill_mp = LegacyHierarchicalLeadLagMessagePassing(
            num_scales,
            dim,
            num_patches=periodic,
            dropout=dropout,
            num_layers=num_layers,
            use_prenorm=use_prenorm,
            use_patch_pe=use_patch_pe,
        )

    def forward(self, h_embed):
        assignments = self.multi_scale_grouping.get_assignment_matrices(temperature=1.0, hard=False)
        x_multi_scale = []
        a_multi_scale = []
        for s in range(self.num_scales):
            if s > 0:
                s_cum = assignments[0]
                for ell in range(1, s):
                    s_cum = s_cum @ assignments[ell]
                s_cum = s_cum.to(h_embed.device)
                x_s = torch.einsum("bcpd,cg->bgpd", h_embed, s_cum)
            else:
                x_s = h_embed
            x_multi_scale.append(x_s)
            a_multi_scale.append(self.sill_gl_modules[s](x_s))
        return self.hill_mp(x_multi_scale, a_multi_scale, assignments)
