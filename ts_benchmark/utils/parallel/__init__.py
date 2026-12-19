# -*- coding: utf-8 -*-
from typing import Callable, List, NoReturn, Optional, Tuple

from ts_benchmark.utils.design_pattern import Singleton
from ts_benchmark.utils.parallel.base import SharedStorage, TaskResult
from ts_benchmark.utils.parallel.sequential_backend import SequentialBackend

__all__ = ["ParallelBackend", "SharedStorage"]


class ParallelBackend(metaclass=Singleton):
    """Single-process evaluation backend used by the SpadeTS reproduction path."""

    def __init__(self):
        self.backend = None
        self.default_timeout = None

    def init(
        self,
        gpu_devices: Optional[List[int]] = None,
        default_timeout: float = -1,
    ):
        if self.backend is not None:
            raise RuntimeError("Please close the backend before re-initializing")
        self.backend = SequentialBackend(gpu_devices=gpu_devices)
        self.backend.init()
        self.default_timeout = default_timeout

    def schedule(
        self, fn: Callable, args: Tuple, timeout: Optional[float] = None
    ) -> TaskResult:
        if self.backend is None:
            raise RuntimeError("Please initialize the backend before calling schedule")
        if timeout is None:
            timeout = self.default_timeout
        return self.backend.schedule(fn, args, timeout)

    def close(self, force: bool = False):
        if self.backend is not None:
            self.backend.close(force)
            self.backend = None

    @property
    def shared_storage(self) -> SharedStorage:
        return self.backend.shared_storage

    def add_worker_initializer(self, func: Callable) -> NoReturn:
        self.backend.add_worker_initializer(func)

    def execute_on_workers(self, func: Callable) -> NoReturn:
        self.backend.execute_on_workers(func)
