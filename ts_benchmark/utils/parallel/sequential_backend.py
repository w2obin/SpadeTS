import os
import warnings
from collections.abc import Callable
from typing import Any, NoReturn

from ts_benchmark.utils.parallel.base import SharedStorage, TaskResult


class SequentialResult(TaskResult):
    def __init__(self):
        self._result = None

    def result(self) -> Any:
        return self._result

    def put(self, value: Any) -> NoReturn:
        self._result = value


class SequentialSharedStorage(SharedStorage):
    def __init__(self):
        self.storage = {}

    def put(self, name: str, value: Any) -> NoReturn:
        self.storage[name] = value

    def get(self, name: str, default_value: Any = None) -> Any:
        return self.storage.get(name, default_value)


class SequentialBackend:
    def __init__(self, gpu_devices: list[int] | None = None, **kwargs):
        super().__init__()
        self.gpu_devices = gpu_devices if gpu_devices is not None else []
        self.storage = None

    def init(self) -> NoReturn:
        self.storage = SequentialSharedStorage()
        if self.gpu_devices:
            os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, self.gpu_devices))

    def schedule(self, fn: Callable, args: tuple, timeout: float = -1) -> SequentialResult:
        if timeout != -1:
            warnings.warn("timeout is not supported by SequentialBackend, ignoring", stacklevel=2)
        res = SequentialResult()
        res.put(fn(*args))
        return res

    def close(self, force: bool = False):
        pass

    @property
    def shared_storage(self) -> SharedStorage:
        return self.storage

    @property
    def env(self) -> dict:
        return {
            "storage": self.shared_storage,
        }

    def execute_on_workers(self, func: Callable) -> NoReturn:
        func(self.env)

    def add_worker_initializer(self, func: Callable) -> NoReturn:
        pass
