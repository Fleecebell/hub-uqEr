"""设备封装：把「用哪个设备、开不开 AMP、用什么精度」收成一个对象。

    dev = Device.detect()            # 自动选 cuda > mps > cpu
    dev = Device.detect("cpu")
    print(dev)                       # "cuda (NVIDIA GeForce RTX 3070 Ti) · bf16 autocast"
    model = model.to(dev.target)
    with dev.autocast():
        loss = model(**batch).loss
"""
from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Device:
    """一个不可变的设备描述：目标设备 + 混合精度策略。"""
    target: torch.device
    amp: bool = False
    amp_dtype: torch.dtype = torch.float32

    # ---------------- 构造 ---------------- #
    @classmethod
    def detect(cls, prefer: str | None = None) -> "Device":
        """优先用显式指定的设备，否则依次尝试 cuda / mps / cpu。"""
        target = torch.device(prefer) if prefer else cls._auto()
        return cls(target, *cls._amp_policy(target))

    @staticmethod
    def _auto() -> torch.device:
        if torch.cuda.is_available():
            return torch.device("cuda")
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    @staticmethod
    def _amp_policy(target: torch.device) -> tuple[bool, torch.dtype]:
        """只有 CUDA 开 autocast。

        MPS 不开：torch 2.2 的 MPS 后端不支持 bf16，fp16 又容易出 NaN；
        CPU 不开：没有加速收益。
        """
        if target.type == "cuda":
            return True, torch.bfloat16
        return False, torch.float32

    # ---------------- 属性 ---------------- #
    @property
    def type(self) -> str:
        return self.target.type

    @property
    def is_cuda(self) -> bool:
        return self.target.type == "cuda"

    @property
    def weights_dtype(self) -> torch.dtype:
        """权重加载精度：统一 fp32，混合精度交给 autocast。"""
        return torch.float32

    def describe(self) -> str:
        if self.is_cuda:
            name = torch.cuda.get_device_name(self.target)
            prec = f"{self.amp_dtype} autocast" if self.amp else "fp32"
            return f"cuda ({name}) · {prec}"
        return f"{self.type} · fp32"

    # ---------------- 便捷方法 ---------------- #
    def to(self, obj):
        """把模型 / 张量搬到当前设备。"""
        return obj.to(self.target)

    def autocast(self):
        """混合精度上下文；不需要时是空操作。"""
        return torch.autocast(device_type=self.target.type,
                              dtype=self.amp_dtype, enabled=self.amp)

    def __str__(self) -> str:
        return self.describe()


if __name__ == "__main__":
    for prefer in (None, "cpu"):
        d = Device.detect(prefer)
        print(f"{prefer or 'auto':>5} -> {d}  |  target={d.target}  amp={d.amp}")
