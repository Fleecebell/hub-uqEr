"""② Dataset：LCQMC 句对 → 文本匹配训练样本。

数据格式（每行一个 json）：
    {"sentence1": "...", "sentence2": "...", "label": 1}
label: 1 = 语义匹配，0 = 不匹配。

两个数据集：
    PairDataset   —— 原始句对（带 label），用于评估（AUC / 阈值准确率）
    MatchDataset  —— 匹配训练用：正例对 (+ 可选难负例)，供双塔对比学习
"""
from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from torch.utils.data import Dataset

DATA_DIR: Final = Path(__file__).resolve().parent / "data" / "lcqmc"
SPLITS: Final = {
    "train": "train.jsonl",
    "validation": "validation.jsonl",
    "test": "test.jsonl",
}
LABELS: Final = (0, 1)


# --------------------------------------------------------------------------- #
# 原始句对
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class Pair:
    """一条 LCQMC 句对。slots=True 让 24 万条数据的内存占用减半。"""
    sentence1: str
    sentence2: str
    label: int


def _parse(line: str, where: str) -> Pair:
    row = json.loads(line)
    try:
        s1, s2, y = row["sentence1"], row["sentence2"], row["label"]
    except KeyError as e:
        raise ValueError(f"{where}: 缺少字段 {e}") from None
    if not s1 or not s2:
        raise ValueError(f"{where}: 句子为空")
    if y not in LABELS:
        raise ValueError(f"{where}: label 必须是 0/1，得到 {y!r}")
    return Pair(sentence1=s1, sentence2=s2, label=int(y))


class PairDataset(Dataset[Pair]):
    """原始句对数据集（评估用）。"""

    def __init__(self, split: str = "train", path: str | Path | None = None,
                 limit: int | None = None) -> None:
        self.path = Path(path) if path else self._default_path(split)
        if not self.path.exists():
            raise FileNotFoundError(f"数据文件不存在: {self.path}")

        self.items: list[Pair] = []
        with open(self.path, encoding="utf-8") as f:
            for lineno, line in enumerate(f, 1):
                line = line.strip()
                if line:
                    self.items.append(_parse(line, f"{self.path.name}:{lineno}"))
                if limit is not None and len(self.items) >= limit:
                    break

    @staticmethod
    def _default_path(split: str) -> Path:
        if split not in SPLITS:
            raise ValueError(f"split 必须是 {list(SPLITS)} 之一，得到 {split!r}")
        return DATA_DIR / SPLITS[split]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> Pair:
        return self.items[index]

    def describe(self) -> dict[str, float]:
        l1 = [len(p.sentence1) for p in self.items]
        l2 = [len(p.sentence2) for p in self.items]
        both = l1 + l2
        return {
            "条数": len(self.items),
            "正例比例": round(sum(p.label for p in self.items) / len(self.items), 4),
            "平均长度": round(sum(both) / len(both), 2),
            "长度 P95": sorted(both)[int(len(both) * 0.95) - 1],
            "最长": max(both),
        }


# --------------------------------------------------------------------------- #
# 匹配训练样本
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class MatchSample:
    """一条训练样本：anchor + 正例 + 可选难负例。"""
    anchor: str
    positive: str
    negative: str | None = None


class MatchDataset(Dataset[MatchSample]):
    """把 LCQMC 转成匹配训练样本。

    正例来自 label=1 的行；难负例来自「同一个 sentence1 的 label=0 行」。
    LCQMC 里约 9% 的 anchor 同时有正负例，这部分天然带难负例。
    """

    def __init__(self, split: str = "train", with_hard_negatives: bool = True,
                 limit: int | None = None) -> None:
        pairs = PairDataset(split)
        # anchor -> 它的负例句子
        negatives: dict[str, list[str]] = defaultdict(list)
        positives: list[tuple[str, str]] = []
        for p in pairs.items:
            if p.label == 1:
                positives.append((p.sentence1, p.sentence2))
            else:
                negatives[p.sentence1].append(p.sentence2)

        if limit is not None:
            positives = positives[:limit]

        self.positives = positives
        self.negatives = negatives if with_hard_negatives else {}
        self.with_hard_negatives = with_hard_negatives

    def __len__(self) -> int:
        return len(self.positives)

    def __getitem__(self, index: int) -> MatchSample:
        anchor, positive = self.positives[index]
        negs = self.negatives.get(anchor)
        # 用下标取负例，保证可复现（同一 index 每次拿到同一个负例）
        negative = negs[index % len(negs)] if negs else None
        return MatchSample(anchor=anchor, positive=positive, negative=negative)

    @property
    def hard_negative_rate(self) -> float:
        """有多少比例的训练样本自带难负例。"""
        if not self.negatives:
            return 0.0
        hit = sum(1 for a, _ in self.positives if a in self.negatives)
        return hit / max(1, len(self.positives))

    def describe(self) -> dict[str, float]:
        return {
            "训练样本": len(self),
            "带难负例比例": round(self.hard_negative_rate, 4),
            "负例 anchor 数": len(self.negatives),
        }
