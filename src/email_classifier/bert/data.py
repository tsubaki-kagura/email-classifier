from __future__ import annotations

"""数据读取、标签校验、去重与分层划分。"""

import random
from pathlib import Path

import pandas as pd
from torch.utils.data import Dataset

from .config import LABEL_NAMES, LABEL_TO_ID


class EmailDataset(Dataset):
    """把 DataFrame 包装成 PyTorch 数据集，每项返回文本和数字标签。"""

    def __init__(self, dataframe: pd.DataFrame) -> None:
        self.texts = dataframe["content"].astype(str).tolist()
        self.labels = dataframe["label"].astype(int).tolist()

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, index: int) -> tuple[str, int]:
        return self.texts[index], self.labels[index]


def _normalise_labels(labels: pd.Series) -> pd.Series:
    """把数字或字符串标签统一转换为 0=ham、1=spam。"""
    if pd.api.types.is_numeric_dtype(labels):
        numeric = pd.to_numeric(labels, errors="raise").astype(int)
        unexpected = sorted(set(numeric.unique()) - {0, 1})
        if unexpected:
            raise ValueError(f"Unexpected numeric labels: {unexpected}")
        return numeric

    mapping = {
        "ham": LABEL_TO_ID["ham"],
        "0": LABEL_TO_ID["ham"],
        "spam": LABEL_TO_ID["spam"],
        "1": LABEL_TO_ID["spam"],
    }
    normalised = labels.astype(str).str.strip().str.lower().map(mapping)
    if normalised.isna().any():
        unexpected = sorted(labels[normalised.isna()].astype(str).unique())
        raise ValueError(f"Unexpected labels: {unexpected}")
    return normalised.astype(int)


def load_data(
    csv_path: str | Path,
    *,
    deduplicate: bool = True,
    min_chars: int = 1,
) -> pd.DataFrame:
    """读取 CSV，清理空正文，校验标签并按需删除重复内容。"""
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"CSV file not found: {path}")
    if min_chars < 0:
        raise ValueError("min_chars must be non-negative")

    # 只保留模型需要的两列，避免把无关字段带入训练流程。
    dataframe = pd.read_csv(path)
    required = {"label", "content"}
    missing = required - set(dataframe.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {sorted(missing)}")

    dataframe = dataframe.loc[:, ["label", "content"]].copy()
    # 先统一标签，再进行文本清理，确保异常标签尽早暴露。
    dataframe["label"] = _normalise_labels(dataframe["label"])
    # 缺失值视为空文本，首尾空白不参与重复判断。
    dataframe["content"] = dataframe["content"].fillna("").astype(str).str.strip()
    dataframe = dataframe.loc[dataframe["content"].str.len() >= max(1, min_chars)]
    dataframe = dataframe.reset_index(drop=True)

    if dataframe.empty:
        raise ValueError("No usable rows remain after cleaning")
    if set(dataframe["label"].unique()) != {0, 1}:
        raise ValueError("Both ham (0) and spam (1) labels are required")

    # 相同正文若对应不同标签，说明数据存在冲突，不能静默保留。
    conflicting = dataframe.groupby("content")["label"].nunique()
    if (conflicting > 1).any():
        raise ValueError("Some identical contents have conflicting labels")

    if deduplicate:
        # 去重必须发生在划分之前，否则同一封邮件可能跨训练集和测试集。
        dataframe = dataframe.drop_duplicates("content", keep="first")
        dataframe = dataframe.reset_index(drop=True)

    return dataframe


def _split_counts(count: int, train_ratio: float, validation_ratio: float):
    validation_count = max(1, round(count * validation_ratio))
    test_count = max(1, round(count * (1 - train_ratio - validation_ratio)))
    train_count = count - validation_count - test_count
    if train_count < 1:
        raise ValueError("Not enough samples for a train/validation/test split")
    return train_count, validation_count, test_count


def split_data(
    dataframe: pd.DataFrame,
    *,
    seed: int = 42,
    train_ratio: float = 0.8,
    validation_ratio: float = 0.1,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """按标签分层生成可复现的训练集、验证集和测试集。"""
    if not 0 < train_ratio < 1 or not 0 < validation_ratio < 1:
        raise ValueError("Split ratios must be between 0 and 1")
    if train_ratio + validation_ratio >= 1:
        raise ValueError("train_ratio + validation_ratio must be less than 1")

    # 每个标签分别打乱和切分，保证各集合的类别比例基本一致。
    rng = random.Random(seed)
    parts: dict[str, list[int]] = {"train": [], "validation": [], "test": []}
    for label in (0, 1):
        indices = dataframe.index[dataframe["label"] == label].tolist()
        rng.shuffle(indices)
        if len(indices) < 3:
            raise ValueError(f"Label {label} needs at least 3 rows for a split")
        # 验证集和测试集至少各保留一条，剩余样本进入训练集。
        train_count, validation_count, _ = _split_counts(
            len(indices), train_ratio, validation_ratio
        )
        parts["train"].extend(indices[:train_count])
        parts["validation"].extend(
            indices[train_count : train_count + validation_count]
        )
        parts["test"].extend(indices[train_count + validation_count :])

    for indices in parts.values():
        rng.shuffle(indices)
    return tuple(
        dataframe.loc[parts[name]].reset_index(drop=True)
        for name in ("train", "validation", "test")
    )


def limit_data(dataframe: pd.DataFrame, limit: int, *, seed: int = 42) -> pd.DataFrame:
    """按标签比例抽取固定种子的少量样本，用于快速训练验证。"""
    if limit <= 0 or limit >= len(dataframe):
        return dataframe.reset_index(drop=True)
    # 采样只用于硬件和流程烟雾测试，不用于正式指标评估。
    rng = random.Random(seed)
    selected: list[int] = []
    remaining = limit
    for position, label in enumerate((0, 1)):
        indices = dataframe.index[dataframe["label"] == label].tolist()
        rng.shuffle(indices)
        take = remaining if position == 1 else max(
            3, round(limit * len(indices) / len(dataframe))
        )
        take = min(take, len(indices), remaining)
        selected.extend(indices[:take])
        remaining -= take
    return dataframe.loc[selected].sample(frac=1, random_state=seed).reset_index(drop=True)


def label_counts(dataframe: pd.DataFrame) -> dict[str, int]:
    """返回可读的中文类别统计，便于日志和结果展示。"""
    counts = dataframe["label"].value_counts().sort_index()
    return {
        label_name: int(counts.get(label_id, 0))
        for label_id, label_name in enumerate(LABEL_NAMES)
    }
