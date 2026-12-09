from __future__ import annotations

import random
from pathlib import Path

import pandas as pd
from torch.utils.data import Dataset

from .config import LABEL_NAMES, LABEL_TO_ID


class EmailDataset(Dataset):
    def __init__(self, dataframe: pd.DataFrame) -> None:
        self.texts = dataframe["content"].astype(str).tolist()
        self.labels = dataframe["label"].astype(int).tolist()

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, index: int) -> tuple[str, int]:
        return self.texts[index], self.labels[index]


def _normalise_labels(labels: pd.Series) -> pd.Series:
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
    """Load and clean a CSV containing label and content columns."""
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"CSV file not found: {path}")
    if min_chars < 0:
        raise ValueError("min_chars must be non-negative")

    dataframe = pd.read_csv(path)
    required = {"label", "content"}
    missing = required - set(dataframe.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {sorted(missing)}")

    dataframe = dataframe.loc[:, ["label", "content"]].copy()
    dataframe["label"] = _normalise_labels(dataframe["label"])
    dataframe["content"] = dataframe["content"].fillna("").astype(str).str.strip()
    dataframe = dataframe.loc[dataframe["content"].str.len() >= max(1, min_chars)]
    dataframe = dataframe.reset_index(drop=True)

    if dataframe.empty:
        raise ValueError("No usable rows remain after cleaning")
    if set(dataframe["label"].unique()) != {0, 1}:
        raise ValueError("Both ham (0) and spam (1) labels are required")

    conflicting = dataframe.groupby("content")["label"].nunique()
    if (conflicting > 1).any():
        raise ValueError("Some identical contents have conflicting labels")

    if deduplicate:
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
    """Create deterministic stratified train, validation and test DataFrames."""
    if not 0 < train_ratio < 1 or not 0 < validation_ratio < 1:
        raise ValueError("Split ratios must be between 0 and 1")
    if train_ratio + validation_ratio >= 1:
        raise ValueError("train_ratio + validation_ratio must be less than 1")

    rng = random.Random(seed)
    parts: dict[str, list[int]] = {"train": [], "validation": [], "test": []}
    for label in (0, 1):
        indices = dataframe.index[dataframe["label"] == label].tolist()
        rng.shuffle(indices)
        if len(indices) < 3:
            raise ValueError(f"Label {label} needs at least 3 rows for a split")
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
    """Take a deterministic label-proportional sample for a smoke test."""
    if limit <= 0 or limit >= len(dataframe):
        return dataframe.reset_index(drop=True)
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
    counts = dataframe["label"].value_counts().sort_index()
    return {
        label_name: int(counts.get(label_id, 0))
        for label_id, label_name in enumerate(LABEL_NAMES)
    }
