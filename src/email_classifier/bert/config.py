from __future__ import annotations

from dataclasses import dataclass

LABEL_NAMES = ("ham", "spam")
LABEL_TO_ID = {label: index for index, label in enumerate(LABEL_NAMES)}


@dataclass(frozen=True)
class DataConfig:
    csv_path: str
    seed: int = 42
    train_ratio: float = 0.8
    validation_ratio: float = 0.1
    deduplicate: bool = True
    min_chars: int = 1


@dataclass(frozen=True)
class TrainingConfig:
    epochs: int = 3
    batch_size: int = 4
    eval_batch_size: int = 8
    max_length: int = 256
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    gradient_accumulation_steps: int = 2
    max_grad_norm: float = 1.0
    patience: int = 2
    dropout: float = 0.2
    num_workers: int = 0
    seed: int = 42
    freeze_bert: bool = False
    class_weights: bool = False
    fp16: bool = True
