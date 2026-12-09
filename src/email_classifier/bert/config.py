from __future__ import annotations

from dataclasses import dataclass

# 标签编号是 CSV、模型输出和评估指标的唯一定义来源。
# 训练与预测必须使用相同顺序，否则 ham 和 spam 可能互换。
LABEL_NAMES = ("ham", "spam")
LABEL_TO_ID = {label: index for index, label in enumerate(LABEL_NAMES)}


@dataclass(frozen=True)
class DataConfig:
    """描述数据来源和划分策略，便于替换数据或复现实验。"""

    csv_path: str
    seed: int = 42
    train_ratio: float = 0.8
    validation_ratio: float = 0.1
    # 默认按正文完全一致去重，避免重复邮件跨越训练集和测试集。
    deduplicate: bool = True
    min_chars: int = 1


@dataclass(frozen=True)
class TrainingConfig:
    """集中保存训练超参数，避免在多个文件中散落硬编码值。"""

    epochs: int = 3
    batch_size: int = 4
    eval_batch_size: int = 8
    # 邮件通常比短新闻长；256 是 6 GB 笔记本显卡上的保守配置。
    max_length: int = 256
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    # 梯度累积用于在显存不足时模拟更大的有效批量。
    gradient_accumulation_steps: int = 2
    max_grad_norm: float = 1.0
    # 验证集 macro-F1 连续 patience 轮未提升时提前停止。
    patience: int = 2
    dropout: float = 0.2
    num_workers: int = 0
    seed: int = 42
    # 冻结 BERT 可加快训练，但通常不如完整微调。
    freeze_bert: bool = False
    # 类别不平衡时按训练集频次为交叉熵设置类别权重。
    class_weights: bool = False
    # CUDA 下启用混合精度，减少显存占用并提升速度。
    fp16: bool = True
