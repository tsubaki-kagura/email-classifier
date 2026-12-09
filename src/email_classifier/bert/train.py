from __future__ import annotations

"""BERT 微调、验证、测试和最佳检查点保存。"""

import argparse
import json
import random
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Sequence

import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import PreTrainedTokenizerBase

from .config import LABEL_NAMES, TrainingConfig
from .data import EmailDataset, label_counts, split_data
from .model import BertEmailClassifier, load_tokenizer


def _seed_everything(seed: int) -> None:
    """固定 Python、PyTorch CPU 和 CUDA 的随机状态。"""
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _collate_batch(tokenizer: PreTrainedTokenizerBase, max_length: int):
    """构造 DataLoader 批处理函数，把文本实时转换为 BERT 输入。"""
    def collate(batch: Sequence[tuple[str, int]]):
        texts = [item[0] for item in batch]
        labels = torch.tensor([item[1] for item in batch], dtype=torch.long)
        encoded = tokenizer(
            texts,
            max_length=max_length,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )
        return encoded, labels

    return collate


def _move_encoded(encoded, device: torch.device):
    """将 tokenizer 生成的每个张量移动到目标设备。"""
    return {name: value.to(device) for name, value in encoded.items()}


def _metrics(labels: Sequence[int], predictions: Sequence[int]) -> dict[str, float]:
    """根据二分类混淆矩阵计算 accuracy、precision、recall 和 F1。"""
    # 约定 0=ham、1=spam，因此可直接构造 TN/FP/FN/TP。
    tn = sum(y == 0 and p == 0 for y, p in zip(labels, predictions))
    fp = sum(y == 0 and p == 1 for y, p in zip(labels, predictions))
    fn = sum(y == 1 and p == 0 for y, p in zip(labels, predictions))
    tp = sum(y == 1 and p == 1 for y, p in zip(labels, predictions))
    total = max(1, tn + fp + fn + tp)

    def divide(numerator: float, denominator: float) -> float:
        return numerator / denominator if denominator else 0.0

    ham_precision = divide(tn, tn + fn)
    ham_recall = divide(tn, tn + fp)
    ham_f1 = divide(
        2 * ham_precision * ham_recall, ham_precision + ham_recall
    )
    spam_precision = divide(tp, tp + fp)
    spam_recall = divide(tp, tp + fn)
    spam_f1 = divide(
        2 * spam_precision * spam_recall, spam_precision + spam_recall
    )
    return {
        "accuracy": (tn + tp) / total,
        "ham_precision": ham_precision,
        "ham_recall": ham_recall,
        "ham_f1": ham_f1,
        "spam_precision": spam_precision,
        "spam_recall": spam_recall,
        "spam_f1": spam_f1,
        "macro_f1": (ham_f1 + spam_f1) / 2,
        "tn": float(tn),
        "fp": float(fp),
        "fn": float(fn),
        "tp": float(tp),
    }


def train_one_epoch(
    model: BertEmailClassifier,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    criterion: torch.nn.Module,
    device: torch.device,
    *,
    gradient_accumulation_steps: int,
    max_grad_norm: float,
    fp16: bool,
    epoch: int = 1,
    total_epochs: int = 1,
) -> float:
    model.train()
    # CUDA 下使用混合精度；CPU 训练仍保持 float32。
    use_amp = fp16 and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    optimizer.zero_grad(set_to_none=True)
    total_loss = 0.0
    total_batches = len(dataloader)

    progress = tqdm(
        dataloader,
        desc=f"第 {epoch}/{total_epochs} 轮",
        unit="批次",
        dynamic_ncols=True,
        file=sys.stdout,
        mininterval=1.0,
    )
    for batch_index, (encoded, labels) in enumerate(progress, start=1):
        encoded = _move_encoded(encoded, device)
        labels = labels.to(device)
        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=use_amp,
        ):
            logits = model(**encoded)
            loss = criterion(logits, labels)
            scaled_loss = loss / gradient_accumulation_steps

        # 梯度累积：每累计若干个小批量后才真正更新一次参数。
        scaler.scale(scaled_loss).backward()
        if (
            batch_index % gradient_accumulation_steps == 0
            or batch_index == total_batches
        ):
            scaler.unscale_(optimizer)
            # 梯度裁剪可降低偶发梯度爆炸对 BERT 微调的影响。
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)

        total_loss += float(loss.item())
        progress.set_postfix(
            损失=f"{total_loss / batch_index:.4f}",
            学习率=f"{scheduler.get_last_lr()[0]:.2e}",
        )
    progress.close()
    return total_loss / max(1, total_batches)


@torch.no_grad()
def evaluate(
    model: BertEmailClassifier,
    dataloader: DataLoader,
    device: torch.device,
) -> dict[str, float]:
    """关闭 Dropout，在验证集或测试集上执行推理并返回指标。"""
    model.eval()
    labels_all: list[int] = []
    predictions_all: list[int] = []
    for encoded, labels in dataloader:
        encoded = _move_encoded(encoded, device)
        predictions = model(**encoded).argmax(dim=-1).cpu().tolist()
        predictions_all.extend(predictions)
        labels_all.extend(labels.tolist())
    return _metrics(labels_all, predictions_all)


def _lr_lambda(total_steps: int, warmup_steps: int):
    """生成线性预热后逐步衰减的学习率曲线。"""
    def schedule(step: int) -> float:
        if warmup_steps and step < warmup_steps:
            return step / warmup_steps
        return max(0, total_steps - step) / max(1, total_steps - warmup_steps)

    return schedule


def bert_train(
    dataframe,
    *,
    bert_path: str,
    output_dir: str | Path,
    config: TrainingConfig | None = None,
    device: str = "auto",
    train_ratio: float = 0.8,
    validation_ratio: float = 0.1,
    local_files_only: bool = True,
) -> dict:
    """微调 BERT，保存验证集最佳检查点并返回测试集指标。"""
    config = config or TrainingConfig()
    if config.epochs < 1:
        raise ValueError("epochs must be at least 1")
    if config.batch_size < 1 or config.eval_batch_size < 1:
        raise ValueError("Batch sizes must be positive")
    required = {"label", "content"}
    if not required.issubset(dataframe.columns):
        raise ValueError(f"DataFrame must contain columns: {sorted(required)}")

    # 在数据划分和模型初始化前固定随机种子，保证实验可复现。
    _seed_everything(config.seed)
    if device == "auto":
        selected_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        selected_device = torch.device(device)
    print(f"运行设备: {selected_device}")

    train_frame, validation_frame, test_frame = split_data(
        dataframe,
        seed=config.seed,
        train_ratio=train_ratio,
        validation_ratio=validation_ratio,
    )
    split_summary = {
        "train": {"rows": len(train_frame), "labels": label_counts(train_frame)},
        "validation": {
            "rows": len(validation_frame),
            "labels": label_counts(validation_frame),
        },
        "test": {"rows": len(test_frame), "labels": label_counts(test_frame)},
    }
    display_split = {
        "训练集": {
            "数量": len(train_frame),
            "标签": {
                "正常邮件": label_counts(train_frame)["ham"],
                "垃圾邮件": label_counts(train_frame)["spam"],
            },
        },
        "验证集": {
            "数量": len(validation_frame),
            "标签": {
                "正常邮件": label_counts(validation_frame)["ham"],
                "垃圾邮件": label_counts(validation_frame)["spam"],
            },
        },
        "测试集": {
            "数量": len(test_frame),
            "标签": {
                "正常邮件": label_counts(test_frame)["ham"],
                "垃圾邮件": label_counts(test_frame)["spam"],
            },
        },
    }
    print(f"数据划分: {display_split}")

    tokenizer = load_tokenizer(
        bert_path,
        local_files_only=local_files_only,
    )
    collate = _collate_batch(tokenizer, config.max_length)
    train_loader = DataLoader(
        EmailDataset(train_frame),
        batch_size=config.batch_size,
        shuffle=True,
        collate_fn=collate,
        num_workers=config.num_workers,
        pin_memory=selected_device.type == "cuda",
    )
    validation_loader = DataLoader(
        EmailDataset(validation_frame),
        batch_size=config.eval_batch_size,
        shuffle=False,
        collate_fn=collate,
        num_workers=config.num_workers,
        pin_memory=selected_device.type == "cuda",
    )
    test_loader = DataLoader(
        EmailDataset(test_frame),
        batch_size=config.eval_batch_size,
        shuffle=False,
        collate_fn=collate,
        num_workers=config.num_workers,
        pin_memory=selected_device.type == "cuda",
    )

    # 加载本地预训练 BERT，并在其池化输出上添加二分类层。
    model = BertEmailClassifier(
        bert_path,
        num_labels=len(LABEL_NAMES),
        dropout=config.dropout,
        local_files_only=local_files_only,
    ).to(selected_device)
    # 冻结预训练参数时只更新分类层，适合低显存快速实验。
    if config.freeze_bert:
        for parameter in model.bert.parameters():
            parameter.requires_grad = False

    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    updates_per_epoch = (
        len(train_loader) + config.gradient_accumulation_steps - 1
    ) // config.gradient_accumulation_steps
    total_steps = max(1, updates_per_epoch * config.epochs)
    warmup_steps = int(total_steps * config.warmup_ratio)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        _lr_lambda(total_steps, warmup_steps),
    )

    # 使用逆类别频率权重缓解重复模板造成的不平衡。
    if config.class_weights:
        counts = Counter(train_frame["label"].tolist())
        weights = torch.tensor(
            [
                len(train_frame) / (len(LABEL_NAMES) * max(1, counts[label_id]))
                for label_id in range(len(LABEL_NAMES))
            ],
            dtype=torch.float32,
            device=selected_device,
        )
    else:
        weights = None
    criterion = torch.nn.CrossEntropyLoss(weight=weights)

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(output_path / "tokenizer")
    checkpoint_path = output_path / "best_model.pt"
    history: list[dict[str, float | int]] = []
    best_macro_f1 = -1.0
    epochs_without_improvement = 0

    for epoch in range(1, config.epochs + 1):
        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            scheduler,
            criterion,
            selected_device,
            gradient_accumulation_steps=config.gradient_accumulation_steps,
            max_grad_norm=config.max_grad_norm,
            fp16=config.fp16,
            epoch=epoch,
            total_epochs=config.epochs,
        )
        validation_metrics = evaluate(model, validation_loader, selected_device)
        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            **{
                f"validation_{key}": value
                for key, value in validation_metrics.items()
            },
        }
        history.append(record)
        print(
            f"第 {epoch} 轮：训练损失={train_loss:.4f}, "
            f"验证准确率={validation_metrics['accuracy']:.4f}, "
            f"验证宏平均F1={validation_metrics['macro_f1']:.4f}, "
            f"垃圾邮件召回率={validation_metrics['spam_recall']:.4f}"
        )

        # 只根据验证集选择模型，测试集留到全部训练结束后使用。
        if validation_metrics["macro_f1"] > best_macro_f1:
            best_macro_f1 = validation_metrics["macro_f1"]
            epochs_without_improvement = 0
            # 检查点包含网络参数、BERT 配置、标签顺序和推理长度，
            # 因而预测阶段不依赖保存时的相对路径。
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "bert_config": model.bert.config.to_dict(),
                    "label_names": LABEL_NAMES,
                    "num_labels": len(LABEL_NAMES),
                    "dropout": config.dropout,
                    "max_length": config.max_length,
                    "metrics": validation_metrics,
                },
                checkpoint_path,
            )
            print(f"已保存最佳模型: {checkpoint_path}")
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= config.patience:
                print(f"第 {epoch} 轮后提前停止")
                break

    checkpoint = torch.load(
        checkpoint_path,
        map_location=selected_device,
        weights_only=False,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    test_metrics = evaluate(model, test_loader, selected_device)
    result = {
        "best_validation_macro_f1": best_macro_f1,
        "test": test_metrics,
        "history": history,
        "split": split_summary,
        "training_config": asdict(config),
        "bert_path": str(bert_path),
        "checkpoint": str(checkpoint_path),
    }
    (output_path / "metrics.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        f"测试结果：准确率={test_metrics['accuracy']:.4f}, "
        f"宏平均F1={test_metrics['macro_f1']:.4f}, "
        f"垃圾邮件精确率={test_metrics['spam_precision']:.4f}, "
        f"垃圾邮件召回率={test_metrics['spam_recall']:.4f}"
    )
    return result
