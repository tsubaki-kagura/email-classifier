import sys
import time

import fasttext
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from email_classifier.fasttext_test.config import Config
from data_process import LABEL_PREFIX, build_datasets, tokenize

POSITIVE = "spam"  # 算 P/R/F1 时把 spam 当正类


def read_corpus(path):
    """读 fastText 语料，返回 (texts, gold_labels)。"""
    texts, gold = [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if line:
                label, _, text = line.partition(" ")
                gold.append(label)
                texts.append(text)
    return texts, gold


def train_model(config: Config, train_path, valid_path):
    """在验证集上自动搜超参（autotune），再按最优参数训练最终模型。"""
    t0 = time.perf_counter()
    model = fasttext.train_supervised(
        input=str(train_path),
        autotuneValidationFile=str(valid_path),
        autotuneDuration=config.autotune_seconds,
        autotuneModelSize=config.autotune_model_size,
        verbose=2,
    )
    chosen = model.f.getArgs()
    print(
        f"[训练] 用时 {time.perf_counter() - t0:.1f}s，autotune 选中："
        f"epoch={chosen.epoch} lr={chosen.lr:g} dim={chosen.dim} "
        f"wordNgrams={chosen.wordNgrams} minCount={chosen.minCount}"
    )
    return model


def evaluate(model, test_path) -> dict:
    """在测试集上算 accuracy / precision / recall / F1。"""
    texts, gold = read_corpus(test_path)
    labels, _ = model.predict(texts, k=1)
    gold = [g.replace(LABEL_PREFIX, "") for g in gold]
    pred = [label[0].replace(LABEL_PREFIX, "") for label in labels]
    return {
        "accuracy": accuracy_score(gold, pred),
        "precision": precision_score(gold, pred, pos_label=POSITIVE, zero_division=0),
        "recall": recall_score(gold, pred, pos_label=POSITIVE, zero_division=0),
        "f1": f1_score(gold, pred, pos_label=POSITIVE, zero_division=0),
    }


def print_report(metrics: dict) -> None:
    print(
        "\n========== fastText 基线 · 测试集 ==========\n"
        f"accuracy  {metrics['accuracy']:.4f}\n"
        f"precision {metrics['precision']:.4f}\n"
        f"recall    {metrics['recall']:.4f}\n"
        f"f1        {metrics['f1']:.4f}\n"
        "============================================"
    )


def predict(
    model,
    texts: str | list[str],
    segment: bool = True,
    ngram: int = 2,
) -> list[tuple[str, float]]:
    """对原始文本预测，返回 [(标签, 置信度), ...]（单条输入返回单个元组）。

    fastText 只按空格切词，中文必须先按训练时的方式分词再喂进去，
    否则整句会被当成一个「词」，结果与训练分布不一致。
    """
    single = isinstance(texts, str)
    batch = [texts] if single else list(texts)
    prepared = [" ".join(tokenize(text, segment, ngram)) or "(empty)" for text in batch]
    labels, probs = model.predict(prepared, k=1)
    result = [
        (label[0].replace(LABEL_PREFIX, ""), float(prob[0]))
        for label, prob in zip(labels, probs)
    ]
    return result[0] if single else result


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)

    config = Config()

    print("========== fastText 基线模型 ==========")
    print(f"数据文件 : {config.csv_path}")
    print(f"分词方式 : {'jieba 词级' if config.segment else f'字符 {config.ngram}-gram'}")
    print(f"内容截断 : 前 {config.max_chars} 字" if config.max_chars else "内容截断 : 不截断")
    print(
        f"超参数   : autotune {config.autotune_seconds}s，模型上限 {config.autotune_model_size}"
    )

    t0 = time.perf_counter()
    train_path, valid_path, test_path = build_datasets(config)

    model = train_model(config, train_path, valid_path)
    print_report(evaluate(model, test_path))

    config.model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(str(config.model_path))
    print(f"[保存] {config.model_path}（{config.model_path.stat().st_size / 1e6:.1f} MB）")
    print(f"[完成] 用时 {time.perf_counter() - t0:.1f}s")
    
    

if __name__ == "__main__":
    main()