"""把 email_data.csv 处理成 fastText 格式的训练 / 验证 / 测试集。

三个可调项：content 截断长度、是否切词、以及不切词时的字 n-gram 大小。
"""
import re
from pathlib import Path

import pandas as pd

LABEL_PREFIX = "__label__"  # fastText 标签前缀
LABEL_NAMES = {1: "spam", 0: "ham"}  # email_data.csv 里 label 的含义

# 不切词时：英文/数字词整体保留，汉字逐个成 token，符号只留对垃圾邮件有信号的
TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9'._+-]*|[\u4e00-\u9fff]|[!?$%￥]")
KEEP_SYMBOLS = set("!?$%￥€£")  # 切词时保留的标点

_JIEBA = None  # 缓存 jieba 模块；False 表示导入失败
def _jieba():
    """按需导入 jieba，没装返回 None。"""
    global _JIEBA
    if _JIEBA is None:
        try:
            import jieba

            jieba.setLogLevel(60)  # 静音 “Building prefix dict...” 之类日志
            _JIEBA = jieba
        except ImportError:
            _JIEBA = False
    return _JIEBA or None


def _keep(word: str) -> bool:
    word = word.strip()
    if word in KEEP_SYMBOLS:
        return True
    return bool(word) and any(ch.isalnum() or "\u4e00" <= ch <= "\u9fff" for ch in word)


def tokenize(text: str, segment: bool = True, ngram: int = 2, max_chars: int = 500) -> list[str]:
    """截断 content 并分词：``segment`` 为真用 jieba 词级，否则取字 n-gram。"""
    if not isinstance(text, str) or not text:
        return []
    text = text[:max_chars].lower() if max_chars and max_chars > 0 else text.lower()

    if segment:
        jieba = _jieba()
        if jieba is None:
            raise ImportError("未安装 jieba：`pip install jieba`，或把 config.segment 设为 False")
        return [w for w in jieba.lcut(text) if _keep(w)]

    tokens = TOKEN_RE.findall(text)
    if ngram <= 1:
        return tokens
    return ["".join(tokens[i : i + ngram]) for i in range(len(tokens) - ngram + 1)]


def build_datasets(config):
    """读 CSV -> 分层划分 -> 写 train/valid/test 三个 fastText 语料，返回三条路径。"""
    df = pd.read_csv(config.csv_path, encoding="utf-8-sig")
    if config.sample:
        df = df.head(config.sample)
    df["content"] = df["content"].fillna("").astype(str)
    df["tokens"] = df["content"].map(
        lambda text: tokenize(text, config.segment, config.ngram, config.max_chars)
    )
    df = df[df["tokens"].map(len) > 0]
    df["ft_label"] = LABEL_PREFIX + df["label"].map(LABEL_NAMES)
    print(f"[数据] {len(df)} 条（平均 {df['tokens'].map(len).mean():.0f} token）")

    valid = df.groupby("label", group_keys=False).sample(
        frac=config.valid_size, random_state=config.seed
    )
    rest = df.drop(index=valid.index)
    test_frac = config.test_size / (1 - config.valid_size) if config.valid_size < 1 else 0
    test = rest.groupby("label", group_keys=False).sample(
        frac=test_frac, random_state=config.seed
    )
    train = rest.drop(index=test.index)

    for name, part, path in (
        ("训练集", train, config.train_path),
        ("验证集", valid, config.valid_path),
        ("测试集", test, config.test_path),
    ):
        lines = (part["ft_label"] + " " + part["tokens"].str.join(" ")).tolist()
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(lines) + "\n")
        print(f"[{name}] {len(lines)} 条 -> {Path(path).name}")

    return config.train_path, config.valid_path, config.test_path