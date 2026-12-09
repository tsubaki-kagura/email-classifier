"""TREC06c 数据集加载模块。

依赖 pandas 与标准库 pathlib，将 ``dataset/full/index`` 中的标签
与对应的无后缀邮件正文加载为 DataFrame。

注意：由于不使用 base64/html 模块，base64 编码的正文和 HTML 实体不会被还原。
"""

from pathlib import Path

import pandas as pd

# src/email_classifier/data.py -> email-classifier/
DEFAULT_INDEX_PATH = Path(__file__).resolve().parents[2] / "dataset" / "full" / "index"


def load_data(index_path: str | Path | None = None) -> pd.DataFrame:
    """加载 ``dataset/full/index``，返回包含 label 和 content 两列的 DataFrame。

    Args:
        index_path: 索引文件路径，默认使用项目内的 ``dataset/full/index``。

    Returns:
        DataFrame，列为：
            label   -- 1 表示 spam，0 表示 ham
            content -- 清洗后的邮件正文字符串
    """
    index_file = Path(index_path) if index_path is not None else DEFAULT_INDEX_PATH
    index_file = index_file.resolve()
    base = index_file.parent

    df = pd.read_csv(
        index_file,
        sep=r"\s+",
        header=None,
        names=["label", "rel_path"],
        dtype=str,
    )
    df["label"] = df["label"].str.lower().map({"spam": 1, "ham": 0})

    def read_text(rel: str) -> str:
        # 索引里的路径是相对 index 所在目录的，如 ../data/000/000
        path = (base / rel).resolve()
        if not path.exists():
            return ""
        raw = path.read_bytes()
        for enc in ("gb18030", "utf-8"):
            try:
                return raw.decode(enc)
            except UnicodeDecodeError:
                continue
        return raw.decode("gb18030", errors="replace")

    df["content"] = df["rel_path"].map(read_text)
    df["content"] = (
        df["content"]
        .str.replace("\r\n", "\n", regex=False)
        .str.replace("\r", "\n", regex=False)
        .str.split("\n\n", n=1).str[-1]
        .str.replace("<[^>]+>", " ", regex=True)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )
    return df[["label", "content"]]
