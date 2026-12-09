"""TREC06c 数据集加载模块。

仅依赖 pandas（其余使用 Python 内置 open/字符串与 bytes.decode），
将 ``dataset/full/index`` 中的标签与对应的无后缀邮件正文加载为 DataFrame。

注意：由于不使用 base64/html 模块，base64 编码的正文和 HTML 实体不会被还原。
"""

import pandas as pd

# __file__: .../email-classifier/src/email_classifier/data.py
_MODULE_DIR = __file__.replace("\\", "/").rsplit("/", 1)[0]
_PROJECT_ROOT = _MODULE_DIR.rsplit("/", 2)[0]
DEFAULT_INDEX_PATH = _PROJECT_ROOT + "/dataset/full/index"


def load_data(index_path=None) -> pd.DataFrame:
    """加载 ``dataset/full/index``，返回包含 label 和 content 两列的 DataFrame。

    Args:
        index_path: 索引文件路径，默认使用项目内的 ``dataset/full/index``。

    Returns:
        DataFrame，列为：
            label   -- 1 表示 spam，0 表示 ham
            content -- 清洗后的邮件正文字符串
    """
    index_path = (
        DEFAULT_INDEX_PATH if index_path is None else str(index_path).replace("\\", "/")
    )
    base = index_path.rsplit("/", 1)[0]

    df = pd.read_csv(
        index_path,
        sep=r"\s+",
        header=None,
        names=["label", "rel_path"],
        dtype=str,
    )
    df["label"] = df["label"].str.lower().map({"spam": 1, "ham": 0})

    def read_text(rel: str) -> str:
        with open(base + "/" + rel.replace("\\", "/"), "rb") as f:
            raw = f.read()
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
