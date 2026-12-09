
from pathlib import Path

import pandas as pd

# src/email_classifier/data.py -> email-classifier/
DEFAULT_INDEX_PATH = Path('dataset/full/index')
# 新的路径csv
DEFAULT_CSV_PATH = Path('dataset/email_data.csv')


def load_data(index_path: str | Path | None = None) -> pd.DataFrame:
    # 判读是否有email_data这个csv文件有就直接读就好，不存在就回退到原来的读 full/index + 逐封邮件解析
    if DEFAULT_CSV_PATH.exists():
        return pd.read_csv(DEFAULT_CSV_PATH, encoding="utf-8-sig")
    #utf-8-sig这个是用 utf-8-sig 写出来的 CSV，Excel 直接双击就能正常显示中文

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
