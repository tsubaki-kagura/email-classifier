
from pathlib import Path

import pandas as pd

# src/email_classifier/data.py -> email-classifier/
DEFAULT_INDEX_PATH = Path('dataset/full/index')


def load_data(index_path: str | Path | None = None) -> pd.DataFrame:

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
