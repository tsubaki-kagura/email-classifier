"""项目配置：路径与 fastText 基线参数。

路径统一从项目根目录推导（本文件位于 ``<root>/src/email_classifier/fasttext_test/``），
不依赖当前工作目录。``data_process.py`` 和 ``fasttext_model.py`` 都从这里取值。
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]  # .../email-classifier


class Config(object):
    def __init__(self):
        root = PROJECT_ROOT
        dataset = root / "dataset"

        # ---------- 路径 ----------
        self.csv_path = dataset / "email_data.csv"  # 已处理好的数据（label, content）
        self.processed_path = dataset / "processed"  # 转好的 fastText 语料
        self.train_path = self.processed_path / "train.txt"
        self.valid_path = self.processed_path / "valid.txt"
        self.test_path = self.processed_path / "test.txt"
        self.model_path = root / "models" / "fasttext_baseline.bin"

        # ---------- 数据处理 ----------
        self.sample = 0  # 只取前 N 条做快速验证，0 表示全量
        self.valid_size = 0.1  # 验证集比例（按标签分层，autotune 用）
        self.test_size = 0.2  # 测试集比例（按标签分层，最终评估用）
        self.seed = 42  # 划分随机种子

        self.max_chars = 500  # content 截断长度，0 表示不截断
        self.segment = True  # True=jieba 词级分词；False=按字取 n-gram
        self.ngram = 2  # segment=False 时字 n-gram 的 n（1 就是单字）

        # ---------- fastText 自动搜索（autotune） ----------
        # 在验证集上自动搜超参：至少跑完一轮试验，再训练一次最优参数
        self.autotune_seconds = 60
        self.autotune_model_size = "200M"  # 模型体积上限，超出会量化压缩


if __name__ == "__main__":
    config = Config()
    for name, value in vars(config).items():
        print(f"{name:20} {value}")

