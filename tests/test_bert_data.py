from __future__ import annotations

"""BERT 数据清洗和分层划分的单元测试。"""

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from email_classifier.bert.data import (
    label_counts,
    limit_data,
    load_data,
    split_data,
)



class DataTests(unittest.TestCase):
    """验证去重、标签统计、可复现划分和快速采样。"""

    def test_load_data_cleans_empty_and_duplicate_rows(self) -> None:
        """空正文应被删除，完全相同的正文只保留第一次出现。"""
        with tempfile.TemporaryDirectory() as temporary_dir:
            path = Path(temporary_dir) / "emails.csv"
            pd.DataFrame(
                {
                    "label": [0, 1, 0, 1, 0, 1, 0],
                    "content": [
                        "ham one",
                        "spam one",
                        "ham one",
                        "",
                        None,
                        "spam two",
                        "ham two",
                    ],
                }
            ).to_csv(path, index=False)

            dataframe = load_data(path)
            self.assertEqual(len(dataframe), 4)
            self.assertEqual(label_counts(dataframe), {"ham": 2, "spam": 2})
            self.assertEqual(dataframe.columns.tolist(), ["label", "content"])

    def test_split_is_stratified_deterministic_and_disjoint(self) -> None:
        """检查类别比例、随机可复现性以及三个集合互不重叠。"""
        dataframe = pd.DataFrame(
            {
                "label": [0] * 30 + [1] * 30,
                "content": [f"email-{index}" for index in range(60)],
            }
        )
        train, validation, test = split_data(dataframe, seed=7)
        self.assertEqual((len(train), len(validation), len(test)), (48, 6, 6))
        self.assertEqual(label_counts(train), {"ham": 24, "spam": 24})
        self.assertEqual(label_counts(validation), {"ham": 3, "spam": 3})
        self.assertEqual(label_counts(test), {"ham": 3, "spam": 3})

        combined = pd.concat([train, validation, test])
        self.assertEqual(combined["content"].nunique(), 60)

        train_again, validation_again, test_again = split_data(dataframe, seed=7)
        pd.testing.assert_frame_equal(train, train_again)
        pd.testing.assert_frame_equal(validation, validation_again)
        pd.testing.assert_frame_equal(test, test_again)

    def test_limit_data_keeps_both_labels(self) -> None:
        """烟雾测试抽样后仍必须同时包含正常邮件和垃圾邮件。"""
        dataframe = pd.DataFrame(
            {
                "label": [0] * 100 + [1] * 50,
                "content": [f"email-{index}" for index in range(150)],
            }
        )
        sampled = limit_data(dataframe, 30, seed=42)
        self.assertEqual(len(sampled), 30)
        self.assertGreaterEqual(label_counts(sampled)["ham"], 3)
        self.assertGreaterEqual(label_counts(sampled)["spam"], 3)


if __name__ == "__main__":
    unittest.main()
