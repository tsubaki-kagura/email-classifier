from __future__ import annotations

import torch
from transformers import AutoModel, AutoTokenizer, BertConfig


class BertEmailClassifier(torch.nn.Module):
    """在中文 BERT 的池化向量上增加一个二分类输出层。"""

    def __init__(
        self,
        bert_path: str | None = None,
        *,
        num_labels: int = 2,
        dropout: float = 0.2,
        local_files_only: bool = False,
        bert_config: dict | None = None,
    ) -> None:
        super().__init__()
        if bert_config is not None:
            # 预测时根据检查点中的配置重建网络，再加载 state_dict，
            # 因此不依赖保存模型时的原始权重目录。
            self.bert = AutoModel.from_config(BertConfig.from_dict(bert_config))
        elif bert_path:
            # 关闭 Hub kernel 自动加载，避免离线训练时尝试访问网络。
            self.bert = AutoModel.from_pretrained(
                bert_path,
                local_files_only=local_files_only,
                use_kernels=False,
            )
        else:
            raise ValueError("Provide either bert_path or bert_config")
        self.dropout = torch.nn.Dropout(dropout)
        self.classifier = torch.nn.Linear(int(self.bert.config.hidden_size), num_labels)

    def forward(self, **encoded_inputs: torch.Tensor) -> torch.Tensor:
        """输入 tokenizer 张量，返回 [batch_size, 2] 的分类 logits。"""
        output = self.bert(**encoded_inputs)
        pooled = output.pooler_output
        if pooled is None:
            # 某些 BERT 变体不提供 pooler，此时使用 [CLS] 向量。
            pooled = output.last_hidden_state[:, 0]
        return self.classifier(self.dropout(pooled))


def load_tokenizer(bert_path: str, *, local_files_only: bool = False):
    """加载与 BERT 权重匹配的分词器；离线时禁止访问网络。"""
    return AutoTokenizer.from_pretrained(
        bert_path,
        local_files_only=local_files_only,
    )
