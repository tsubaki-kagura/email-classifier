from __future__ import annotations

import torch
from transformers import AutoModel, AutoTokenizer, BertConfig


class BertEmailClassifier(torch.nn.Module):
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
            self.bert = AutoModel.from_config(BertConfig.from_dict(bert_config))
        elif bert_path:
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
        output = self.bert(**encoded_inputs)
        pooled = output.pooler_output
        if pooled is None:
            pooled = output.last_hidden_state[:, 0]
        return self.classifier(self.dropout(pooled))


def load_tokenizer(bert_path: str, *, local_files_only: bool = False):
    return AutoTokenizer.from_pretrained(
        bert_path,
        local_files_only=local_files_only,
    )
