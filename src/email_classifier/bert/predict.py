from __future__ import annotations

import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

from .model import BertEmailClassifier

_PREDICTORS: dict[tuple[str, str], "SpamPredictor"] = {}


class SpamPredictor:
    def __init__(
        self,
        checkpoint_path: str | Path,
        *,
        device: str = "auto",
        max_length: int | None = None,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path).resolve()
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {self.checkpoint_path}")

        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        checkpoint = torch.load(
            self.checkpoint_path,
            map_location=self.device,
            weights_only=False,
        )
        tokenizer_path = self.checkpoint_path.parent / "tokenizer"
        if not tokenizer_path.is_dir():
            raise FileNotFoundError(f"Tokenizer not found: {tokenizer_path}")

        self.tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_path,
            local_files_only=True,
        )
        self.model = BertEmailClassifier(
            num_labels=int(checkpoint["num_labels"]),
            dropout=float(checkpoint["dropout"]),
            bert_config=checkpoint["bert_config"],
        ).to(self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()
        self.label_names = list(checkpoint["label_names"])
        self.max_length = max_length or int(checkpoint["max_length"])

    @torch.inference_mode()
    def predict(self, content: str) -> dict:
        started = time.perf_counter()
        encoded = self.tokenizer(
            content,
            max_length=self.max_length,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )
        encoded = {name: value.to(self.device) for name, value in encoded.items()}
        probabilities = torch.softmax(self.model(**encoded), dim=-1)[0].cpu()
        label_id = int(probabilities.argmax().item())
        duration = time.perf_counter() - started
        return {
            "label": self.label_names[label_id],
            "confidence": float(probabilities[label_id].item()),
            "probabilities": {
                label: float(probabilities[index].item())
                for index, label in enumerate(self.label_names)
            },
            "duration": duration,
        }


def _get_predictor(
    checkpoint_path: str | Path,
    device: str,
    max_length: int | None,
) -> SpamPredictor:
    path = str(Path(checkpoint_path).resolve())
    key = (path, device)
    predictor = _PREDICTORS.get(key)
    if predictor is None or (
        max_length is not None and predictor.max_length != max_length
    ):
        predictor = SpamPredictor(
            path,
            device=device,
            max_length=max_length,
        )
        _PREDICTORS[key] = predictor
    return predictor


def bert_predict(
    content: str,
    model_path: str | Path,
    *,
    device: str = "auto",
    max_length: int | None = None,
) -> dict:
    """Classify one email content string with a saved BERT checkpoint."""
    if not isinstance(content, str) or not content.strip():
        raise ValueError("content must be a non-empty string")
    predictor = _get_predictor(model_path, device, max_length)
    return predictor.predict(content)


def clear_predictor_cache() -> None:
    _PREDICTORS.clear()
