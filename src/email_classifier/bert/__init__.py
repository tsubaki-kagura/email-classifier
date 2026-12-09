"""BERT-based Chinese email spam classification."""

__all__ = ["bert_predict", "bert_train", "load_data"]


def bert_train(*args, **kwargs):
    from .train import bert_train as implementation

    return implementation(*args, **kwargs)


def bert_predict(*args, **kwargs):
    from .predict import bert_predict as implementation

    return implementation(*args, **kwargs)


def load_data(*args, **kwargs):
    from .data import load_data as implementation

    return implementation(*args, **kwargs)
