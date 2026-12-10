"""BERT 中文垃圾邮件分类子包。

对外接口集中在包入口，方便 FastAPI 或其他模块直接导入：

    from email_classifier.bert import bert_train, bert_predict

训练和预测会加载较大的 PyTorch/Transformers 依赖，因此使用延迟导入，
避免其他组员只导入数据分析模块时也触发 BERT 初始化。
"""

__all__ = ["bert_predict", "bert_train", "load_data", "predict_email"]


def bert_train(*args, **kwargs):
    """延迟导入训练实现，实际逻辑位于 train.py。"""
    from .train import bert_train as implementation

    return implementation(*args, **kwargs)


def bert_predict(*args, **kwargs):
    """延迟导入预测实现，实际逻辑位于 predict.py。"""
    from .predict import bert_predict as implementation

    return implementation(*args, **kwargs)


def predict_email(*args, **kwargs):
    """团队统一预测入口；默认只需要传入邮件正文。"""
    from .predict import predict_email as implementation

    return implementation(*args, **kwargs)


def load_data(*args, **kwargs):
    """延迟导入数据加载实现，实际逻辑位于 data.py。"""
    from .data import load_data as implementation

    return implementation(*args, **kwargs)
