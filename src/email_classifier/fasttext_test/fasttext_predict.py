import fasttext
from .config import Config


def predict(text):
    config = Config()
    model = fasttext.load_model(str(config.model_path))
    result = model.predict(text)
    label = result[0][0].replace('__label__', '')
    return '垃圾邮件' if label == 'spam' else '正常邮件'


if __name__ == '__main__':
    text = 'This is a test email'
    print(predict(text))
