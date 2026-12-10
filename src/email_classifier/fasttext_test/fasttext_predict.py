import fasttext
from config import Config

def predict(text):
    config=Config()
    model = fasttext.load_model(str(config.model_path))
    result = model.predict(text)
    return result[0][0].replace('__label__', '')

if __name__ == '__main__':
    text = 'This is a test email'
    print(predict(text))