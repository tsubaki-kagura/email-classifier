from email_classifier.data import load_data, sentence_length_analysis


def main() -> None:
    data = load_data()
    sentence_length_analysis(data['content'])
