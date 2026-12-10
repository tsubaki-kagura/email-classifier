from email_classifier.data import load_data, sentence_length_analysis, abnormal_length_analysis


def main() -> None:
    abnormal_length_analysis(load_data())
