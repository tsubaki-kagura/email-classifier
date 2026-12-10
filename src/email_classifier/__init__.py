from email_classifier.data import load_data, tag_dist_analysis, sentence_length_analysis, abnormal_length_analysis


def main() -> None:
    dataset = load_data()
    tag_dist_analysis(dataset['label'])
    sentence_length_analysis(dataset['content'])
    abnormal_length_analysis(dataset)
