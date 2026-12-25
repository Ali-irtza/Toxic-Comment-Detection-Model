import pandas as pd

from toxicity.model import LABELS
from train import read_training_data


def test_invalid_or_shifted_rows_are_excluded_without_relabeling(tmp_path):
    frame = pd.DataFrame({'comment_text': ['first', 'second', 'third', None],
                          **{label: [0, 0, 0, 0] for label in LABELS},
                          'Unnamed: 8': [None, None, 'spilled text', None]})
    frame.loc[1, 'threat'] = -1
    path = tmp_path / 'train.csv'
    frame.to_csv(path, index=False)
    clean, audit = read_training_data(path, 'utf-8')
    assert list(clean['comment_text']) == ['first']
    assert audit['excluded_rows'] == 3
    assert audit['invalid_label_rows'] == 1
    assert audit['extra_column_content_rows'] == 1
