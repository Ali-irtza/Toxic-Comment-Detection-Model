import numpy as np
import pytest

from toxicity.model import LABELS, classify, normalize_text


def test_whitespace_cleanup_does_not_rewrite_or_drop_meaning():
    assert normalize_text(' I do NOT\n agree — naïve? ') == 'I do NOT agree — naïve?'


@pytest.mark.parametrize('text', ['', '  ', '12345', 'x' * 5001])
def test_invalid_text_is_rejected(text):
    with pytest.raises(ValueError):
        classify(text)


def test_real_artifact_produces_six_finite_decisions():
    result = classify('Thank you for sharing this helpful explanation.')
    assert tuple(row['label'] for row in result) == LABELS
    assert all(np.isfinite(row['margin']) for row in result)
    assert all(row['flagged'] == (row['margin'] > 0) for row in result)


def test_training_split_keeps_duplicates_together():
    import pandas as pd
    from train import split_data
    texts = ['Same text', ' same\ntext ', 'Other comment', 'Another example', 'Last text', 'More text']
    frame = pd.DataFrame({'comment_text': texts, **{label: [0] * len(texts) for label in LABELS}})
    _, train_ids, holdout_ids, groups = split_data(frame)
    assert not set(groups.iloc[train_ids]) & set(groups.iloc[holdout_ids])
