"""Reproduce training and evaluate on a held-out, duplicate-grouped split."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, f1_score, hamming_loss
from sklearn.model_selection import GroupShuffleSplit
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from toxicity.model import LABELS, ROOT, normalize_text, sha256


def split_data(frame):
    frame = frame.dropna(subset=['comment_text']).copy()
    frame['comment_text'] = frame['comment_text'].map(normalize_text)
    frame = frame[frame['comment_text'].str.len() > 0].reset_index(drop=True)
    if not frame[list(LABELS)].isin([0, 1]).all().all():
        raise ValueError('All six label columns must contain binary values.')
    groups = frame['comment_text'].str.casefold()
    train, test = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=42).split(frame, groups=groups))
    assert not set(groups.iloc[train]) & set(groups.iloc[test])
    return frame, train, test, groups


def read_training_data(data, encoding='cp1250'):
    raw = pd.read_csv(data, encoding=encoding, low_memory=False)
    required = ['comment_text', *LABELS]
    if not set(required).issubset(raw.columns):
        raise ValueError('CSV must contain comment_text and all six label columns.')
    labels = raw[list(LABELS)].apply(pd.to_numeric, errors='coerce')
    binary = labels.isin([0, 1]).all(axis=1)
    text_present = raw['comment_text'].notna() & raw['comment_text'].fillna('').map(normalize_text).str.len().gt(0)
    spill = raw.filter(regex='^Unnamed:').notna().any(axis=1)
    keep = binary & text_present & ~spill
    clean = raw.loc[keep, required].copy()
    clean[list(LABELS)] = labels.loc[keep].astype(np.int8)
    audit = {'parsed_rows': len(raw), 'excluded_rows': int((~keep).sum()),
             'invalid_label_rows': int((~binary).sum()), 'missing_or_empty_text_rows': int((~text_present).sum()),
             'extra_column_content_rows': int(spill.sum()), 'encoding': encoding}
    return clean, audit


def train(data, output=ROOT / 'models', report_path=ROOT / 'docs/metrics.json', encoding='cp1250'):
    data, output, report_path = Path(data), Path(output), Path(report_path)
    clean, audit = read_training_data(data, encoding)
    frame, train_ids, test_ids, groups = split_data(clean)
    y = frame[list(LABELS)].to_numpy(dtype=np.int8)
    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(max_features=40000, ngram_range=(1, 2), min_df=2, sublinear_tf=True, dtype=np.float32)),
        ('classifier', OneVsRestClassifier(LinearSVC(C=1., random_state=42, dual='auto', max_iter=5000), n_jobs=1))])
    pipeline.fit(frame['comment_text'].iloc[train_ids], y[train_ids])
    predicted = pipeline.predict(frame['comment_text'].iloc[test_ids])
    baseline = np.zeros_like(y[test_ids])
    report = {
        'dataset_sha256': sha256(data), 'seed': 42, 'data_audit': audit,
        'split': '80/20 GroupShuffleSplit; casefolded whitespace-normalized comments stay in one partition',
        'rows': len(frame), 'unique_text_groups': int(groups.nunique()),
        'training_rows': len(train_ids), 'holdout_rows': len(test_ids), 'group_overlap': 0,
        'features': 'word TF-IDF, 40,000 maximum features, unigrams/bigrams, min_df=2, sublinear TF, no stop-word removal',
        'classifier': 'OneVsRestClassifier(LinearSVC(C=1, random_state=42))',
        'metrics': {'subset_accuracy': accuracy_score(y[test_ids], predicted),
                    'micro_f1': f1_score(y[test_ids], predicted, average='micro', zero_division=0),
                    'macro_f1': f1_score(y[test_ids], predicted, average='macro', zero_division=0),
                    'hamming_loss': hamming_loss(y[test_ids], predicted)},
        'all_negative_baseline': {'subset_accuracy': accuracy_score(y[test_ids], baseline), 'micro_f1': 0., 'macro_f1': 0.},
        'per_label': classification_report(y[test_ids], predicted, target_names=LABELS, output_dict=True, zero_division=0),
        'scope': 'Text-only held-out evaluation. No OCR end-to-end or grammar-correction accuracy is measured.'}
    output.mkdir(parents=True, exist_ok=True)
    artifact = output / 'toxicity.joblib'
    joblib.dump(pipeline, artifact, compress=3)
    metadata = {'model_type': 'TF-IDF + one-vs-rest linear SVM', 'labels': list(LABELS),
                'sklearn_version': sklearn.__version__, 'artifact_sha256': sha256(artifact),
                'dataset_sha256': report['dataset_sha256'], 'training_rows': len(train_ids),
                'created_utc': datetime.now(timezone.utc).isoformat(), 'decision_threshold': 0.0}
    (output / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report['metrics'], indent=2), flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, default=ROOT / 'data/train.csv')
    parser.add_argument('--encoding', default='cp1250', help='Encoding of the repository CSV; use utf-8 for a canonical Kaggle export.')
    args = parser.parse_args()
    train(args.data, encoding=args.encoding)
