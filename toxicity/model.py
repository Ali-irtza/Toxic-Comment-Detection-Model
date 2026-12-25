"""Prediction with the repository's own trained TF-IDF + linear SVM pipeline."""
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LABELS = ('toxic', 'severe_toxic', 'obscene', 'threat', 'insult', 'identity_hate')
DISPLAY = {'toxic': 'Toxic', 'severe_toxic': 'Severe toxicity', 'obscene': 'Obscenity',
           'threat': 'Threat', 'insult': 'Insult', 'identity_hate': 'Identity hate'}
MAX_TEXT = 5000


def normalize_text(text):
    """Preserve words, punctuation, negation and identity terms; normalize whitespace."""
    return re.sub(r'\s+', ' ', str(text)).strip()


def sha256(path):
    with open(path, 'rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


@lru_cache(maxsize=1)
def load_model():
    metadata = json.loads((ROOT / 'models/metadata.json').read_text())
    path = ROOT / 'models/toxicity.joblib'
    if sha256(path) != metadata['artifact_sha256']:
        raise ValueError('Model checksum mismatch. Restore the repository artifact or retrain it.')
    # Only load this repository artifact. Never accept uploaded joblib/pickle files.
    return joblib.load(path)


def classify(text, pipeline=None):
    text = normalize_text(text)
    if not text or not any(c.isalpha() for c in text):
        raise ValueError('Enter readable English text before analyzing.')
    if len(text) > MAX_TEXT:
        raise ValueError(f'Keep the comment under {MAX_TEXT:,} characters.')
    pipeline = pipeline if pipeline is not None else load_model()
    margins = np.asarray(pipeline.decision_function([text])).reshape(-1)
    if margins.shape != (len(LABELS),) or not np.isfinite(margins).all():
        raise ValueError('The model returned an invalid result.')
    return [{'label': label, 'name': DISPLAY[label], 'flagged': bool(score > 0),
             'margin': float(score)} for label, score in zip(LABELS, margins)]
