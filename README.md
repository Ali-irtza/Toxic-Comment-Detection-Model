# Toxic Comment Detector

**Paste an English comment or upload an image, review the text, and inspect six predicted toxicity categories.**

[Live demo](https://ali-irtza-toxic-comment-detector.streamlit.app/) · [Model card and results](docs/MODEL_CARD.md) · [Dataset provenance](data/README.md)

![Tests](https://github.com/Ali-irtza/Toxic-Comment-Detection-Model/actions/workflows/ci.yml/badge.svg)

A practical OCR + NLP project using Tesseract, TF-IDF and one-vs-rest linear SVM classifiers. The trained model is included, so the app works without a paid API, model download or retraining on startup.

## Features

- Direct text analysis and PNG/JPEG OCR.
- Editable OCR output before classification; no automatic grammar rewriting.
- Six overlapping labels: toxic, severe toxicity, obscenity, threat, insult and identity hate.
- Inspectable SVM margins, clearly distinguished from probabilities.
- Reproducible training, duplicate-grouped evaluation and automated checks.

## Run locally

Use Python 3.11 or 3.12. Install [Tesseract OCR](https://tesseract-ocr.github.io/tessdoc/Installation.html) with English language data and ensure `tesseract` is on PATH. On Debian/Ubuntu: `sudo apt-get install tesseract-ocr tesseract-ocr-eng`.

```bash
git clone https://github.com/Ali-irtza/Toxic-Comment-Detection-Model.git
cd Toxic-Comment-Detection-Model
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app.py
```

Text analysis works without Tesseract; image extraction requires it. Use **Try sample image** in the image tab or upload [the original sample image](samples/clear-comment.png) for a clear-text OCR check. The bundled joblib artifact is trusted project output; never load model files uploaded by users.

## Results

Evaluated on **29,908 held-out comments**, with normalized duplicate text groups kept out of the training partition:

| Metric | Result |
| --- | --- |
| Micro F1 | 0.719 |
| Macro F1 | 0.557 |
| Exact-match accuracy | 91.96% |
| All-negative exact-match baseline | 89.75% |

See the [per-label results and limitations](docs/MODEL_CARD.md) and [metrics JSON](docs/metrics.json). These metrics evaluate text classification, not OCR accuracy. In particular, threat recall is low; a negative prediction does not establish that content is harmless.

## Reproduce and test

The legacy dataset archive is no longer bundled in the current tree. [Data instructions](data/README.md) explain how to recover the exact CSV from Git history or obtain a canonical export from Kaggle. The two inputs are not interchangeable for reproducing the recorded metrics.

```bash
python train.py --data data/train.csv --encoding cp1250
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

Training rebuilds `models/toxicity.joblib`, its checksum metadata and `docs/metrics.json`. The feature vocabulary is learned from training text only. Tests use the included model and synthetic fixtures; no dataset download or API credentials are needed. GitHub Actions checks Python 3.11 and 3.12.

## Deploy

In Streamlit Community Cloud, select this repository, branch `main`, entrypoint `app.py`, and Python 3.12. `requirements.txt` installs Python dependencies and `packages.txt` installs Tesseract. No secrets are required.

## Project layout

| Path | Purpose |
| --- | --- |
| `app.py` | Text/image interface and results |
| `toxicity/model.py` | Trusted model loading and predictions |
| `toxicity/ocr.py` | Image validation and local OCR |
| `train.py` | Data audit, grouped split, training and evaluation |
| `models/` | Ready-to-run model and checksum metadata |
| `docs/` | Current model card, metrics and historical report |
| `notebooks/training.ipynb` | Notebook entrypoint to the same training script |
| `tests/` | Model, OCR, data and interface checks |

## Scope and credits

This is an English-language educational demo, not an automated moderation authority. Predictions can miss abuse and flag benign identity mentions or quotations. Submissions are processed on the app server without an external AI API; avoid sharing private information.

Original project by **Ali Irtza** (OCR and model training) and **Saad Naseer** (Flask backend and UI), as credited in the original notebook. The current Streamlit application replaces the Colab/ngrok deployment path. The [original report](docs/original-report.pdf) is retained as historical documentation; current implementation and evaluation details are above.
