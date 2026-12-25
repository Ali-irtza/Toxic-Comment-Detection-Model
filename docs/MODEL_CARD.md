# Model card and evaluation

## Intended use

An English-language educational moderation demo. Review comments or extract text from an image, inspect the text, then classify six overlapping Jigsaw labels. Predictions need human review. Do not use them to punish people, decide account access automatically, or assess a real-world threat.

## Model

Word-level TF-IDF (40,000 maximum features, unigrams/bigrams, min_df=2, sublinear TF) plus six one-vs-rest LinearSVC classifiers. No stop words are removed, so negation is retained. The decision threshold is zero. Scores are uncalibrated SVM margins, not probabilities or confidence percentages. Labels may overlap.

The bundled artifact was trained with scikit-learn 1.8.0. `models/metadata.json` records its SHA-256, label order and dataset checksum. Only this repository's trusted artifact is loaded; uploaded pickle/joblib files are never accepted. The app runs inference on the training partition's model, not a refit on the holdout.

## Data and split

The repository's legacy CSV is attributed to the [Jigsaw Toxic Comment Classification Challenge](https://www.kaggle.com/competitions/jigsaw-toxic-comment-classification-challenge/data). It differs from the historical notebook input. The legacy export requires cp1250 decoding; it is not the canonical UTF-8 Kaggle file. See [data provenance](../data/README.md).

- Parsed rows: 149,522.
- Excluded rows: 34, due to invalid labels, empty text or spill columns. Reason counts overlap.
- Retained comments: 149,488; unique normalized text groups: 149,246.
- Training: 119,580; holdout: 29,908.
- GroupShuffleSplit, 80/20 groups, seed 42. Casefolded, whitespace-normalized duplicate comments stay in the same partition. Verified group overlap: zero. Near duplicates may remain.
- TF-IDF is fitted on training text only. No thresholds were selected using the holdout.

## Held-out text results

| Metric | Model | All-negative baseline |
| --- | --- | --- |
| Micro F1 | 0.719 | 0.000 |
| Macro F1 | 0.557 | 0.000 |
| Exact-match accuracy | 91.959% | 89.752% |
| Hamming loss | 0.0181 | — |

| Label | Precision | Recall | F1 | Holdout positives |
| --- | --- | --- | --- | --- |
| toxic | 0.873 | 0.686 | 0.768 | 2894 |
| severe_toxic | 0.573 | 0.304 | 0.397 | 309 |
| obscene | 0.879 | 0.700 | 0.780 | 1578 |
| threat | 0.720 | 0.207 | 0.321 | 87 |
| insult | 0.781 | 0.603 | 0.680 | 1455 |
| identity_hate | 0.670 | 0.280 | 0.395 | 275 |

[Machine-readable report](metrics.json). Exact-match accuracy requires all six labels to be correct for a comment. It is dominated by the many comments without positive labels. Low recall for threats and identity hate is a material limitation; a negative result is not a safety guarantee.

The earlier notebook reported 91.97% exact-match accuracy and approximately 0.71 micro F1. Those figures used a different input/split and are not a like-for-like comparison with this run.

## OCR and preprocessing

Tesseract reads English printed text after grayscale and autocontrast preprocessing. Images are limited to 8 MB and 12 million pixels, with a 12-second OCR timeout. Extracted text is shown for correction. Low-confidence words are not silently removed.

Automatic transformer grammar correction was removed from the inference path because it can alter wording, negation or identity references, and the old notebook did not measure its classification impact. This is a workflow decision, not a measured claim that removing it improves accuracy. The current text-only evaluation does not measure an OCR-to-classifier pipeline.

## Validation and limitations

Automated tests load the real trained artifact, exercise text submission in Streamlit, check duplicate-group separation and malformed-row exclusions, validate bad images and run Tesseract on an original clear printed-text fixture. This is not a real-world OCR benchmark. [Live deployment checks](LIVE_CHECKS.md) record the verified text and sample-image workflows.

Wikipedia talk-page data may not represent modern social media. Identity mentions, quoted abuse, sarcasm, reclaimed language, dialects, misspellings and non-English text can produce biased or incorrect predictions. No subgroup fairness study, probability calibration or external-domain evaluation has been performed.

The app sends no submissions to an external AI API and does not write an input database. Inputs still reach the hosting server; infrastructure may keep technical logs. Avoid private information.
