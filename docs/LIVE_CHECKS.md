# Live deployment checks

Verified December 26, 2026 at https://ali-irtza-toxic-comment-detector.streamlit.app/ on Python 3.12.

| Check | Observed result |
| --- | --- |
| Direct text submission | A synthetic insulting comment produced all six results, flagging toxic, obscenity and insult. This records the model's output, not a claim that every predicted label is correct. |
| Sample image preview | The original synthetic PNG loaded in the image tab. |
| Tesseract extraction | Extracted “Thank you for your helpful comment.” into the editable review field. |
| Reviewed-text classification | Returned six results with no categories flagged for that sample. |

The app runs with the included trained artifact and local OCR; no external model API credentials are configured or required. Tests also exercise editing the OCR output before classification.

These are functional smoke checks on simple examples, not a real-world OCR benchmark or a safety/fairness assessment. Consult the [model card](MODEL_CARD.md) for held-out classification metrics and limitations.
