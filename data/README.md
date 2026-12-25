# Training data

Source: [Jigsaw Toxic Comment Classification Challenge](https://www.kaggle.com/competitions/jigsaw-toxic-comment-classification-challenge/data), Wikipedia talk-page comments with six binary labels.

The dataset description lists CC0 for the labels, with the underlying comment text governed by Wikipedia's CC BY-SA 3.0 terms. Consult the source terms before redistributing the comments. This repository does not bundle comment text in its current revision.

To reproduce the exact recorded run, retrieve `Dataset.zip` from [the original repository revision](https://github.com/Ali-irtza/Toxic-Comment-Detection-Model/blob/4f854281becdb26de2566b9e92f2a4ada843dd9a/Dataset.zip) (see `docs/metrics.json` for the extracted CSV SHA-256), extract `train.csv` into this ignored `data/` folder and run `python train.py --encoding cp1250`. The legacy archive remains in Git history; it is removed from the current tree to keep the app source focused.

Alternatively obtain the canonical training CSV from Kaggle under its access terms, place it at `data/train.csv` and run `python train.py --encoding utf-8`. Different CSV bytes, row counts or encodings will produce different results.

The original bundled CSV is a legacy export: it contains extra unnamed columns and does not match the notebook's historical row count. Training excludes rows with non-binary labels, missing/empty comments or nonempty spill columns. `docs/metrics.json` records exclusions and the source checksum. It never silently repairs shifted labels.

Comments may contain offensive language and identity references. Text is used for moderation research; the labels are imperfect annotations, not judgments about people.
