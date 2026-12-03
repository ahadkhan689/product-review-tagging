
# Product Review Tagging - Resubmission Package
**Author:** Ahad Khan
**Project:** Product Review Tagging (rule-based tagger)
**Purpose:** This package contains the full source code, a sample dataset, a Jupyter notebook demo, evaluation scripts, and instructions to run the project. This resubmission addresses the feedback requesting executable source files and reproducible results.

## Contents
- `tagger.py` : Main rule-based tagging module (executable as script and importable).
- `evaluate.py` : Simple evaluation script computing precision, recall, F1 against labeled test data.
- `run_demo.py` : Runs the demo end-to-end (tagging + evaluation) and writes sample outputs.
- `data/` : Contains `sample_reviews.csv` (input) and `sample_labels.csv` (gold labels) for evaluation.
- `notebook/` : `Product_Review_Tagging_Demo.ipynb` — a walkthrough notebook demonstrating usage and visual outputs.
- `requirements.txt` : Packages needed to run the project.
- `README_for_resubmission.md` : This file — explains what's included and how to run.
- `sample_output/` : Example predicted tags created by `run_demo.py`.

## How to run
1. Create a Python environment and install requirements:
   ```bash
   python -m venv venv
   source venv/bin/activate   # or venv\Scripts\activate on Windows
   pip install -r requirements.txt
   ```
2. Run the demo (produces tagged CSV and evaluation metrics):
   ```bash
   python run_demo.py
   ```
   This will produce files in `sample_output/` and print precision/recall/F1 values.

## Design overview
This project uses a **rule-based tagging pipeline** implemented in `tagger.py`. It is intentionally lightweight and dependency-minimal so evaluators can run it easily without downloading large NLP models. The tagger:
- normalizes text (lowercasing, punctuation removal),
- applies regex / keyword lists for each tag (e.g., `battery`, `screen`, `delivery`, `price`, `quality`, `performance`, `service`),
- supports multi-label tagging (a review can have multiple tags),
- exposes both a `tag_text()` function and a CLI interface for batch tagging CSV files.

## Evaluation
`evaluate.py` computes micro-precision, micro-recall, and micro-F1 over the provided gold labels in `data/sample_labels.csv`.

## Notes for reviewers
- The rule lists are in `tagger.py` and can be extended quickly.
- If you want a spaCy-based or ML-based implementation, I can include an optional notebook and instructions to train a classifier (requires larger data/model downloads). For quick reproducibility, this rule-based system is self-contained.

