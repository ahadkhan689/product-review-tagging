
"""Run demo: tag sample reviews, merge with gold, evaluate, and save outputs."""
import os, pandas as pd
from tagger import tag_text, tag_csv
from evaluate import compute_metrics, read_multilabel

DATA_DIR = 'data'
OUT_DIR = 'sample_output'
os.makedirs(OUT_DIR, exist_ok=True)

in_csv = os.path.join(DATA_DIR, 'sample_reviews.csv')
pred_csv = os.path.join(OUT_DIR, 'predicted_tags.csv')

# Tag the reviews
df = pd.read_csv(in_csv)
df['predicted_tags'] = df['review'].fillna('').apply(lambda t: ','.join(tag_text(t)))
df.to_csv(pred_csv, index=False)
print('Wrote predictions to', pred_csv)

# Merge with gold for evaluation
gold = pd.read_csv(os.path.join(DATA_DIR, 'sample_labels.csv'))
merged = pd.merge(df, gold, on='id', how='left')
eval_csv = os.path.join(OUT_DIR, 'predictions_with_gold.csv')
merged.to_csv(eval_csv, index=False)
print('Wrote merged file to', eval_csv)

# Evaluate
from evaluate import read_multilabel, compute_metrics
gold_list, pred_list = read_multilabel(eval_csv)
p, r, f1 = compute_metrics(gold_list, pred_list)
print(f"Evaluation -> Precision: {p:.4f}, Recall: {r:.4f}, F1: {f1:.4f}")
