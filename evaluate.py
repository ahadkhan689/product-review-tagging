
"""Simple evaluation script for multi-label tag predictions.
Expects CSVs with columns: id, review, gold_tags (comma-separated), predicted_tags (comma-separated)
"""
import pandas as pd
from sklearn.metrics import precision_score, recall_score, f1_score
from sklearn.preprocessing import MultiLabelBinarizer

def read_multilabel(csv_path):
    df = pd.read_csv(csv_path)
    def split_tags(s):
        if pd.isna(s): return []
        return [t.strip() for t in str(s).split(',') if t.strip()]
    ids = df.get('id', pd.Series(range(len(df))))
    gold = df['gold_tags'].apply(split_tags).tolist()
    pred = df['predicted_tags'].apply(split_tags).tolist()
    return gold, pred

def compute_metrics(gold, pred):
    mlb = MultiLabelBinarizer()
    Yg = mlb.fit_transform(gold + pred)  # ensure consistent classes
    Yg = Yg[:len(gold)]
    Yp = mlb.transform(pred)
    # micro-averaged metrics for multi-label
    precision = precision_score(Yg, Yp, average='micro', zero_division=0)
    recall = recall_score(Yg, Yp, average='micro', zero_division=0)
    f1 = f1_score(Yg, Yp, average='micro', zero_division=0)
    return precision, recall, f1

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--pred_csv', required=True, help='CSV with id, review, gold_tags, predicted_tags')
    args = parser.parse_args()
    gold, pred = read_multilabel(args.pred_csv)
    p, r, f1 = compute_metrics(gold, pred)
    print(f"Precision: {p:.4f}, Recall: {r:.4f}, F1: {f1:.4f}")
