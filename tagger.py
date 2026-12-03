
"""Product Review Tagger (rule-based)
Provides tag_text(text) -> set(tags) and batch tagging CLI.
"""
import re, csv, argparse, json
from typing import Set, List

# Tag keyword rules (expandable)
TAG_KEYWORDS = {
    "battery": [r"\bbattery\b", r"\bcharge\b", r"\bcharging\b", r"\bpower\b", r"\bmah\b"],
    "screen": [r"\bscreen\b", r"\bdisplay\b", r"\bresolution\b", r"\bbrightness\b"],
    "price": [r"\bprice\b", r"\bcost\b", r"\bexpensive\b", r"\bcheap\b", r"\bvalue\b"],
    "delivery": [r"\bdelivery\b", r"\bship\b", r"\bshipping\b", r"\barrived\b", r"\blate\b"],
    "quality": [r"\bquality\b", r"\bbuild\b", r"\bmaterial\b", r"\bdurable\b", r"\bdefect\b"],
    "performance": [r"\bspeed\b", r"\bperformance\b", r"\bslow\b", r"\bfast\b", r"\blag\b"],
    "service": [r"\bcustomer service\b", r"\bsupport\b", r"\bservice\b", r"\brefund\b", r"\breturn\b"],
    "recommend": [r"\brecommend\b", r"\bwould buy\b", r"\bwould not buy\b", r"\bworth\b"],
    "appearance": [r"\bdesign\b", r"\blook\b", r"\bstyle\b", r"\bcolour\b", r"\bcolor\b"],
}

# Precompile regexes
COMPILED = { tag: [re.compile(pat, flags=re.I) for pat in pats] for tag, pats in TAG_KEYWORDS.items() }

def normalize(text: str) -> str:
    text = text.lower()
    # remove some punctuation but keep simple tokens
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def tag_text(text: str) -> List[str]:
    """Return list of tags found in text (may be empty)."""
    if not text or not text.strip():
        return []
    norm = normalize(text)
    tags = []
    for tag, patterns in COMPILED.items():
        for pat in patterns:
            if pat.search(norm):
                tags.append(tag)
                break
    return sorted(tags)

def tag_csv(input_csv: str, output_csv: str, text_col: str = 'review'):
    import pandas as pd
    df = pd.read_csv(input_csv)
    if text_col not in df.columns:
        raise ValueError(f"Column '{text_col}' not found in input CSV.")
    df['predicted_tags'] = df[text_col].fillna('').apply(lambda t: ','.join(tag_text(t)))
    df.to_csv(output_csv, index=False)
    print(f"Wrote tagged output to: {output_csv}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True, help='input CSV file with a "review" column')
    parser.add_argument('--output', required=True, help='output CSV file to write with predicted_tags column')
    args = parser.parse_args()
    tag_csv(args.input, args.output)
