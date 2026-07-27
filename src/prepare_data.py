"""
prepare_data.py

Builds data/tickets.jsonl: a small, balanced, labeled dataset for the
ticket-priority classification task, sampled from the raw Kaggle
"Customer Support Ticket Dataset" CSV.

Usage:
    python src/prepare_data.py --source /path/to/customer_support_tickets.csv \
        --n-per-class 12 --seed 42

Ground truth = the dataset's own "Ticket Priority" column, collapsed to
four canonical labels: low / medium / high / critical.

Why this task: it's a real classification problem with an unambiguous
label already assigned by the original support process, no synthetic
labeling needed, and the classes are naturally balanced (~2000 each),
so a stratified sample gives a fair, non-trivial evaluation set.
"""

import argparse
import json
import random
import re
import sys
from pathlib import Path

import pandas as pd

CANONICAL_LABELS = ["low", "medium", "high", "critical"]


def clean_text(raw_text: str, product: str) -> str:
    """Replace the dataset's {product_purchased} placeholder with the
    actual product name and collapse whitespace, so the text reads as a
    normal ticket rather than a templated one."""
    text = raw_text.replace("{product_purchased}", product)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="/tmp/archive/customer_support_tickets.csv")
    parser.add_argument("--n-per-class", type=int, default=12,
                         help="examples per priority class (4 classes -> 4x this many total)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "data" / "tickets.jsonl"))
    args = parser.parse_args()

    if not Path(args.source).exists():
        print(f"ERROR: source CSV not found at {args.source}", file=sys.stderr)
        print("Download the 'Customer Support Ticket Dataset' (Kaggle) and pass --source", file=sys.stderr)
        sys.exit(1)

    df = pd.read_csv(args.source)
    df = df.dropna(subset=["Ticket Description", "Ticket Priority", "Product Purchased"])

    rng = random.Random(args.seed)
    rows = []
    for label in ["Low", "Medium", "High", "Critical"]:
        subset = df[df["Ticket Priority"] == label]
        # keep tickets with reasonably informative descriptions (not too short)
        subset = subset[subset["Ticket Description"].str.len() > 120]
        idx = list(subset.index)
        rng.shuffle(idx)
        chosen = idx[: args.n_per_class]
        for i in chosen:
            r = df.loc[i]
            rows.append({
                "id": f"t{int(r['Ticket ID'])}",
                "text": clean_text(r["Ticket Description"], r["Product Purchased"]),
                "subject": r["Ticket Subject"],
                "label": label.lower(),
            })

    rng.shuffle(rows)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")

    counts = {}
    for r in rows:
        counts[r["label"]] = counts.get(r["label"], 0) + 1

    print(f"Wrote {len(rows)} examples to {out_path}")
    print(f"Class balance: {counts}")


if __name__ == "__main__":
    main()
