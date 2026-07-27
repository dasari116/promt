"""
evaluator.py

Scores model predictions against ground truth for the ticket-priority
classification task.

Primary metric: exact match + macro-F1 over the 4 canonical labels,
after normalizing the model's raw text into one of {low, medium, high,
critical}.

Because prompt variants ask for different output shapes (a bare word, a
JSON object, or free text ending in "ANSWER: <label>"), parsing itself
is part of what we're testing -- a prompt that produces unparseable
output should score worse, not get a free pass. Unparseable output is
scored as incorrect, not silently dropped.

Secondary check: for outputs that don't parse into an exact canonical
label but *do* contain a clear synonym (e.g. "urgent" instead of
"critical"), we optionally defer to judge.py rather than auto-failing
them -- see judge.py and README for why, and the judge-gaming spot
check that guards this step.
"""

import json
import re
from collections import Counter

CANONICAL = {"low", "medium", "high", "critical"}

SYNONYMS = {
    "urgent": "critical",
    "emergency": "critical",
    "severe": "critical",
    "major": "high",
    "important": "high",
    "moderate": "medium",
    "minor": "low",
    "trivial": "low",
}


def parse_prediction(raw_text: str):
    """Return (label_or_None, was_synonym_match: bool)."""
    if raw_text is None:
        return None, False
    text = raw_text.strip()

    # Try strict JSON: {"priority": "..."}
    try:
        obj = json.loads(text)
        if isinstance(obj, dict) and "priority" in obj:
            candidate = str(obj["priority"]).strip().lower()
            if candidate in CANONICAL:
                return candidate, False
    except (json.JSONDecodeError, TypeError):
        pass

    # Try "ANSWER: <label>" pattern (chain-of-thought variant)
    m = re.search(r"ANSWER:\s*([A-Za-z]+)", text, flags=re.IGNORECASE)
    if m:
        candidate = m.group(1).strip().lower()
        if candidate in CANONICAL:
            return candidate, False
        if candidate in SYNONYMS:
            return SYNONYMS[candidate], True

    # Try a bare word / word embedded anywhere, preferring an exact word match
    lowered = text.lower()
    words = re.findall(r"[a-z]+", lowered)
    for w in words:
        if w in CANONICAL:
            return w, False
    for w in words:
        if w in SYNONYMS:
            return SYNONYMS[w], True

    return None, False


def evaluate(predictions, references):
    """
    predictions: list of raw model output strings
    references: list of ground-truth labels (low/medium/high/critical)

    Returns a dict with accuracy, macro_f1, per-class stats, and the list
    of parsed labels/unparseable & synonym-matched indices (for judge
    spot-checking and manual review).
    """
    assert len(predictions) == len(references)
    n = len(predictions)

    parsed_labels = []
    unparseable_idx = []
    synonym_idx = []

    for i, raw in enumerate(predictions):
        label, was_synonym = parse_prediction(raw)
        if label is None:
            unparseable_idx.append(i)
            parsed_labels.append(None)
        else:
            if was_synonym:
                synonym_idx.append(i)
            parsed_labels.append(label)

    correct = sum(1 for p, r in zip(parsed_labels, references) if p == r)
    accuracy = correct / n if n else 0.0

    # macro F1
    per_class = {}
    for cls in sorted(CANONICAL):
        tp = sum(1 for p, r in zip(parsed_labels, references) if p == cls and r == cls)
        fp = sum(1 for p, r in zip(parsed_labels, references) if p == cls and r != cls)
        fn = sum(1 for p, r in zip(parsed_labels, references) if p != cls and r == cls)
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        per_class[cls] = {"precision": precision, "recall": recall, "f1": f1, "support": tp + fn}

    macro_f1 = sum(v["f1"] for v in per_class.values()) / len(per_class)

    return {
        "n": n,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "per_class": per_class,
        "parsed_labels": parsed_labels,
        "unparseable_idx": unparseable_idx,
        "synonym_idx": synonym_idx,
        "unparseable_rate": len(unparseable_idx) / n if n else 0.0,
    }
