"""
run_variant.py

Runs a single prompt variant against the full dataset and returns
(raw_outputs, references). Used directly by baseline scoring, the
variance harness, and the optimizer -- all of them call `run_variant`
rather than duplicating LLM-call logic.
"""

import json
from pathlib import Path

from llm_client import call_llm

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "tickets.jsonl"
PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"


def load_dataset(path=DATA_PATH):
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_prompt_template(name_or_path):
    p = Path(name_or_path)
    if not p.exists():
        p = PROMPTS_DIR / name_or_path
    return p.read_text()


def run_variant(prompt_template: str, dataset=None, temperature: float = 0.0):
    """Returns (raw_outputs: list[str], references: list[str], ids: list[str])."""
    if dataset is None:
        dataset = load_dataset()

    raw_outputs, references, ids = [], [], []
    for row in dataset:
        prompt = prompt_template.format(text=row["text"])
        output = call_llm(prompt, temperature=temperature)
        raw_outputs.append(output)
        references.append(row["label"])
        ids.append(row["id"])

    return raw_outputs, references, ids


if __name__ == "__main__":
    import argparse
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from evaluator import evaluate

    parser = argparse.ArgumentParser()
    parser.add_argument("prompt_file", help="e.g. v1_baseline.txt")
    parser.add_argument("--temperature", type=float, default=0.0)
    args = parser.parse_args()

    template = load_prompt_template(args.prompt_file)
    outputs, refs, ids = run_variant(template, temperature=args.temperature)
    result = evaluate(outputs, refs)
    print(json.dumps({k: v for k, v in result.items() if k != "parsed_labels"}, indent=2))
