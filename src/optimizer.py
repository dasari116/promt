"""
optimizer.py

Automated optimization loop (no human editing prompts by hand):

  1. Take the best-performing prompt variant from the baseline scoreboard.
  2. Collect its worst-performing (incorrect) examples.
  3. Feed the LLM the current prompt + those failure cases and ask it to
     propose a revised prompt that would fix them.
  4. Re-evaluate the revision on the FULL dataset.
  5. Keep the revision only if it's genuinely better than the prompt it
     was derived from; otherwise keep the original and try again.
  6. Repeat for N iterations, logging every attempt (kept or discarded)
     so the score progression across iterations is visible, not just
     the final result.
"""

import json
import re
from pathlib import Path

from evaluator import evaluate
from llm_client import call_llm
from run_variant import load_dataset, load_prompt_template, run_variant

LOGS_DIR = Path(__file__).resolve().parent.parent / "logs"

REVISION_PROMPT_TEMPLATE = """You are improving a prompt used to classify customer
support tickets into priority levels: low, medium, high, critical.

CURRENT PROMPT:
---
{current_prompt}
---

This prompt got the following examples WRONG (showing the ticket text,
the correct label, and what the model actually output):

{failure_examples}

Write an improved version of the prompt that would be more likely to get
these specific examples right, while still working correctly on cases it
already handles well. Keep the same {{text}} placeholder for the ticket
content, and keep the required output format the same as the current
prompt (do not change JSON-vs-plain-word-vs-reasoning style unless that
is clearly the cause of the errors).

Output ONLY the revised prompt text, nothing else -- no preamble, no
explanation, no markdown fences.
"""


def format_failures(dataset, outputs, refs, ids, wrong_idx, max_examples=6):
    chunks = []
    for i in wrong_idx[:max_examples]:
        chunks.append(
            f"- Ticket: {dataset[i]['text'][:300]}\n"
            f"  Correct label: {refs[i]}\n"
            f"  Model output: {outputs[i]!r}"
        )
    return "\n".join(chunks)


def propose_revision(current_prompt: str, failure_block: str) -> str:
    prompt = REVISION_PROMPT_TEMPLATE.format(
        current_prompt=current_prompt, failure_examples=failure_block
    )
    revised = call_llm(prompt, temperature=0.4, max_tokens=800)
    revised = revised.strip()
    # strip accidental markdown fences
    revised = re.sub(r"^```[a-zA-Z]*\n|\n```$", "", revised).strip()
    if "{text}" not in revised:
        # guard against the model dropping the placeholder; fall back to
        # appending the ticket so the loop can't silently break
        revised += "\n\nTicket: {text}\n"
    return revised


def optimize(seed_prompt_name: str, n_iterations: int = 3, temperature: float = 0.0):
    dataset = load_dataset()
    current_prompt = load_prompt_template(seed_prompt_name)
    current_name = seed_prompt_name

    outputs, refs, ids = run_variant(current_prompt, dataset=dataset, temperature=temperature)
    current_result = evaluate(outputs, refs)

    history = [{
        "iteration": 0,
        "source_prompt": current_name,
        "action": "seed",
        "accepted": True,
        "accuracy": current_result["accuracy"],
        "macro_f1": current_result["macro_f1"],
        "unparseable_rate": current_result["unparseable_rate"],
    }]

    for it in range(1, n_iterations + 1):
        wrong_idx = [i for i, (p, r) in enumerate(zip(current_result["parsed_labels"], refs)) if p != r]
        if not wrong_idx:
            history.append({"iteration": it, "action": "stopped_early",
                             "reason": "no incorrect examples left to learn from"})
            break

        failure_block = format_failures(dataset, outputs, refs, ids, wrong_idx)
        revised_prompt = propose_revision(current_prompt, failure_block)

        rev_outputs, rev_refs, rev_ids = run_variant(revised_prompt, dataset=dataset, temperature=temperature)
        rev_result = evaluate(rev_outputs, rev_refs)

        improved = (rev_result["macro_f1"], rev_result["accuracy"]) > (
            current_result["macro_f1"], current_result["accuracy"]
        )

        entry = {
            "iteration": it,
            "action": "proposed_revision",
            "accepted": improved,
            "prev_accuracy": current_result["accuracy"],
            "prev_macro_f1": current_result["macro_f1"],
            "candidate_accuracy": rev_result["accuracy"],
            "candidate_macro_f1": rev_result["macro_f1"],
            "candidate_unparseable_rate": rev_result["unparseable_rate"],
            "candidate_prompt_chars": len(revised_prompt),
            "current_prompt_chars": len(current_prompt),
        }
        history.append(entry)

        if improved:
            current_prompt = revised_prompt
            outputs, refs, current_result = rev_outputs, rev_refs, rev_result

    LOGS_DIR.mkdir(exist_ok=True)
    with (LOGS_DIR / "optimization_history.json").open("w") as f:
        json.dump(history, f, indent=2)

    with (LOGS_DIR / "optimized_prompt.txt").open("w") as f:
        f.write(current_prompt)

    print(json.dumps(history, indent=2))
    print(f"\nFinal accuracy: {current_result['accuracy']:.3f}, macro-F1: {current_result['macro_f1']:.3f}")
    print("Optimized prompt written to logs/optimized_prompt.txt")
    return history, current_prompt


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("seed_prompt", help="e.g. v5_rubric_based.txt — usually the baseline winner")
    parser.add_argument("--iterations", type=int, default=3)
    args = parser.parse_args()
    optimize(args.seed_prompt, n_iterations=args.iterations)
