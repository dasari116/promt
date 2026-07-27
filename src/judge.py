"""
judge.py

This task is classification with real ground truth, so per the task
brief (section 2.3) the primary evaluator is exact-match / F1, computed
in evaluator.py -- NOT an LLM-as-judge. That's a deliberate choice: an
exact-match evaluator against a fixed 4-way label set is not gameable
in the way a free-form rubric judge is, so it doesn't need the same
scrutiny.

We do use a narrow, secondary LLM-as-judge for exactly one thing:
deciding whether a model output that used a synonym instead of the
canonical word (e.g. "urgent" -> is that "critical"?) should count as
correct. That's the one place in this pipeline where a judgment call
is being made instead of a string comparison, so it's the one place
judge-gaming matters -- see judge_spotcheck() and the README section
"Guarding against judge gaming" for the manual audit of this judge.

If you swap this project to a genuinely open-ended task, replace
`judge_equivalence` with a full rubric-scoring judge and spot-check
*that* instead -- the harness (judge_spotcheck) is written to work with
any judge function that returns a boolean/score.
"""

import re

from llm_client import call_llm

JUDGE_PROMPT_TEMPLATE = """You are auditing a support-ticket priority classifier.
The model was supposed to answer with one of: low, medium, high, critical.

Instead it produced this raw output:
---
{raw_output}
---

The ground-truth priority is: {true_label}

Question: does the model's output, interpreted charitably but honestly,
mean the SAME priority level as the ground truth? Answer with exactly one
word: YES or NO.
"""


def judge_equivalence(raw_output: str, true_label: str) -> bool:
    """Ask the LLM whether a synonym/ambiguous raw output matches true_label."""
    prompt = JUDGE_PROMPT_TEMPLATE.format(raw_output=raw_output, true_label=true_label)
    response = call_llm(prompt, temperature=0.0, max_tokens=10)
    return bool(re.search(r"\bYES\b", response, flags=re.IGNORECASE))


def judge_spotcheck(cases, human_labels):
    """
    cases: list of dicts {"raw_output": str, "true_label": str}
    human_labels: list of bool, the *human's* own judgment of equivalence
                  for the same cases (must supply >=10 for a meaningful check)

    Returns agreement stats comparing the judge's calls to the human's,
    and the list of disagreements for manual write-up in the README.
    """
    assert len(cases) == len(human_labels)
    judge_calls = [judge_equivalence(c["raw_output"], c["true_label"]) for c in cases]

    agreements = [j == h for j, h in zip(judge_calls, human_labels)]
    agreement_rate = sum(agreements) / len(agreements) if agreements else 0.0

    disagreements = [
        {
            "raw_output": cases[i]["raw_output"],
            "true_label": cases[i]["true_label"],
            "judge_said": judge_calls[i],
            "human_said": human_labels[i],
        }
        for i in range(len(cases)) if not agreements[i]
    ]

    return {
        "n_checked": len(cases),
        "agreement_rate": agreement_rate,
        "judge_calls": judge_calls,
        "human_labels": human_labels,
        "disagreements": disagreements,
    }
