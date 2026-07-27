"""
variance.py

LLMs are non-deterministic, so a single scoreboard run is not trustworthy
on its own. This runs every prompt variant N times (default 3) and reports
the mean, min, max, and standard deviation of accuracy and macro-F1 --
so the scoreboard reports a spread, not a single number treated as truth.
"""

import json
import statistics as stats
from pathlib import Path

from evaluator import evaluate
from run_variant import load_dataset, load_prompt_template, run_variant

PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"
LOGS_DIR = Path(__file__).resolve().parent.parent / "logs"


def repeated_eval(prompt_file: str, dataset, n_runs: int = 3, temperature: float = 0.3):
    template = load_prompt_template(prompt_file)
    accs, f1s, runs = [], [], []
    for run_idx in range(n_runs):
        outputs, refs, ids = run_variant(template, dataset=dataset, temperature=temperature)
        result = evaluate(outputs, refs)
        accs.append(result["accuracy"])
        f1s.append(result["macro_f1"])
        runs.append({
            "run": run_idx,
            "accuracy": result["accuracy"],
            "macro_f1": result["macro_f1"],
            "unparseable_rate": result["unparseable_rate"],
        })

    return {
        "prompt_file": prompt_file,
        "n_runs": n_runs,
        "temperature": temperature,
        "accuracy_mean": stats.mean(accs),
        "accuracy_stdev": stats.stdev(accs) if n_runs > 1 else 0.0,
        "accuracy_min": min(accs),
        "accuracy_max": max(accs),
        "macro_f1_mean": stats.mean(f1s),
        "macro_f1_stdev": stats.stdev(f1s) if n_runs > 1 else 0.0,
        "runs": runs,
    }


def main(n_runs: int = 3, temperature: float = 0.3):
    dataset = load_dataset()
    prompt_files = sorted(p.name for p in PROMPTS_DIR.glob("*.txt"))

    results = [repeated_eval(pf, dataset, n_runs=n_runs, temperature=temperature) for pf in prompt_files]

    LOGS_DIR.mkdir(exist_ok=True)
    out_path = LOGS_DIR / "variance_report.json"
    with out_path.open("w") as f:
        json.dump(results, f, indent=2)

    print(f"Wrote variance report to {out_path}")
    for r in results:
        print(f"  {r['prompt_file']:25s} acc {r['accuracy_mean']:.3f} "
              f"(±{r['accuracy_stdev']:.3f}, range {r['accuracy_min']:.3f}-{r['accuracy_max']:.3f})  "
              f"f1 {r['macro_f1_mean']:.3f} (±{r['macro_f1_stdev']:.3f})")

    return results


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-runs", type=int, default=3)
    parser.add_argument("--temperature", type=float, default=0.3)
    args = parser.parse_args()
    main(n_runs=args.n_runs, temperature=args.temperature)
