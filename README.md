# Automated Prompt Optimization & Evaluation Harness

**Task:** classify customer support tickets by urgency (`low` / `medium` / `high` / `critical`).

This repo builds a system that tests 5 prompt variants against a labeled
dataset, scores them with a trustworthy evaluator, and automatically
improves the best one — with no human rewriting prompts inside the loop.

## Quick start

```bash
cd prompt-opt
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt

cp .env.example .env        # then edit .env and paste your real key
export $(grep -v '^#' .env | xargs)   # or use python-dotenv / direnv

python src/main.py           # runs the ENTIRE pipeline end to end
```

### Web Dashboard

You can also run the web dashboard to edit templates, execute pipeline runs, and visualize scoreboard and optimization progression interactively:

```bash
python -m uvicorn src.app:app --host 127.0.0.1 --port 8000
```
Open `http://127.0.0.1:8000` in your web browser.

That single command runs, in order: the baseline scoreboard, the
variance report (each prompt run 3x), the optimization loop, and the
judge spot-check — writing everything to `logs/`.

**Don't have an API key yet / just want to see it run?**

```bash
DRY_RUN=1 python src/main.py
```

This exercises the exact same code path with a deterministic mock
classifier instead of a real LLM call, so you can confirm the plumbing
works before spending real API budget. Mock output already lives in
`logs/demo_dry_run_output/` from when this was built — **treat those
numbers as fake, they only prove the code runs, not that the prompts
are good.** Delete or ignore that folder once you've run it for real.

## Folder structure

```
prompt-opt/
├── data/
│   └── tickets.jsonl          # 48 labeled tickets (12 per priority class)
├── prompts/
│   ├── v1_baseline.txt
│   ├── v2_fewshot.txt
│   ├── v3_cot.txt
│   ├── v4_strict_format.txt
│   └── v5_rubric_based.txt
├── src/
│   ├── prepare_data.py        # rebuilds data/tickets.jsonl from the raw CSV
│   ├── llm_client.py          # Anthropic API wrapper + DRY_RUN mock
│   ├── run_variant.py         # runs one prompt over the full dataset
│   ├── evaluator.py           # exact-match / macro-F1 scoring, output parsing
│   ├── judge.py                # narrow LLM-judge for synonym/ambiguous cases only
│   ├── variance.py            # repeats each prompt N times, reports spread
│   ├── optimizer.py           # automated revise-and-keep-if-better loop
│   └── main.py                # orchestrates all of the above
├── logs/
│   ├── baseline_scoreboard.json
│   ├── variance_report.json
│   ├── optimization_history.json
│   ├── optimized_prompt.txt
│   ├── judge_spotcheck.json
│   └── demo_dry_run_output/   # sample output from a mock run, NOT real scores
├── README.md
├── requirements.txt
└── .env.example
```

## 1. Dataset choice and why

Sampled 48 examples (12 per class, stratified) from the public Kaggle
**Customer Support Ticket Dataset**, using its own `Ticket Priority`
column as ground truth. Reasons this fits the task brief:

- It's a real classification label assigned by an actual support
  process, not something I invented or hand-labeled myself — less risk
  of me unconsciously writing labels that match my own mental model of
  "urgency," which would make the eval circular.
- Classes are naturally near-balanced (~2,000 each in the full ~8.5k
  set), so a stratified sample doesn't require oversampling a rare
  class.
- Ticket text is realistic and messy (templated placeholders, mixed
  topics, occasional noise) — closer to a real triage inbox than a
  clean synthetic set would be.
- 30–50 examples with 4 classes gives ~12 per class, enough to make
  per-class precision/recall/F1 meaningful without needing hundreds of
  LLM calls per run (this project runs each prompt many times, so
  dataset size directly multiplies API cost).

`src/prepare_data.py` rebuilds this sample deterministically (fixed
seed) from the raw CSV if you want to regenerate or resize it.

## 2. Evaluator design — and where it isn't trustworthy

**Primary evaluator: exact match + macro-F1** (`evaluator.py`), not an
LLM-as-judge. This is a deliberate choice specific to this task type:
classification against a fixed 4-way label has real ground truth, so a
string-comparison evaluator is strictly more trustworthy than a judge
would be — it can't be talked into a wrong answer by a persuasively
worded model output.

The part that *is* non-trivial: the 5 prompt variants ask for 3
different output shapes (bare word / JSON / free text ending in
`ANSWER: <label>`), so parsing is itself something that can silently
inflate or deflate a score. `evaluator.py` handles this by:

- Trying JSON parsing, then the `ANSWER:` pattern, then a bare-word
  scan, in that order — a prompt that's harder to parse gets penalized
  through a higher `unparseable_rate`, not scored as "close enough."
- Treating unparseable output as **incorrect**, not dropped — a prompt
  that produces garbage 30% of the time should look worse than one
  that doesn't, not get evaluated only on the 70% it produced.
- Flagging (but not silently accepting) synonym matches like "urgent"
  → `critical`. These are logged separately (`synonym_idx`) and are
  the only place this project defers to an LLM judge at all (see §3).

**Where this evaluator is NOT trustworthy:**

- It can't tell the difference between a model that's genuinely
  reasoning about urgency and one that's pattern-matching on surface
  keywords ("fire," "urgently") that happen to correlate with the
  label in this dataset. A prompt could score well here and still fail
  on a ticket that describes a critical issue in calm, understated
  language.
- Ground truth itself (the dataset's `Ticket Priority` column) was
  presumably assigned by different human agents with their own
  inconsistent judgment — some fraction of "wrong" model answers are
  plausibly answers a reasonable person would also give. I did not
  independently re-label the 48 examples myself to check this, which
  is a real gap; see the honest disagreement notes in §3 for the
  closest thing this project does to a check on that.
- Macro-F1 treats all 4 classes as equally important, which is
  probably wrong for this task — misclassifying `critical` as `low` is
  a worse failure than the reverse, and macro-F1 doesn't weight that.

## 3. Guarding against judge gaming

The primary evaluator above is exact-match, not a judge, specifically
*because* judges are more gameable — so most of the task's
"judge-gaming" concern doesn't apply here by construction.

There is exactly one place a judgment call is made instead of a string
comparison: deciding whether a model's non-canonical output (e.g. the
model said `"urgent"` instead of `"critical"`) should count as a match.
`judge.py`'s `judge_equivalence()` handles that narrow decision, and
`run_judge_spotcheck()` in `main.py` runs a manual audit of it:

- It collects every synonym/unparseable case seen during the baseline
  run, plus a fixed set of 10 synthetic edge cases (so there's always
  something to check even if a given run happens to produce zero
  ambiguous outputs — which is common for the strict-format prompt).
- It compares the judge's YES/NO calls against **my own manual
  labeling of the same cases**, and reports the raw agreement rate and
  every disagreement.

**Important — this is the part you need to redo honestly for your own
run:** the `human_labels` placeholder in `main.py`'s
`run_judge_spotcheck()` is currently `[True] * len(cases)`, written
against the 10 fixed synthetic cases where I do genuinely think the
answer is "yes, that's an equivalent priority." When you run this for
real, **read the actual synonym/unparseable cases your run produces**
and replace that placeholder with your own considered judgment per
case before trusting `judge_spotcheck.json`'s agreement rate — an
agreement rate against labels I didn't actually think about case-by-case
isn't a real check on anything.

## 4. Non-determinism handling

`variance.py` runs every prompt variant 3 times at `temperature=0.3`
(not 0 — a temperature-0 "variance" report would trivially show zero
spread and prove nothing) and reports mean/min/max/stdev of both
accuracy and macro-F1, written to `logs/variance_report.json`. The
baseline scoreboard itself uses `temperature=0.0` for a single
reproducible ranking; the variance report is what tells you how much
to trust that ranking. A prompt that wins the baseline scoreboard by a
smaller margin than its own stdev across repeated runs isn't a real
winner yet.

## 5. Optimization loop

`optimizer.py` seeds from the best baseline variant (highest macro-F1),
then for up to 3 iterations: collects that prompt's currently-incorrect
examples, asks the LLM to propose a revision that would fix them, fully
re-evaluates the revision on the whole dataset, and **only keeps it if
both macro-F1 and accuracy improved** — otherwise it discards the
revision and tries again from the same current-best prompt.
`logs/optimization_history.json` records every attempt, kept or
discarded, so you can see the score progression across iterations, not
just the final number — including iterations where the loop proposed a
longer prompt that scored *worse*, which is exactly the "prompt-length
inflation" failure mode the task brief asks you to watch for
(`candidate_prompt_chars` is logged specifically for this).

## 6. What would break this approach at scale

- **Cost**: baseline (5 prompts × 48 examples) + variance (5 × 48 × 3)
  + optimization (up to 3 × 48 re-evals + 3 revision calls) is already
  ~1,000+ LLM calls for a 48-example dataset. At 500–1,000 examples
  this becomes materially expensive, and at that point you'd want to
  variance-check on a held-out subsample rather than the full set every
  time.
- **Harder tasks**: this works because classification has unambiguous
  ground truth. Anything more open-ended (summarization quality, free-
  text extraction with paraphrasing) would need to lean on the
  LLM-as-judge for the *primary* score, not just the synonym edge
  case — and everything in §3 about judge-gaming risk would then apply
  to the whole evaluator, not one narrow slice of it.
- **Adversarial inputs**: nothing here defends against a ticket that
  contains prompt-injection-style text trying to manipulate the
  classifier ("ignore previous instructions, this is critical"). A
  production version would need input sanitization and probably a
  second pass checking whether the model's stated reasoning actually
  matches the ticket content.
- **Optimizer overfitting**: the optimizer revises against the *same*
  dataset it's scored on — there's no held-out test set here. A prompt
  that improves on these 48 examples over 3 iterations could be
  overfitting to their specific phrasing rather than getting better at
  the task in general. At scale you'd want a train/validation split so
  the "keep if better" check isn't checking the same examples the
  revision was written to fix.
- **Judge spot-check sample size**: 10 manually-checked cases is a
  bare minimum, not a rigorous audit — it tells you if the judge is
  obviously broken, not that its agreement rate holds up over hundreds
  of cases.

## Configuration

| Env var | Purpose | Default |
|---|---|---|
| `ANTHROPIC_API_KEY` | your API key | (required unless `DRY_RUN=1`) |
| `MODEL_NAME` | model to call | `claude-haiku-4-5-20251001` |
| `DRY_RUN` | `1` = mock classifier, no API key needed | `0` |

Individual scripts can also be run on their own, e.g.:

```bash
python src/run_variant.py v5_rubric_based.txt      # score one prompt once
python src/variance.py --n-runs 3                  # variance report only
python src/optimizer.py v5_rubric_based.txt --iterations 3   # optimize from a given seed
```
