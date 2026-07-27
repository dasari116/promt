"""
llm_client.py

Thin wrapper around the Anthropic Messages API with:
  - retry/backoff on transient errors
  - a DRY_RUN mode (no API key needed) that returns a deterministic,
    keyword-based mock classification so the whole pipeline can be
    exercised end-to-end without spending real API calls.

Set DRY_RUN=1 to use the mock. Otherwise ANTHROPIC_API_KEY must be set
in the environment (or a .env file).
"""

import hashlib
import os
import random
import re
import time

DRY_RUN = os.environ.get("DRY_RUN", "0") == "1"
MODEL_NAME = os.environ.get("MODEL_NAME", "claude-haiku-4-5-20251001")

_client = None


def _get_client():
    global _client
    if _client is None:
        import anthropic
        _client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from env
    return _client


# --- Dry-run mock -----------------------------------------------------------
# A crude keyword heuristic that mimics an imperfect LLM: mostly right,
# sometimes wrong, with some noise so repeated calls occasionally differ
# (to make the variance-tracking step meaningful even offline).

_CRITICAL_KW = ["fire", "smoke", "safety", "security breach", "urgently", "hacked", "fraud"]
_HIGH_KW = ["deadline", "won't turn on", "not turning on", "won't charge", "multiple times",
            "failed", "crashed", "lost all", "recover"]
_MEDIUM_KW = ["intermittent", "sometimes", "workaround", "occasionally", "would like"]
_LOW_KW = ["curious", "just wondering", "not urgent", "cosmetic", "recommendation"]


def _mock_classify(prompt_text: str, temperature: float) -> str:
    t = prompt_text.lower()

    def score(keywords):
        return sum(1 for k in keywords if k in t)

    scores = {
        "critical": score(_CRITICAL_KW),
        "high": score(_HIGH_KW),
        "medium": score(_MEDIUM_KW),
        "low": score(_LOW_KW),
    }
    if all(v == 0 for v in scores.values()):
        # fall back to a hash-based pseudo-random but deterministic-per-text guess
        h = int(hashlib.sha256(prompt_text.encode()).hexdigest(), 16)
        label = ["low", "medium", "high", "critical"][h % 4]
    else:
        label = max(scores, key=scores.get)

    # inject noise proportional to temperature to simulate non-determinism
    rng = random.Random(hashlib.sha256(prompt_text.encode()).hexdigest() + str(time.time_ns() % 997))
    if rng.random() < (0.10 * temperature / 0.7):
        label = rng.choice(["low", "medium", "high", "critical"])

    return label


def _mock_revise_prompt(prompt_text: str) -> str:
    """Dry-run stand-in for 'propose an improved prompt'. Returns a plausible
    but clearly-marked revised prompt, preserving {text} and roughly the
    same output-format instructions as the current prompt embedded in the
    meta-prompt, so run_variant.format(text=...) still works downstream."""
    if '"priority"' in prompt_text:
        fmt = 'Output ONLY {{"priority": "<low|medium|high|critical>"}}, nothing else.'
    elif "ANSWER:" in prompt_text:
        fmt = "Briefly reason, then end with a final line: ANSWER: <low|medium|high|critical>"
    else:
        fmt = "Respond with exactly one word: low, medium, high, or critical."

    return (
        "You are a customer support triage assistant. Priorities: critical = "
        "safety/security/data-loss/total outage; high = major blocker or hard "
        "deadline, no workaround; medium = partial/intermittent issue, workaround "
        "exists; low = cosmetic issue or general question with no stated urgency. "
        "Judge only by what the customer's own words say, not by product type.\n\n"
        "Ticket: {text}\n\n" + fmt
    )


def call_llm(prompt: str, temperature: float = 0.0, max_tokens: int = 300,
             max_retries: int = 4) -> str:
    """Send `prompt` to the LLM and return the raw text response."""
    if DRY_RUN:
        if "Write an improved version of the prompt" in prompt:
            return _mock_revise_prompt(prompt)
        if "YES or NO" in prompt:
            return "YES"

        label = _mock_classify(prompt, temperature)
        # Roughly mimic the different output shapes of our prompt variants
        # so evaluator.py's parsing logic is genuinely exercised.
        if "JSON object" in prompt:
            return f'{{"priority": "{label}"}}'
        if "ANSWER:" in prompt:
            return f"This ticket shows signs consistent with {label} priority.\nANSWER: {label}"
        return label

    last_err = None
    for attempt in range(max_retries):
        try:
            client = _get_client()
            resp = client.messages.create(
                model=MODEL_NAME,
                max_tokens=max_tokens,
                temperature=temperature,
                messages=[{"role": "user", "content": prompt}],
            )
            return "".join(
                block.text for block in resp.content if getattr(block, "type", None) == "text"
            )
        except Exception as e:  # noqa: BLE001
            last_err = e
            wait = (2 ** attempt) + random.random()
            time.sleep(wait)
    raise RuntimeError(f"LLM call failed after {max_retries} retries: {last_err}")
