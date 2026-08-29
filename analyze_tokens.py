"""Measured token / cost report for a run.

Reads every `*/logs/token_usage.jsonl` (written per LLM call by each query_model's
_log_token_usage) and reports prompt/cached/completion tokens and dollar cost. Defaults to
gemini-3.1-flash-lite list pricing ($0.25 / $1.50 per M in/out); override for another model:

    $env:PRICE_IN_PER_M = "0.55"; $env:PRICE_OUT_PER_M = "2.20"   # e.g. o4-mini flex
    python analyze_tokens.py

Cached prompt tokens bill at a discount, so they are priced separately. The default cached
rate is a quarter of the input rate, which matches Gemini implicit caching and OpenAI prompt
caching. DeepSeek discounts far harder (a cache hit is a tenth of a miss), so set it directly:

    $env:PRICE_IN_PER_M = "0.28"; $env:PRICE_CACHED_IN_PER_M = "0.028"
"""
import glob
import json
import os

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
PRICE_IN_PER_M = float(os.environ.get("PRICE_IN_PER_M", "0.25"))
PRICE_OUT_PER_M = float(os.environ.get("PRICE_OUT_PER_M", "1.50"))
PRICE_CACHED_IN_PER_M = float(os.environ.get("PRICE_CACHED_IN_PER_M", PRICE_IN_PER_M / 4))


def _iter_records():
    for path in sorted(glob.glob(os.path.join(REPO_ROOT, "*", os.environ.get("LOG_SUBDIR", "logs"), "token_usage.jsonl"))):
        rel = os.path.relpath(path, REPO_ROOT)
        with open(path, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue  # tolerate a torn final line
                yield rel, rec


def _cost(pin, pout, cached):
    # cached is a subset of pin on every provider that reports it, so only the remainder
    # bills at the full input rate.
    return ((pin - cached) / 1_000_000 * PRICE_IN_PER_M
            + cached / 1_000_000 * PRICE_CACHED_IN_PER_M
            + pout / 1_000_000 * PRICE_OUT_PER_M)


def main():
    by_file = {}    # rel path -> [calls, prompt, completion, cached]
    by_model = {}   # model    -> [calls, prompt, completion, cached]
    total = [0, 0, 0, 0]

    for rel, rec in _iter_records():
        pin = rec.get("prompt_tokens") or 0
        ptot = rec.get("total_tokens") or 0
        # Gemini bills "thinking" tokens at the output rate but reports them in
        # total_tokens, NOT completion_tokens. Bill everything above prompt as output
        # so hidden thinking tokens are counted; fall back to completion if total is absent.
        pout = max(rec.get("completion_tokens") or 0, ptot - pin)
        # Absent on providers that do not report caching; clamp because a malformed record
        # must never make the uncached remainder negative.
        cached = min(rec.get("cached_tokens") or 0, pin)
        for bucket in (by_file.setdefault(rel, [0, 0, 0, 0]),
                       by_model.setdefault(rec.get("model", "?"), [0, 0, 0, 0]),
                       total):
            bucket[0] += 1
            bucket[1] += pin
            bucket[2] += pout
            bucket[3] += cached

    if total[0] == 0:
        print("No token_usage.jsonl records found. Has a run been executed yet?")
        return

    def line(label, b):
        hit = f"{b[3] / b[1] * 100:>5.1f}%" if b[1] else "    -"
        print(f"  {label:<34} calls={b[0]:>7}  in={b[1]:>14,}  cached={b[3]:>14,} ({hit})  "
              f"out={b[2]:>12,}  ${_cost(b[1], b[2], b[3]):>10,.2f}")

    print(f"Pricing: ${PRICE_IN_PER_M}/M in, ${PRICE_CACHED_IN_PER_M}/M cached in, "
          f"${PRICE_OUT_PER_M}/M out\n")
    print("By log file:")
    for rel in sorted(by_file):
        line(rel, by_file[rel])
    print("\nBy model:")
    for model in sorted(by_model):
        line(model, by_model[model])
    print("\nTOTAL:")
    line("all", total)

    if total[3]:
        full = (total[1] / 1_000_000 * PRICE_IN_PER_M
                + total[2] / 1_000_000 * PRICE_OUT_PER_M)
        print(f"\n  Prompt caching saved ${full - _cost(total[1], total[2], total[3]):,.2f} "
              f"against the same tokens at the full input rate.")


if __name__ == "__main__":
    main()
