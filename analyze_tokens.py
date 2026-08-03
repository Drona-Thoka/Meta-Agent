"""Measured token / cost report for a run.

Reads every `*/logs/token_usage.jsonl` (written per LLM call by each query_model's
_log_token_usage) and reports total prompt/completion tokens and dollar cost. Defaults to
gemini-3.1-flash-lite list pricing ($0.25 / $1.50 per M in/out); override for another model:

    $env:PRICE_IN_PER_M = "0.55"; $env:PRICE_OUT_PER_M = "2.20"   # e.g. o4-mini flex
    python analyze_tokens.py
"""
import glob
import json
import os

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
PRICE_IN_PER_M = float(os.environ.get("PRICE_IN_PER_M", "0.25"))
PRICE_OUT_PER_M = float(os.environ.get("PRICE_OUT_PER_M", "1.50"))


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


def _cost(pin, pout):
    return pin / 1_000_000 * PRICE_IN_PER_M + pout / 1_000_000 * PRICE_OUT_PER_M


def main():
    by_file = {}    # rel path -> [calls, prompt, completion]
    by_model = {}   # model    -> [calls, prompt, completion]
    total = [0, 0, 0]

    for rel, rec in _iter_records():
        pin = rec.get("prompt_tokens") or 0
        ptot = rec.get("total_tokens") or 0
        # Gemini bills "thinking" tokens at the output rate but reports them in
        # total_tokens, NOT completion_tokens. Bill everything above prompt as output
        # so hidden thinking tokens are counted; fall back to completion if total is absent.
        pout = max(rec.get("completion_tokens") or 0, ptot - pin)
        for bucket in (by_file.setdefault(rel, [0, 0, 0]),
                       by_model.setdefault(rec.get("model", "?"), [0, 0, 0]),
                       total):
            bucket[0] += 1
            bucket[1] += pin
            bucket[2] += pout

    if total[0] == 0:
        print("No token_usage.jsonl records found. Has a run been executed yet?")
        return

    def line(label, b):
        print(f"  {label:<34} calls={b[0]:>7}  in={b[1]:>12,}  out={b[2]:>12,}  "
              f"${_cost(b[1], b[2]):>10,.2f}")

    print(f"Pricing: ${PRICE_IN_PER_M}/M in, ${PRICE_OUT_PER_M}/M out\n")
    print("By log file:")
    for rel in sorted(by_file):
        line(rel, by_file[rel])
    print("\nBy model:")
    for model in sorted(by_model):
        line(model, by_model[model])
    print("\nTOTAL:")
    line("all", total)


if __name__ == "__main__":
    main()
