"""Runtime calibration: measures real per-scenario wall-clock for each baseline arm
at PRODUCTION loop settings, then extrapolates to the full 648-scenario grid.

It monkeypatches each module's `query_model` to count calls and sum latency, runs
CAL_SCENARIOS real scenarios per arm (default 1), and prints a measured
hours-to-completion table -- replacing guesswork with numbers.

Run it exactly like a real run (same env), from the repo root:

    $env:MODEL_NAME="o4-mini"; $env:OPENAI_SERVICE_TIER="flex"
    $env:REASONING_EFFORT="low"; $env:HF_HUB_OFFLINE="1"
    python calibrate_runtime.py

Optional knobs:
    $env:CAL_SCENARIOS="2"     # scenarios per arm (more = better average, slower)
    $env:CAL_DATASET="MedQA"   # or NEJM
Arms run cheapest-first; partial results are flushed to calibration_results.txt
after every scenario, so a Ctrl-C / kill still leaves what completed.
"""
import os, sys, time, traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

CAL_SCENARIOS = int(os.environ.get("CAL_SCENARIOS", "1"))
DATASET       = os.environ.get("CAL_DATASET", "MedQA")
SCENARIO_IDS  = list(range(1, 1 + CAL_SCENARIOS))
TARGET_PER_ARM = None   # measured from the real datasets at startup (see below)

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "calibration_results.txt")
_f = open(OUT, "w", buffering=1, encoding="utf-8")
def out(m=""):
    print(m)
    _f.write(m + "\n"); _f.flush()
    try: os.fsync(_f.fileno())
    except OSError: pass


def instrument(mod):
    """Wrap mod.query_model to count calls and accumulate latency."""
    orig = mod.query_model
    stats = {"calls": 0, "time": 0.0}
    def wrapped(*a, **k):
        t = time.time()
        try:
            return orig(*a, **k)
        finally:
            stats["time"] += time.time() - t
            stats["calls"] += 1
    mod.query_model = wrapped
    return stats


# (label, module path, runner(mod, scenario, idx) -> ...) cheapest-first
def _solo(mod, sc, idx):
    return mod.run_single_scenario(sc, DATASET, mod.TOTAL_INFERENCES, idx,
                                   {"name": "Minimalist", "prompt_type": "MINIMALIST_PROMPT"})
def _adv(mod, sc, idx):
    return mod.run_adversarial_scenario(sc, DATASET, mod.TOTAL_INFERENCES, mod.CONSULTATION_TURNS, idx)
def _red(mod, sc, idx):
    return mod.run_redundant_scenario(sc, DATASET, mod.TOTAL_INFERENCES, mod.CONSULTATION_TURNS, idx)
def _hier(mod, sc, idx):
    return mod.run_hierarchical_scenario(sc, DATASET, mod.TOTAL_INFERENCES, mod.CONSULTATION_TURNS, idx)
def _handoff(mod, sc, idx):
    return mod.run_dynamic_scenario(sc, DATASET, mod.TOTAL_INFERENCES, mod.CONSULTATION_TURNS, idx)

ARMS = [
    ("solo",         "baselines.solo",         _solo),
    ("adversarial",  "baselines.adversarial",  _adv),
    ("redundant",    "baselines.redundant",    _red),
    ("hierarchical", "baselines.hierarchical", _hier),
    ("handoff",      "baselines.handoff",      _handoff),
]

import importlib

out(f"=== Runtime calibration | model={os.environ.get('MODEL_NAME','?')} "
    f"tier={os.environ.get('OPENAI_SERVICE_TIER','default')} "
    f"effort={os.environ.get('REASONING_EFFORT','low')} | dataset={DATASET} "
    f"| {CAL_SCENARIOS} scenario(s)/arm ===\n")

# Real grid size = sum of actual dataset sizes, capped by NUM_SCENARIOS.
import baselines.solo as _probe
TARGET_PER_ARM = 0
for _ds in ("MedQA", "NEJM"):
    try:
        _n = min(_probe.ScenarioLoader(_ds).num_scenarios, _probe.NUM_SCENARIOS)
        out(f"dataset {_ds}: {_n} scenarios")
        TARGET_PER_ARM += _n
    except Exception as e:
        out(f"dataset {_ds}: size probe failed ({e})")
out(f"-> real grid = {TARGET_PER_ARM} scenarios per architecture\n")

results = {}   # label -> (avg_calls, avg_s_per_call, avg_s_per_scen)

def summarize():
    """Print the projection table from whatever completed (also runs on Ctrl-C)."""
    if not results:
        out("\nNo arms completed -- nothing to project. "
            "Solo's first scenario needs ~3 min; let it finish before stopping.")
        return
    out("\n================ PROJECTED WALL-CLOCK "
        f"({TARGET_PER_ARM}-scenario grid) ================")
    out(f"{'arm':<14}{'calls/scen':>11}{'s/call':>9}{'s/scen':>9}{'hours(serial)':>15}")
    serial_total = 0.0
    per_arm_hours = {}
    for label, _, _ in ARMS:
        if label not in results: continue
        c, spc, sps = results[label]
        h = sps * TARGET_PER_ARM / 3600
        per_arm_hours[label] = h
        serial_total += h
        out(f"{label:<14}{c:>11.0f}{spc:>9.2f}{sps:>9.1f}{h:>15.1f}")

    out("-" * 58)
    measured = [l for l, _, _ in ARMS if l in results]
    out(f"measured arms: {', '.join(measured)}")
    out(f"{'these arms, one terminal, serial':<44}{serial_total:>8.1f} hrs")
    if per_arm_hours:
        slowest = max(per_arm_hours, key=per_arm_hours.get)
        out(f"{'these arms, parallel terminals ~= slowest':<44}"
            f"{per_arm_hours[slowest]:>8.1f} hrs  [{slowest}]")
    missing = [l for l, _, _ in ARMS if l not in results]
    if missing:
        out(f"\nNOT measured: {', '.join(missing)} -- the projection above covers only")
        out("the arms that finished. hierarchical/handoff are the slow ones; extrapolate")
        out("from calls/scen (they make ~2-4x solo's calls at the same s/call).")
    out("\nNote: dynamics (adjust, generator) run like a mid-weight baseline each;")
    out("selection family (grid/oracle/random) is ~1 or 0 calls/scenario -> negligible.")
    out("Latency scales with history length, so the slow arms' s/call runs higher")
    out("than solo's -- expected, and already inside these numbers.")
    out(f"\nResults saved to {OUT}")


try:
    for label, modpath, runner in ARMS:
        try:
            mod = importlib.import_module(modpath)
            loader = mod.ScenarioLoader(DATASET)
        except Exception as e:
            out(f"[{label}] setup failed: {e}")
            traceback.print_exc()
            continue

        scen_calls, scen_times = [], []
        for idx in SCENARIO_IDS:
            stats = instrument(mod)
            t0 = time.time()
            try:
                sc = loader.get_scenario(id=idx)
                runner(mod, sc, idx)
            except Exception as e:
                out(f"[{label}] scenario {idx} error: {e}")
                traceback.print_exc()
                continue
            finally:
                wall = time.time() - t0
            scen_calls.append(stats["calls"]); scen_times.append(wall)
            out(f"[{label}] scenario {idx}: {stats['calls']} calls, {wall:.1f}s wall "
                f"({(stats['time']/max(1,stats['calls'])):.2f}s/call avg)")

        if not scen_times:
            out(f"[{label}] no successful scenarios; skipping\n"); continue
        avg_calls = sum(scen_calls) / len(scen_calls)
        avg_scen  = sum(scen_times) / len(scen_times)
        avg_call  = avg_scen / max(1, avg_calls)
        results[label] = (avg_calls, avg_call, avg_scen)
        hrs = avg_scen * TARGET_PER_ARM / 3600
        out(f"[{label}] AVG {avg_calls:.0f} calls/scen, {avg_call:.2f}s/call, "
            f"{avg_scen:.1f}s/scen  ->  {hrs:.1f} hrs for {TARGET_PER_ARM} scenarios\n")
except KeyboardInterrupt:
    # Ctrl-C is a BaseException, not Exception -- without this the partial
    # results were lost and the file kept only its header.
    out("\n[interrupted by Ctrl-C -- summarizing what completed]")
finally:
    summarize()
    _f.close()
