"""Recompute the three selection arms' outcomes from the baseline grid, without model calls.

The routers (grid, oracle, random) record only which architecture they picked; every metric
for that case then comes from the chosen architecture's own baseline log. So when a baseline
arm is re-run, the routers' *decisions* remain valid but their recorded outcomes go stale.

None of the three routers' choices depend on a baseline's outcome -- the blind controller
never sees the grid, the oracle sees the ground-truth diagnosis rather than which arms won,
and random is a seeded draw -- so re-running them would only resample nondeterministic
controller calls and blur the comparison. This rewrites the outcome fields in place instead,
holding every routing decision fixed, and rebuilds each summary with that arm's own
_summarize so the metric definitions stay in one place.

    python resummarize_selection.py            # LOG_SUBDIR selects the model tree
    python resummarize_selection.py --check    # report drift, write nothing

--check on an untouched tree should report zero changes; that is the regression test for
this script.
"""

import argparse
import json
import os
import sys
from datetime import datetime

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REPO_ROOT)

from orchestration import dynamic_selection, oracle_selection, random_selection

DATASETS = ["MedQA", "NEJM_Ext"]

# arm -> (module, log-file getter, summary filename, per-combination key suffix)
ARMS = {
    "grid": (dynamic_selection, "get_dynamic_log_file",
             "grid_selection_testing_summary.json", "grid_selection"),
    "oracle": (oracle_selection, "get_oracle_log_file",
               "oracle_selection_testing_summary.json", "oracle_selection"),
    "random": (random_selection, "get_random_log_file",
               "random_selection_testing_summary.json", "random_selection"),
}


def _log_path(mod, getter, dataset):
    """Resolve a dataset's selection log, tolerating a differently named getter."""
    fn = getattr(mod, getter, None)
    if fn is not None:
        return fn(dataset)
    return os.path.join(mod.BASE_LOG_DIR, f"{dataset}_{getter}_log.json")


def repair(arm, check_only):
    mod, getter, summary_name, key_suffix = ARMS[arm]
    changed_total = 0
    summary = {
        "start_time": datetime.now().isoformat(),
        "completed_combinations": 0,
        "total_combinations": len(DATASETS),
        "results_by_combination": {},
    }
    if arm == "random":
        summary["seed"] = random_selection.DEFAULT_SEED

    for dataset in DATASETS:
        path = _log_path(mod, getter, dataset)
        if not os.path.exists(path):
            print(f"  {arm:6s} {dataset:9s} no log, skipped")
            continue

        with open(path, encoding="utf-8") as f:
            results = json.load(f)
        grid, _common_ids = mod.load_grid(dataset)

        changed = 0
        for entry in results:
            arch = entry.get("selected_architecture")
            sid = entry.get("scenario_id")
            src = grid.get(arch, {}).get(sid)
            if src is None:
                continue  # keep the recorded value rather than inventing one

            new_correct = mod._is_correct(src)
            if bool(entry.get("is_correct")) != new_correct:
                entry["is_correct"] = new_correct
                changed += 1

            # oracle and random both carry the winnable set, which the re-run also moves.
            if "correct_architectures" in entry:
                new_winnable = [
                    a for a in mod.ARCH_ORDER
                    if sid in grid.get(a, {}) and mod._is_correct(grid[a][sid])
                ]
                if entry["correct_architectures"] != new_winnable:
                    entry["correct_architectures"] = new_winnable
                    changed += 1

        changed_total += changed
        if not check_only and changed:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=2, default=str)

        combo = {"completed": True}
        combo.update(mod._summarize(results))
        summary["results_by_combination"][f"{dataset}_{key_suffix}"] = combo
        summary["completed_combinations"] += 1

        acc_key = next((k for k in combo if k.endswith("accuracy")), None)
        print(f"  {arm:6s} {dataset:9s} n={combo.get('scenarios_run', 0):4d}  "
              f"{acc_key}={combo.get(acc_key, 0):.2f}  fields changed: {changed}")

    summary["end_time"] = datetime.now().isoformat()
    summary["total_duration_seconds"] = 0.0
    if not check_only:
        with open(os.path.join(mod.BASE_LOG_DIR, summary_name), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
    return changed_total


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--check", action="store_true",
                        help="report what would change; write nothing")
    args = parser.parse_args()

    print(f"LOG_SUBDIR = {os.environ.get('LOG_SUBDIR', 'logs')}")
    total = sum(repair(arm, args.check) for arm in ARMS)
    verb = "would change" if args.check else "changed"
    print(f"\n{total} outcome field(s) {verb}.")


if __name__ == "__main__":
    main()
