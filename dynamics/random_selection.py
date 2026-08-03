"""Random controller selection (self-contained).

Floor ablation of the selection family: where grid_selection.py routes each case with a
blind LLM controller and oracle_selection.py routes with a controller that sees the answer,
this module picks one of the five baseline architectures UNIFORMLY AT RANDOM and looks the
outcome up in the same precomputed grid of baseline results. Any selector worth running
must beat this floor; its expected accuracy is the mean of the five architectures'
accuracies (reported as mean_architecture_accuracy for a sanity check).

Picks are seeded PER SCENARIO -- random.Random(seed + scenario_id) -- so a run is fully
reproducible and resume-safe: rerunning or resuming yields the identical pick for each case.

Dependency: the per-architecture baseline experiments must already have been run, because
this module reads their logs (baselines/logs/{dataset}_{arch}_log.json). It makes NO LLM
calls and needs no scenario content at all -- only the grid's scenario ids.
"""

import random
import json
import os
from datetime import datetime
import argparse

# --- Constants ---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
BASE_LOG_DIR = os.path.join(SCRIPT_DIR, os.environ.get("LOG_SUBDIR", "logs"))
# The baselines write their per-scenario logs next to themselves, not in dynamics/logs.
BASELINE_LOG_DIR = os.path.join(REPO_ROOT, "baselines", os.environ.get("LOG_SUBDIR", "logs"))

NUM_SCENARIOS = 324   # Minimum 50 scenarios per dataset combo
DEFAULT_SEED = 0

# Architecture name -> its baseline log filename template. Names match the selection
# family's architecture keys; solo's baseline runs under the "Minimalist" config.
ARCH_LOG_NAMES = {
    "solo": "{dataset}_Minimalist_log.json",
    "handoff": "{dataset}_handoff_log.json",
    "redundant": "{dataset}_redundant_log.json",
    "hierarchical": "{dataset}_hierarchical_log.json",
    "adversarial": "{dataset}_adversarial_log.json",
}
ARCH_ORDER = ["solo", "handoff", "redundant", "hierarchical", "adversarial"]


# --- Utility Functions ---
def log_scenario_data(data, log_file):
    """Log data to a specific log file (retries on transient file locks; atomic write)."""
    import time as _time
    if isinstance(data.get("timestamp"), datetime):
        data["timestamp"] = data["timestamp"].isoformat()

    last_err = None
    for _attempt in range(12):
        try:
            existing_data = []
            if os.path.exists(log_file) and os.path.getsize(log_file) > 0:
                with open(log_file, 'r') as f:
                    existing_data = json.load(f)
                if not isinstance(existing_data, list):
                    existing_data = []
            existing_data.append(data)
            tmp = log_file + ".tmp"
            with open(tmp, 'w') as f:
                json.dump(existing_data, f, indent=2)
            os.replace(tmp, log_file)
            return
        except PermissionError as e:
            last_err = e
            _time.sleep(1.0 + _attempt)
    raise last_err


def get_completed_scenarios(log_file):
    """Get list of scenario IDs that have already been completed"""
    if not os.path.exists(log_file) or os.path.getsize(log_file) == 0:
        return []

    with open(log_file, 'r') as f:
        try:
            data = json.load(f)
            return [entry.get("scenario_id") for entry in data if entry.get("scenario_id") is not None]
        except json.JSONDecodeError:
            return []


# --- Grid loading ---
def get_random_log_file(dataset):
    """Per-dataset output log for the random-selection run (in dynamics/logs)."""
    os.makedirs(BASE_LOG_DIR, exist_ok=True)
    return os.path.join(BASE_LOG_DIR, f"{dataset}_random_selection_log.json")


def load_grid(dataset):
    """Load every architecture's baseline log into grid[arch][scenario_id] = entry.

    Returns (grid, common_ids):
      grid       -- {arch: {scenario_id: log_entry}}
      common_ids -- sorted scenario_ids present for ALL architectures, so whichever
                    architecture is drawn has a cached result to look up.

    Raises ValueError naming the missing baselines if any architecture log is absent --
    the grid can only be built once every baseline experiment has been run."""
    grid = {}
    missing = []
    for arch in ARCH_ORDER:
        path = os.path.join(BASELINE_LOG_DIR, ARCH_LOG_NAMES[arch].format(dataset=dataset))
        if not os.path.exists(path) or os.path.getsize(path) == 0:
            missing.append(arch)
            grid[arch] = {}
            continue
        with open(path, "r") as f:
            try:
                entries = json.load(f)
            except json.JSONDecodeError:
                missing.append(arch)
                grid[arch] = {}
                continue
        grid[arch] = {
            e["scenario_id"]: e
            for e in entries
            if e.get("scenario_id") is not None
        }

    if missing:
        raise ValueError(
            f"Cannot build grid for '{dataset}': missing/empty baseline logs for "
            f"{missing}. Run those baseline experiments first so their logs exist in "
            f"{BASELINE_LOG_DIR}."
        )

    id_sets = [set(grid[arch].keys()) for arch in ARCH_ORDER]
    common_ids = sorted(set.intersection(*id_sets)) if id_sets else []
    return grid, common_ids


def _is_correct(entry):
    """Coerce a baseline log entry's is_correct to a clean bool."""
    return bool(entry.get("is_correct"))


# --- Single case: uniform random pick, grid supplies the outcome ---
def pick_architecture(scenario_idx, seed=DEFAULT_SEED):
    """Deterministic per-scenario uniform pick: same (seed, scenario_id) -> same choice."""
    return random.Random(seed + scenario_idx).choice(ARCH_ORDER)


def run_random_selection_scenario(scenario_idx, grid, seed=DEFAULT_SEED):
    """Pick an architecture at random for ONE case, then read the outcome from the grid.

    Returns (run_log, is_correct). No scenario content is needed -- the pick ignores the
    case entirely. correct_architectures records which picks WOULD have been right, so the
    floor's luck is analyzable per case just like the oracle's regret."""
    choice = pick_architecture(scenario_idx, seed)

    is_correct = _is_correct(grid[choice][scenario_idx])
    correct_architectures = [
        arch for arch in ARCH_ORDER if _is_correct(grid[arch][scenario_idx])
    ]

    run_log = {
        "scenario_id": scenario_idx,
        "timestamp": datetime.now().isoformat(),
        "selected_architecture": choice,
        "seed": seed,
        "correct_architectures": correct_architectures,
        "is_correct": is_correct,
    }
    return run_log, is_correct


# --- Experiment driver ---
def run_random_selection_experiment(dataset, max_scenarios=NUM_SCENARIOS, seed=DEFAULT_SEED):
    """Resumable loop: for each complete-grid case, draw a random architecture and look up.

    Logs one entry per case to dynamics/logs/{dataset}_random_selection_log.json. Returns
    True if at least one case for this dataset has been completed (across sessions)."""
    grid, common_ids = load_grid(dataset)

    log_file = get_random_log_file(dataset)
    completed_scenario_ids = get_completed_scenarios(log_file)

    # Refuse to resume under a different seed: completed-scenario skipping is keyed only on
    # scenario_id, so continuing with a new seed would mix picks from multiple seeds in one
    # log and make the reported accuracy irreproducible.
    if os.path.exists(log_file) and os.path.getsize(log_file) > 0:
        with open(log_file, 'r') as f:
            try:
                prior_entries = json.load(f)
            except json.JSONDecodeError:
                prior_entries = []
        prior_seeds = {e.get("seed") for e in prior_entries if isinstance(e, dict) and e.get("seed") is not None}
        if prior_seeds and prior_seeds != {seed}:
            raise ValueError(
                f"{log_file} already contains entries for seed(s) {sorted(prior_seeds)}; resuming "
                f"with seed {seed} would mix seeds in one log. Rerun with the original seed, or "
                f"move/delete the log to start fresh."
            )

    total_simulated_current_session = 0
    eligible_ids = [sid for sid in common_ids if sid < max_scenarios]

    for scenario_idx in eligible_ids:
        if scenario_idx in completed_scenario_ids:
            continue

        run_log, _ = run_random_selection_scenario(scenario_idx, grid, seed)
        log_scenario_data(run_log, log_file)
        total_simulated_current_session += 1

    final_completed_count = len(completed_scenario_ids) + total_simulated_current_session
    return final_completed_count > 0


def _summarize(results):
    """Compute random-selection metrics from a dataset's logged entries."""
    total = len(results)
    if total == 0:
        return {"scenarios_run": 0}

    random_correct = sum(1 for e in results if e.get("is_correct"))
    # Same winnable metric as oracle_selection, for cross-file comparability.
    winnable = sum(1 for e in results if e.get("correct_architectures"))

    # Distribution of what the random draw actually picked.
    choice_dist = {arch: 0 for arch in ARCH_ORDER}
    for e in results:
        c = e.get("selected_architecture")
        if c in choice_dist:
            choice_dist[c] += 1

    # Analytic expectation of a uniform pick over these cases: the mean of the five
    # architectures' per-case accuracy, derived from correct_architectures. random_accuracy
    # should converge to this as scenarios accumulate -- a cheap sanity check.
    mean_arch_acc = (
        sum(len(e.get("correct_architectures") or []) for e in results)
        / (total * len(ARCH_ORDER))
    ) * 100

    return {
        "scenarios_run": total,
        "random_accuracy": (random_correct / total) * 100,
        "mean_architecture_accuracy": mean_arch_acc,
        "oracle_ceiling_accuracy": (winnable / total) * 100,
        "random_choice_distribution": choice_dist,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Random baseline selection (uniform pick; reads baseline logs, no LLM calls)"
    )
    parser.add_argument('--dataset', choices=['MedQA', 'NEJM', 'NEJM_Ext', 'all'], default='all',
                        help='Which dataset to use (default: all)')
    parser.add_argument('--scenarios', type=int, default=NUM_SCENARIOS,
                        help=f'Max scenario id to consider (default: {NUM_SCENARIOS})')
    parser.add_argument('--seed', type=int, default=DEFAULT_SEED,
                        help=f'Per-scenario pick seed (default: {DEFAULT_SEED})')
    args = parser.parse_args()

    datasets_to_test = ['MedQA', 'NEJM_Ext'] if args.dataset == 'all' else [args.dataset]

    summary = {
        "start_time": datetime.now().isoformat(),
        "completed_combinations": 0,
        "total_combinations": len(datasets_to_test),
        "seed": args.seed,
        "results_by_combination": {},
    }

    for dataset in datasets_to_test:
        completed = False
        try:
            completed = run_random_selection_experiment(dataset, args.scenarios, args.seed)
        except Exception:
            import traceback
            traceback.print_exc()
            # Continue with the next dataset even if this one fails (e.g. missing logs).

        combination_key = f"{dataset}_random_selection"
        log_file = get_random_log_file(dataset)

        if os.path.exists(log_file):
            with open(log_file, 'r') as f:
                results = json.load(f)
            combo = {"completed": completed}
            combo.update(_summarize(results))
            summary["results_by_combination"][combination_key] = combo

            if completed:
                summary["completed_combinations"] += 1

    summary["end_time"] = datetime.now().isoformat()
    summary["total_duration_seconds"] = (
        datetime.fromisoformat(summary["end_time"])
        - datetime.fromisoformat(summary["start_time"])
    ).total_seconds()

    with open(os.path.join(BASE_LOG_DIR, "random_selection_testing_summary.json"), 'w') as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
