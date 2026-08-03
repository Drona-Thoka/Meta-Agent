import json
import os
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATASETS = ["MedQA", "NEJM_Ext"]
K_VALUES = [1, 3, 5, 7]
TOP_K = max(K_VALUES)


def log_path(dataset):
    # Matches the naming used by redundant.py's get_log_file()
    return os.path.join(SCRIPT_DIR, os.environ.get("LOG_SUBDIR", "logs"), f"{dataset}_redundant_log.json")


def new_metrics():
    metrics = {
        # winner (the voted final answer) interaction stats
        "patient_turns": [],
        "doctor_questions": [],
        "test_count": [],
        "info_density_score": [],
        "best_similarity": [],
        "embedding_similarity": [],
        "embedding_rank": [],
        "avg_doctor_considered": [],
        # winner accuracy
        "final_correct": 0,
        # redundancy / vote-quality
        "oracle_correct": 0,
        "vote_selected_correct": 0,
        "doctors_agree": 0,
        "decided_by_tiebreaker": 0,
        "tiebreaker_pivotal": 0,
        # per-doctor accuracy keyed by doctor index (1-based)
        "per_doctor_correct": {},
        "per_doctor_n": {},
        # how often each doctor index won the vote
        "wins_by_doctor": {},
    }
    for k in K_VALUES:
        metrics[f"top{k}_correct"] = 0
        metrics[f"top{k}_rank"] = []
    return metrics


def accumulate(metrics, case):
    # ---- winner-level (top-level keys mirror the other baselines) ----
    metrics["patient_turns"].append(case.get("patient_interaction_turns"))
    metrics["doctor_questions"].append(case.get("doctor_questions"))
    metrics["test_count"].append(case.get("tests_requested_count"))
    metrics["info_density_score"].append(case.get("info_density_score"))
    metrics["best_similarity"].append(case.get("best_embedding_similarity"))
    metrics["embedding_rank"].append(case.get("best_embedding_similarity_rank"))
    metrics["embedding_similarity"].append(case.get("embedding_similarity"))

    if case.get("Top_1 is_correct"):
        metrics["final_correct"] += 1

    consult = case.get("consultation_analysis") or {}
    if "diagnoses_considered" in consult:
        metrics["avg_doctor_considered"].append(len(consult["diagnoses_considered"]))
    else:
        metrics["avg_doctor_considered"].append(0)

    for k in K_VALUES:
        if case.get(f"Top_{k} is_correct"):
            metrics[f"top{k}_correct"] += 1
            rank_key = f"Top_{k} correct rank"
            if rank_key in case:
                metrics[f"top{k}_rank"].append(case[rank_key])

    # ---- redundancy / vote-quality ----
    if case.get("oracle_is_correct"):
        metrics["oracle_correct"] += 1
    if case.get("vote_selected_correct"):
        metrics["vote_selected_correct"] += 1
    if case.get("doctors_agree"):
        metrics["doctors_agree"] += 1
    votes = case.get("votes") or {}
    if votes.get("decided_by_tiebreaker"):
        metrics["decided_by_tiebreaker"] += 1
    if votes.get("tiebreaker_pivotal"):
        metrics["tiebreaker_pivotal"] += 1

    win_idx = case.get("winning_doctor_index")
    if win_idx is not None:
        metrics["wins_by_doctor"][win_idx] = metrics["wins_by_doctor"].get(win_idx, 0) + 1

    # ---- per-doctor accuracy (so we can see the conservative vs hot doctor) ----
    for doc in case.get("doctors", []):
        idx = doc.get("doctor_index")
        if idx is None:
            continue
        metrics["per_doctor_n"][idx] = metrics["per_doctor_n"].get(idx, 0) + 1
        if doc.get("is_correct"):
            metrics["per_doctor_correct"][idx] = metrics["per_doctor_correct"].get(idx, 0) + 1


def avg(arr):
    vals = [x for x in arr if x is not None]
    return round(np.mean(vals), 3) if vals else float("nan")


def print_stats(label, metrics, N):
    def acc(n):
        return round(n / N * 100, 2) if N else float("nan")

    print(f"\n{'=' * 60}")
    print(f"=== Stats for {label} ===")
    print(f"{'=' * 60}")
    print(f"Total Cases: {N}\n")

    print("=== Interaction Stats (winning doctor) ===")
    print(f"Avg. Patient Turns: {avg(metrics['patient_turns'])}")
    print(f"Avg. Doctor Questions: {avg(metrics['doctor_questions'])}")
    print(f"Avg. Tests Requested: {avg(metrics['test_count'])}")
    print(f"Avg. Info Density Score: {avg(metrics['info_density_score'])}")
    print(f"Avg. Best Embedding Similarity: {avg(metrics['best_similarity'])}")
    print(f"Avg. Embedding Similarity Rank: {avg(metrics['embedding_rank'])}")
    all_sims = [
        s
        for case_sims in metrics["embedding_similarity"]
        if case_sims is not None
        for s in case_sims
    ]
    print(f"Avg. Embedding Similarity: {avg(all_sims) if all_sims else float('nan')}")
    print(f"Avg. Diagnoses considered Count: {avg(metrics['avg_doctor_considered'])}")

    print("\n=== Accuracy (voted final answer) ===")
    print(f"Final Diagnosis Accuracy: {acc(metrics['final_correct'])}%")
    for k in K_VALUES:
        print(f"Top-{k} Accuracy: {acc(metrics[f'top{k}_correct'])}%")

    print("\n=== Average Ranks (Correct Only) ===")
    for k in K_VALUES:
        print(f"Top-{k} Correct Avg. Rank: {avg(metrics[f'top{k}_rank'])}")

    print("\n=== Redundancy / Voting ===")
    print(f"Oracle Accuracy (any doctor correct @Top-{TOP_K}): {acc(metrics['oracle_correct'])}%")
    print(f"Vote Selected a Correct List: {acc(metrics['vote_selected_correct'])}%")
    print(f"Doctors Agreed (identical lists): {acc(metrics['doctors_agree'])}%")
    print(f"Tiebreaker Pivotal (doctors didn't pick winner alone): {acc(metrics['tiebreaker_pivotal'])}%")
    print(f"Decided by Tiebreaker (parse-tie fallback): {acc(metrics['decided_by_tiebreaker'])}%")

    print(f"\n=== Per-Doctor (@Top-{TOP_K}) ===")
    for idx in sorted(metrics["per_doctor_n"]):
        n = metrics["per_doctor_n"][idx]
        c = metrics["per_doctor_correct"].get(idx, 0)
        wins = metrics["wins_by_doctor"].get(idx, 0)
        doc_acc = round(c / n * 100, 2) if n else float("nan")
        win_rate = round(wins / N * 100, 2) if N else float("nan")
        print(f"Doctor {idx}: Accuracy {doc_acc}% ({c}/{n}) | Won vote {win_rate}% ({wins}/{N})")


def main():
    total_metrics = new_metrics()
    total_N = 0
    datasets_found = 0

    for dataset in DATASETS:
        path = log_path(dataset)
        if not os.path.exists(path):
            print(f"[SKIP] No log file found for {dataset} at {path}")
            continue

        with open(path, "r") as f:
            data = json.load(f)

        if not isinstance(data, list) or not data:
            print(f"[SKIP] Log file for {dataset} is empty or malformed: {path}")
            continue

        metrics = new_metrics()
        for case in data:
            accumulate(metrics, case)
            accumulate(total_metrics, case)

        print_stats(dataset, metrics, len(data))
        total_N += len(data)
        datasets_found += 1

    if datasets_found > 1:
        print_stats("TOTAL (all datasets)", total_metrics, total_N)
    elif datasets_found == 0:
        print("\nNo log files found. Nothing to analyze.")


if __name__ == "__main__":
    main()
