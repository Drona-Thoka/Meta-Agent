import json
import os
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATASETS = ["MedQA", "NEJM_Ext"]
K_VALUES = [1, 3, 5, 7]


def log_path(dataset):
    # Matches the naming used by adversarial.py's get_log_file()
    return os.path.join(SCRIPT_DIR, os.environ.get("LOG_SUBDIR", "logs"), f"{dataset}_adversarial_log.json")


def new_metrics():
    metrics = {
        "patient_turns": [],
        "doctor_questions": [],
        "test_count": [],
        "info_density_score": [],
        "best_similarity": [],
        "embedding_similarity": [],
        "embedding_rank": [],
        "critic_rounds": [],
        # adversarial peer-review outcome (tri-state per case: revised / retained / no parseable initial dx)
        "diagnosis_revised": 0,
        "diagnosis_revised_n": 0,
        "final_correct": 0,
        "avg_doctor_considered": []
    }
    for k in K_VALUES:
        metrics[f"top{k}_correct"] = 0
        metrics[f"top{k}_rank"] = []
    return metrics


def accumulate(metrics, case):
    metrics["patient_turns"].append(case.get("patient_interaction_turns"))
    metrics["doctor_questions"].append(case.get("doctor_questions"))
    metrics["test_count"].append(case.get("tests_requested_count"))
    metrics["info_density_score"].append(case.get("info_density_score"))
    metrics["best_similarity"].append(case.get("best_embedding_similarity"))
    metrics["embedding_rank"].append(case.get("best_embedding_similarity_rank"))
    metrics["embedding_similarity"].append(case.get("embedding_similarity"))
    metrics["critic_rounds"].append(case.get("critic_rounds"))

    # diagnosis_revised is True / False / None (None == no parseable pre-critique diagnosis)
    revised = case.get("diagnosis_revised")
    if revised is not None:
        metrics["diagnosis_revised_n"] += 1
        if revised:
            metrics["diagnosis_revised"] += 1

    if case.get("Top_1 is_correct"):
        metrics["final_correct"] += 1

    if "consultation_analysis" in case and "diagnoses_considered" in case["consultation_analysis"]:
        metrics["avg_doctor_considered"].append(
            len(case["consultation_analysis"]["diagnoses_considered"])
        )
    else:
        # handle missing consultation gracefully
        metrics["avg_doctor_considered"].append(0)

    for k in K_VALUES:
        if case.get(f"Top_{k} is_correct"):
            metrics[f"top{k}_correct"] += 1
            rank_key = f"Top_{k} correct rank"
            if rank_key in case:
                metrics[f"top{k}_rank"].append(case[rank_key])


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

    print("=== Interaction Stats ===")
    print(f"Avg. Patient Turns: {avg(metrics['patient_turns'])}")
    print(f"Avg. Doctor Questions: {avg(metrics['doctor_questions'])}")
    print(f"Avg. Tests Requested: {avg(metrics['test_count'])}")
    print(f"Avg. Critic Rounds: {avg(metrics['critic_rounds'])}")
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

    print("\n=== Adversarial Critique ===")
    rev_n = metrics["diagnosis_revised_n"]
    rev_rate = round(metrics["diagnosis_revised"] / rev_n * 100, 2) if rev_n else float("nan")
    print(f"Diagnosis Revised After Critique: {rev_rate}% ({metrics['diagnosis_revised']}/{rev_n})")

    print("\n=== Accuracy ===")
    print(f"Final Diagnosis Accuracy: {acc(metrics['final_correct'])}%")
    for k in K_VALUES:
        print(f"Top-{k} Accuracy: {acc(metrics[f'top{k}_correct'])}%")

    print("\n=== Average Ranks (Correct Only) ===")
    for k in K_VALUES:
        print(f"Top-{k} Correct Avg. Rank: {avg(metrics[f'top{k}_rank'])}")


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
