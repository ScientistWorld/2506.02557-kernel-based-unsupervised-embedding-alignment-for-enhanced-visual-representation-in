import argparse
import json
from collections import defaultdict
from pathlib import Path


def accuracy(path):
    correct = 0
    total = 0
    with Path(path).open() as f:
        for line in f:
            row = json.loads(line)
            correct += int(row["label"] == row["prediction"])
            total += 1
    return 100.0 * correct / max(total, 1)


def infer_dataset(path):
    name = path.name.lower()
    if "cifar100" in name:
        return "cifar100"
    if "cifar10" in name:
        return "cifar10"
    return None


def collect_prediction_results(pred_dir):
    grouped = defaultdict(
        lambda: defaultdict(
            lambda: {
                "correct": 0,
                "total": 0,
                "classes": defaultdict(lambda: {"correct": 0, "total": 0}),
                "predictions": defaultdict(int),
            }
        )
    )
    for path in sorted(pred_dir.glob("*.jsonl")):
        dataset = infer_dataset(path)
        if dataset is None:
            continue
        with path.open() as f:
            for line in f:
                row = json.loads(line)
                method = row.get("method") or path.stem.rsplit(f"_{dataset}", 1)[0]
                label = row["label"]
                correct = int(label == row["prediction"])
                grouped[method][dataset]["correct"] += correct
                grouped[method][dataset]["total"] += 1
                grouped[method][dataset]["classes"][label]["correct"] += correct
                grouped[method][dataset]["classes"][label]["total"] += 1
                grouped[method][dataset]["predictions"][row["prediction"]] += 1

    results = {}
    for method, per_dataset in grouped.items():
        results[method] = {}
        for dataset, counts in per_dataset.items():
            total = max(counts["total"], 1)
            results[method][f"{dataset}_accuracy"] = 100.0 * counts["correct"] / total
            recalls = [
                class_counts["correct"] / class_counts["total"]
                for class_counts in counts["classes"].values()
                if class_counts["total"] > 0
            ]
            if recalls:
                results[method][f"{dataset}_balanced_accuracy"] = 100.0 * sum(recalls) / len(recalls)
            if counts["predictions"]:
                majority = max(counts["predictions"].values()) / total
                results[method][f"{dataset}_majority_prediction_rate"] = 100.0 * majority
    return results


def add_diagnostics(results, metrics):
    aliases = {
        "text_compat_cosine": "feature_preservation_cosine",
        "feature_preservation_cosine": "feature_preservation_cosine",
        "target_kernel_mse": "target_kernel_mse",
    }
    method_aliases = {"baseline": "clip_baseline"}
    for raw_method, values in metrics.items():
        method = method_aliases.get(raw_method, raw_method)
        if not isinstance(values, dict) or method not in results:
            continue
        for source_key, target_key in aliases.items():
            if source_key in values:
                results[method][target_key] = values[source_key]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input-dir", default="outputs/kuea_cifar")
    p.add_argument("--scores", default="scoring/scores.json")
    p.add_argument("--experiment-name", default="cifar100_train_zero_shot_alignment")
    p.add_argument("--merge", action="store_true", help="merge this experiment into an existing scores file")
    args = p.parse_args()
    root = Path(args.input_dir)
    pred = root / "predictions"
    metrics_path = root / "metrics.json"
    metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}

    results = collect_prediction_results(pred)
    add_diagnostics(results, metrics)

    for method in list(results):
        results[method] = {k: v for k, v in results[method].items() if v is not None}

    scores_path = Path(args.scores)
    if args.merge and scores_path.exists():
        scores = json.loads(scores_path.read_text())
        scores.setdefault("experiments", {})
    else:
        scores = {"experiments": {}}
    scores["experiments"][args.experiment_name] = {"results": results}
    scores_path.parent.mkdir(parents=True, exist_ok=True)
    scores_path.write_text(json.dumps(scores, indent=2))
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
