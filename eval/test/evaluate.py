import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path


SPLIT_NAME = "test"
SPLIT_SEED = "kuea-cifar-row-split-v1"


def infer_dataset(path):
    name = path.name.lower()
    if "cifar100" in name:
        return "cifar100"
    if "cifar10" in name:
        return "cifar10"
    return None


def in_test_slice(dataset, row_index):
    key = f"{SPLIT_SEED}:{dataset}:{row_index}".encode("utf-8")
    return hashlib.sha256(key).digest()[0] % 2 == 1


def methods_from_train_scores(path, experiment_name):
    scores_path = Path(path)
    if not scores_path.exists():
        return None
    scores = json.loads(scores_path.read_text())
    experiments = scores.get("experiments", scores)
    exp = experiments.get(experiment_name, {})
    results = exp.get("results", exp) if isinstance(exp, dict) else {}
    return {method for method in results if not method.startswith("_")}


def collect_prediction_results(pred_dir, required_methods=None):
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
            for row_index, line in enumerate(f):
                if not in_test_slice(dataset, row_index):
                    continue
                row = json.loads(line)
                method = row.get("method") or path.stem.rsplit(f"_{dataset}", 1)[0]
                if required_methods is not None and method not in required_methods:
                    continue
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
                entropy = -sum((count / total) * math.log(count / total) for count in counts["predictions"].values())
                max_entropy = math.log(max(len(counts["classes"]), 2))
                results[method][f"{dataset}_majority_prediction_rate"] = 100.0 * majority
                results[method][f"{dataset}_prediction_entropy"] = entropy / max_entropy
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
    p.add_argument("--scores", default="scoring/scores_test.json")
    p.add_argument("--experiment-name", default="cifar100_train_zero_shot_alignment")
    p.add_argument("--train-scores", default="scoring/scores_train.json")
    p.add_argument("--merge", action="store_true", help="merge this experiment into an existing scores file")
    args = p.parse_args()

    root = Path(args.input_dir)
    pred = root / "predictions"
    metrics_path = root / "metrics.json"
    metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    required_methods = methods_from_train_scores(args.train_scores, args.experiment_name)

    results = collect_prediction_results(pred, required_methods=required_methods)
    if required_methods is not None:
        missing = sorted(required_methods.difference(results))
        if missing:
            raise SystemExit(f"Missing test predictions for methods scored on train: {', '.join(missing)}")
    add_diagnostics(results, metrics)

    for method in list(results):
        results[method] = {k: v for k, v in results[method].items() if v is not None}

    scores_path = Path(args.scores)
    if args.merge and scores_path.exists():
        scores = json.loads(scores_path.read_text())
        scores.setdefault("experiments", {})
    else:
        scores = {"experiments": {}}
    scores["experiments"][args.experiment_name] = {"slice": SPLIT_NAME, "results": results}
    scores_path.parent.mkdir(parents=True, exist_ok=True)
    scores_path.write_text(json.dumps(scores, indent=2))
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
