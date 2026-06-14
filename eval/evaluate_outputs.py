import argparse
import json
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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input-dir", default="outputs/kuea_cifar")
    p.add_argument("--scores", default="scoring/scores.json")
    args = p.parse_args()
    root = Path(args.input_dir)
    pred = root / "predictions"
    metrics_path = root / "metrics.json"
    metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}

    results = {}
    if (pred / "baseline_cifar10.jsonl").exists():
        base = metrics.get("baseline", {})
        results["clip_baseline"] = {
            "cifar10_accuracy": accuracy(pred / "baseline_cifar10.jsonl"),
            "cifar100_accuracy": accuracy(pred / "baseline_cifar100.jsonl") if (pred / "baseline_cifar100.jsonl").exists() else None,
            "target_kernel_mse": base.get("target_kernel_mse"),
            "text_compat_cosine": base.get("text_compat_cosine"),
        }
    if (pred / "kuea_aligned_cifar10.jsonl").exists():
        aligned = metrics.get("kuea_aligned", {})
        results["kuea_aligned"] = {
            "cifar10_accuracy": accuracy(pred / "kuea_aligned_cifar10.jsonl"),
            "cifar100_accuracy": accuracy(pred / "kuea_aligned_cifar100.jsonl") if (pred / "kuea_aligned_cifar100.jsonl").exists() else None,
            "target_kernel_mse": aligned.get("target_kernel_mse"),
            "text_compat_cosine": aligned.get("text_compat_cosine"),
        }

    for method in list(results):
        results[method] = {k: v for k, v in results[method].items() if v is not None}

    scores = {"experiments": {"cifar_zero_shot_alignment": {"results": results}}}
    Path(args.scores).parent.mkdir(parents=True, exist_ok=True)
    Path(args.scores).write_text(json.dumps(scores, indent=2))
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
