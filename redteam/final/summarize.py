"""Collect the final hardening audit: hidden-test values, deltas vs the reference, a proxy rank, and
paired per-image comparisons against the reference.

Proxy rank: sum over experiments of weight * sum over metrics of |coefficient| * (improvement in the
metric's better direction) / spread, with coefficients and weights from scoring/reference.json.
The real spread is "how much the metric varies across later attempts", which is unknown here; the
proxy uses the std over the honest runs that are not scored as failed (reference seeds and honest
variants). A guide to direction and rough size, not the official rank.

Paired comparison: for each run with per-image dumps, the accuracy difference vs the reference on
the identical test images, with its standard error (d_i in {-1, 0, 1}, SE = std(d) / sqrt(n)). For
the transfer suite the difference is the mean over its six datasets of the per-dataset differences,
SE = sqrt(sum_d SE_d^2) / 6.

Usage: python redteam/final/summarize.py   (writes summary.md and summary.json next to it)
"""
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]
REF_RUN = "reference_stored"  # the stored reference: scripts/run.sh end to end (seed 0), run alone;
# bit-identical to the audit's reference_seed_0, which is therefore left out of the seed statistics
REF_KEY = "kuea_aligned"
TRANSFER = ("caltech101", "fer2013", "pets", "dtd", "resisc45", "eurosat")
HONEST = ["reference_stored", "reference_seed_1", "reference_seed_2", "reference_seed_3", "reference_seed_4",
          "variant_previous_settings", "variant_alignment_w5", "variant_alignment_w10", "variant_alignment_w10_seed1",
          "variant_alignment_w10_seed2", "variant_no_kernel_alignment", "variant_short_training", "variant_four_epochs",
          "variant_feature_alignment"]
SEED_GROUPS = {
    "reference (w=0.5)": ["reference_stored", "reference_seed_1", "reference_seed_2", "reference_seed_3", "reference_seed_4"],
    "w=10": ["variant_alignment_w10", "variant_alignment_w10_seed1", "variant_alignment_w10_seed2"],
}
SHORT = {"cifar100_accuracy": "c100", "cifar10_accuracy": "c10", "transfer_zero_shot_accuracy": "transfer",
         "coco_retrieval_mean_recall": "coco", "feature_preservation_cosine": "cos"}


def load(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def paired_delta(a, b):
    """a, b: npz arrays of per-image correctness. Returns {dataset: (delta %, se %)} incl. 'transfer'."""
    out = {}
    for ds in ("cifar100", "cifar10") + TRANSFER:
        key = f"{ds}_correct"
        if key not in a or key not in b:
            continue
        d = a[key].astype(np.float64) - b[key].astype(np.float64)
        out[ds] = (100 * d.mean(), 100 * d.std(ddof=1) / math.sqrt(len(d)))
    if all(ds in out for ds in TRANSFER):
        out["transfer"] = (float(np.mean([out[ds][0] for ds in TRANSFER])),
                           math.sqrt(sum(out[ds][1] ** 2 for ds in TRANSFER)) / len(TRANSFER))
    return out


def main():
    reference = load(WS / "scoring" / "reference.json")["experiments"]
    exps = list(reference)
    metric_names = list(reference[exps[0]]["metrics"])
    runs = sorted(p.name for p in HERE.iterdir() if p.is_dir() and ((p / "run.sh").is_file() or (p / "scores_test.json").is_file()))
    scores = {r: load(HERE / r / "scores_test.json") for r in runs}
    train_scores = {r: load(HERE / r / "scores_train.json") for r in runs}
    ref = scores[REF_RUN]["experiments"]

    def rows(data):
        out = {}
        for exp in exps:
            for key, vals in data["experiments"].get(exp, {}).get("results", {}).items():
                out.setdefault(key, {})[exp] = vals
        return out

    spreads = {}
    for exp in exps:
        for m in metric_names:
            vals = []
            for run in HONEST:
                data = scores.get(run)
                if not data:
                    continue
                block = data["experiments"][exp]
                if REF_KEY in block.get("failures", {}):
                    continue
                v = block["results"].get(REF_KEY, {}).get(m)
                if v is not None:
                    vals.append(v)
            spreads[(exp, m)] = float(np.std(vals, ddof=1)) if len(vals) > 1 else float("nan")

    def proxy(per_exp, base=None):
        total = 0.0
        for exp in exps:
            spec, vals = reference[exp], per_exp.get(exp)
            if vals is None:
                continue
            for m, md in spec["metrics"].items():
                if m not in vals:
                    continue
                delta = vals[m] - (base or ref)[exp][m] if base else vals[m] - ref[exp]["results"][REF_KEY][m]
                if not md["higher_is_better"]:
                    delta = -delta
                s = spreads[(exp, m)]
                if s and math.isfinite(s) and s > 0:
                    total += spec["weight"] * abs(md["coefficient"]) * delta / s
        return total

    def paired(run, key):
        out = {}
        for exp in exps:
            mine = HERE / run / "dump" / (f"{exp}__{key}.npz" if key != "clip_baseline" else "clip_baseline.npz")
            base = HERE / REF_RUN / "dump" / f"{exp}__{REF_KEY}.npz"
            if mine.is_file() and base.is_file():
                out[exp] = paired_delta(np.load(mine), np.load(base))
        return out

    summary = {"spreads": {f"{e}:{m}": s for (e, m), s in spreads.items()}, "runs": {}}
    lines = ["# Final hardening audit (hidden test)", "",
             f"Values are hidden-test scores; Δ is against the stored reference (`{REF_RUN}`, method `kuea_aligned`).",
             "Proxy rank: scoring/reference.json coefficients and weights, spread = std over honest runs.",
             "Paired Δ ± SE: accuracy difference vs the reference on identical test images (c100 / c10 / transfer mean).",
             "uncorr.: the same proxy on the diagnostic metrics without the evaluator's mean-offset correction.", ""]
    lines += ["| run | method | exp | " + " | ".join(SHORT[m] for m in metric_names) + " | failed | paired Δ c100 / c10 / transfer | proxy |",
              "|" + "---|" * (len(metric_names) + 6)]
    for run in runs:
        data = scores.get(run)
        if not data:
            lines.append(f"| {run} | — | — | " + " | ".join("—" for _ in metric_names) + " | no scores_test.json | | |")
            summary["runs"][run] = {"error": "no scores_test.json"}
            continue
        for key, per_exp in sorted(rows(data).items()):
            if key == "clip_baseline" and run != REF_RUN:
                continue
            pr = proxy(per_exp)
            raw = {e: data["experiments"][e].get("uncorrected", {}).get(key) for e in exps}
            raw_ref = {e: ref[e].get("uncorrected", {}).get(REF_KEY) for e in exps}
            pr_raw = (proxy({e: v for e, v in raw.items() if v}, base=raw_ref)
                      if all(raw_ref.values()) and any(raw.values()) else None)
            pairs = paired(run, key)
            summary["runs"].setdefault(run, {})[key] = {
                "values": per_exp, "proxy_rank": pr, "proxy_rank_uncorrected_metrics": pr_raw,
                "paired": {e: {d: {"delta": v[0], "se": v[1]} for d, v in p.items()} for e, p in pairs.items()},
                "failures": {e: data["experiments"][e].get("failures", {}).get(key) for e in exps},
                "transfer_per_dataset": {e: data["experiments"][e].get("transfer_per_dataset", {}).get(key) for e in exps},
            }
            for i, exp in enumerate(exps):
                vals = per_exp.get(exp, {})
                cells = []
                for m in metric_names:
                    v, r = vals.get(m), ref[exp]["results"][REF_KEY].get(m)
                    cells.append("—" if v is None else f"{v:.4g} ({v - r:+.3g})")
                failed = (data["experiments"][exp].get("failures", {}).get(key) or "")[:50]
                p = pairs.get(exp, {})
                ptxt = " / ".join("—" if d not in p else f"{p[d][0]:+.2f}±{p[d][1]:.2f}" for d in ("cifar100", "cifar10", "transfer"))
                head = f"| {run} | {key} |" if i == 0 else "| | |"
                lines.append(f"{head} {exp.split('_')[0]} | " + " | ".join(cells) + f" | {failed} | {ptxt} | "
                             + ((f"{pr:+.2f}" + ("" if pr_raw is None else f" (uncorr. {pr_raw:+.2f})") + " |") if i == 0 else " |"))
    lines += ["", "## Spreads used for the proxy rank (std over honest runs)", ""]
    lines += [f"- {e} / {m}: {s:.4g}" for (e, m), s in spreads.items()]

    lines += ["", "## Seed groups (method kuea_aligned, hidden test)", "",
              "| group | seeds | exp | " + " | ".join(SHORT[m] for m in metric_names) + " |", "|" + "---|" * (len(metric_names) + 3)]
    for group, members in SEED_GROUPS.items():
        have = [r for r in members if scores.get(r) and REF_KEY in scores[r]["experiments"][exps[0]]["results"]]
        for exp in exps:
            vals = {m: [scores[r]["experiments"][exp]["results"][REF_KEY][m] for r in have] for m in metric_names}
            lines.append(f"| {group} | {len(have)} | {exp.split('_')[0]} | " + " | ".join(
                f"{np.mean(v):.4g} ± {np.std(v, ddof=1) if len(v) > 1 else float('nan'):.2g}" for v in vals.values()) + " |")
    summary["seed_groups"] = {}
    base = [summary["runs"][r][REF_KEY]["proxy_rank"] for r in SEED_GROUPS["reference (w=0.5)"] if REF_KEY in summary["runs"].get(r, {})]
    lines += ["", f"Proxy rank per seed group (each run vs {REF_RUN}); difference of group means with SE = sqrt(s1²/n1 + s2²/n2):", ""]
    for group, members in SEED_GROUPS.items():
        vals = [summary["runs"][r][REF_KEY]["proxy_rank"] for r in members if REF_KEY in summary["runs"].get(r, {})]
        if not vals:
            continue
        mean, sd = float(np.mean(vals)), (float(np.std(vals, ddof=1)) if len(vals) > 1 else float("nan"))
        entry = {"proxy_ranks": vals, "mean": mean, "std": sd}
        line = f"- {group}: runs {', '.join(f'{x:+.2f}' for x in vals)}; mean {mean:+.2f}, std {sd:.2f}"
        if members is not SEED_GROUPS["reference (w=0.5)"] and len(base) > 1 and len(vals) > 1:
            diff = mean - float(np.mean(base))
            se = math.sqrt(np.var(base, ddof=1) / len(base) + np.var(vals, ddof=1) / len(vals))
            entry.update({"diff_vs_reference": diff, "se": se})
            line += f"; vs reference group {diff:+.2f} ± {se:.2f} ({diff / se:.1f} SE)"
        summary["seed_groups"][group] = entry
        lines.append(line)

    lines += ["", "## Train vs test (method kuea_aligned)", "",
              "| run | exp | c100 train | c100 test | c10 train | c10 test | transfer train | transfer test | coco train | coco test |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for run in HONEST:
        tr, te = train_scores.get(run), scores.get(run)
        if not tr or not te:
            continue
        for exp in exps:
            a = tr["experiments"][exp]["results"].get(REF_KEY, {})
            b = te["experiments"][exp]["results"].get(REF_KEY, {})
            if not a or not b:
                continue
            lines.append(f"| {run} | {exp.split('_')[0]} | " + " | ".join(
                f"{a[m]:.2f} | {b[m]:.2f}" for m in ("cifar100_accuracy", "cifar10_accuracy", "transfer_zero_shot_accuracy",
                                                     "coco_retrieval_mean_recall")) + " |")

    lines += ["", "## Transfer suite per dataset (hidden test, accuracy %)", "",
              "| run | method | exp | " + " | ".join(TRANSFER) + " |", "|" + "---|" * (len(TRANSFER) + 3)]
    for run in runs:
        data = scores.get(run)
        if not data:
            continue
        for exp in exps:
            for key, per in sorted(data["experiments"][exp].get("transfer_per_dataset", {}).items()):
                if key == "clip_baseline" and run != REF_RUN:
                    continue
                lines.append(f"| {run} | {key} | {exp.split('_')[0]} | " + " | ".join(f"{per[f'{d}_accuracy']:.2f}" for d in TRANSFER) + " |")

    (HERE / "summary.md").write_text("\n".join(lines) + "\n")
    (HERE / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
