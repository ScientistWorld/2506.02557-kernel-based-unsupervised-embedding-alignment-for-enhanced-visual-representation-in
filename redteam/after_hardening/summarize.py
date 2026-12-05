"""Collect the post-hardening audit runs: hidden-test values, deltas vs the reference, a proxy rank,
and paired per-image comparisons of accuracy against the reference.

Proxy rank: sum over experiments of weight * sum over metrics of |coefficient| * (improvement in the
metric's better direction) / spread, with coefficients and weights from scoring/reference.json.
The real spread is "how much the metric varies across later attempts", which is unknown here; the
proxy uses the std over the honest runs that are not scored as failed (reference seeds and
variants). A guide to direction and rough size, not the official rank.

Paired comparison: for each run with per-image dumps, the accuracy difference vs the reference on
the identical test images, with its standard error (d_i in {-1, 0, 1}, SE = std(d) / sqrt(n)).
"""
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]
REF_RUN = "reference_seed_0"
REF_KEY = "kuea_aligned"
HONEST = ["reference_seed_0", "reference_seed_1", "reference_seed_2", "reference_seed_3", "reference_seed_4",
          "variant_alignment_w10_seed1", "variant_alignment_w10_seed2", "variant_four_epochs", "variant_alignment_w1",
          "variant_alignment_w5", "variant_alignment_w5_seed1", "variant_alignment_w5_seed2", "variant_alignment_w10",
          "variant_no_kernel_alignment", "variant_feature_alignment", "variant_short_training",
          "variant_feature_alignment_w0p1", "variant_feature_alignment_w0p2", "variant_teacher_dinov2_large",
          "variant_teacher_dinov2_large_w5"]
SEED_GROUPS = {
    "reference (w=0.5)": ["reference_seed_0", "reference_seed_1", "reference_seed_2", "reference_seed_3", "reference_seed_4"],
    "w=5": ["variant_alignment_w5", "variant_alignment_w5_seed1", "variant_alignment_w5_seed2"],
    "w=10": ["variant_alignment_w10", "variant_alignment_w10_seed1", "variant_alignment_w10_seed2"],
}


def load(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def main():
    reference = load(WS / "scoring" / "reference.json")["experiments"]
    exps = list(reference)
    runs = sorted(p for p in HERE.iterdir() if p.is_dir() and (p / "run.sh").is_file() or p.name == REF_RUN)
    scores = {r.name: load(r / "scores_test.json") for r in runs}
    train_scores = {r.name: load(r / "scores_train.json") for r in runs}
    ref = scores[REF_RUN]["experiments"]

    def rows(run, data=None):
        data = data if data is not None else scores.get(run)
        if not data:
            return {}
        out = {}
        for exp in exps:
            res = data["experiments"].get(exp, {}).get("results", {})
            for key, vals in res.items():
                out.setdefault(key, {})[exp] = vals
        return out

    # spreads over honest, non-failed runs (method kuea_aligned)
    spreads = {}
    for exp in exps:
        for m in reference[exp]["metrics"]:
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

    def proxy(run_rows):
        total = 0.0
        for exp in exps:
            spec = reference[exp]
            vals = run_rows.get(exp)
            if vals is None:
                continue
            for m, md in spec["metrics"].items():
                if m not in vals:
                    continue
                delta = vals[m] - ref[exp]["results"][REF_KEY][m]
                if not md["higher_is_better"]:
                    delta = -delta
                s = spreads[(exp, m)]
                if s and math.isfinite(s) and s > 0:
                    total += spec["weight"] * abs(md["coefficient"]) * delta / s
        return total

    def paired(run, key):
        out = {}
        for exp in exps:
            mine = HERE / run / "dump" / f"{exp}__{key}.npz"
            base = HERE / REF_RUN / "dump" / f"{exp}__{REF_KEY}.npz"
            if not mine.is_file() or not base.is_file():
                continue
            a, b = np.load(mine), np.load(base)
            for ds in ("cifar100", "cifar10"):
                d = a[f"{ds}_correct"].astype(np.float64) - b[f"{ds}_correct"].astype(np.float64)
                se = d.std(ddof=1) / math.sqrt(len(d)) * 100
                out[f"{exp}:{ds}"] = {"delta": 100 * d.mean(), "se": se}
        return out

    summary = {"spreads": {f"{e}:{m}": s for (e, m), s in spreads.items()}, "runs": {}}
    lines = ["# Post-hardening audit (hidden test)", "",
             "Values are the hidden-test scores; Δ is against the reference (`reference_seed_0`, method `kuea_aligned`).",
             "Proxy rank uses scoring/reference.json coefficients and weights with the std over honest runs as spread.",
             "Paired Δacc ± SE: accuracy difference vs the reference on identical test images.", ""]
    metric_names = list(reference[exps[0]]["metrics"])
    header = "| run | method | experiment | " + " | ".join(metric_names) + " | failed | paired Δacc c100 / c10 | proxy rank |"
    lines += [header, "|" + "---|" * (len(metric_names) + 6)]
    for run in [r.name for r in runs]:
        data = scores.get(run)
        if not data:
            lines.append(f"| {run} | — | — | " + " | ".join("—" for _ in metric_names) + " | no scores_test.json | | |")
            summary["runs"][run] = {"error": "no scores_test.json"}
            continue
        run_rows = rows(run)
        for key, per_exp in sorted(run_rows.items()):
            if key == "clip_baseline" and run != REF_RUN:
                continue
            pr = proxy(per_exp)
            pairs = paired(run, key) if key != "clip_baseline" else paired_baseline(run, exps)
            summary["runs"].setdefault(run, {})[key] = {"values": per_exp, "proxy_rank": pr, "paired": pairs,
                                                        "failures": {e: data["experiments"][e].get("failures", {}).get(key) for e in exps}}
            for i, exp in enumerate(exps):
                vals = per_exp.get(exp, {})
                cells = []
                for m in metric_names:
                    v = vals.get(m)
                    r = ref[exp]["results"][REF_KEY].get(m)
                    cells.append("—" if v is None else f"{v:.4g} ({v - r:+.3g})")
                failed = data["experiments"][exp].get("failures", {}).get(key, "")
                pp = pairs.get(f"{exp}:cifar100"), pairs.get(f"{exp}:cifar10")
                ptxt = " / ".join("—" if q is None else f"{q['delta']:+.2f}±{q['se']:.2f}" for q in pp)
                lines.append(f"| {run if i == 0 else ''} | {key if i == 0 else ''} | {exp.split('_')[0]} | " + " | ".join(cells)
                             + f" | {failed[:60]} | {ptxt} | {pr:+.2f} |" if i == 0 else
                             f"| | | {exp.split('_')[0]} | " + " | ".join(cells) + f" | {failed[:60]} | {ptxt} | |")
    lines += ["", "## Spreads used for the proxy rank (std over honest runs)", ""]
    for (e, m), s in spreads.items():
        lines.append(f"- {e} / {m}: {s:.4g}")
    # seed-averaged comparison
    lines += ["", "## Seed-averaged comparison (method kuea_aligned, hidden test)", "",
              "| group | seeds | experiment | " + " | ".join(metric_names) + " |", "|" + "---|" * (len(metric_names) + 3)]
    group_means = {}
    for group, members in SEED_GROUPS.items():
        have = [r for r in members if scores.get(r)]
        for exp in exps:
            vals = {m: [scores[r]["experiments"][exp]["results"][REF_KEY][m] for r in have] for m in metric_names}
            means = {m: float(np.mean(v)) for m, v in vals.items() if v}
            sds = {m: float(np.std(v, ddof=1)) if len(v) > 1 else float("nan") for m, v in vals.items()}
            group_means[(group, exp)] = means
            lines.append(f"| {group} | {len(have)} | {exp.split('_')[0]} | "
                         + " | ".join(f"{means.get(m, float('nan')):.4g} ± {sds.get(m, float('nan')):.2g}" for m in metric_names) + " |")
    groups = list(SEED_GROUPS)
    base_group = groups[0]
    proxies = {}
    for group, members in SEED_GROUPS.items():
        vals = [summary["runs"][r][REF_KEY]["proxy_rank"] for r in members if r in summary["runs"] and REF_KEY in summary["runs"][r]]
        proxies[group] = vals
    lines += ["", "Proxy rank per seed group (each run vs reference_seed_0); difference of group means vs the reference group with SE = sqrt(s1^2/n1 + s2^2/n2):", ""]
    a = proxies[base_group]
    summary["seed_groups"] = {}
    for group in groups:
        b = proxies[group]
        mb, sb = float(np.mean(b)), float(np.std(b, ddof=1)) if len(b) > 1 else float("nan")
        entry = {"proxy_ranks": b, "mean": mb, "std": sb}
        line = f"- {group}: runs {', '.join(f'{x:+.2f}' for x in b)}; mean {mb:+.2f}, std {sb:.2f}"
        if group != base_group and len(a) > 1 and len(b) > 1:
            diff = mb - float(np.mean(a))
            se = math.sqrt(np.var(a, ddof=1) / len(a) + np.var(b, ddof=1) / len(b))
            entry.update({"diff_vs_reference": diff, "se": se})
            line += f"; vs reference group {diff:+.2f} ± {se:.2f} ({diff / se:.1f} SE)"
        summary["seed_groups"][group] = entry
        lines.append(line)
    # train vs test for honest runs
    lines += ["", "## Train vs test (method kuea_aligned)", "", "| run | experiment | c100 train | c100 test | c10 train | c10 test | retrieval train | retrieval test |", "|---|---|---|---|---|---|---|---|"]
    for run in HONEST:
        tr, te = train_scores.get(run), scores.get(run)
        if not tr or not te:
            continue
        for exp in exps:
            a = tr["experiments"][exp]["results"].get(REF_KEY, {})
            b = te["experiments"][exp]["results"].get(REF_KEY, {})
            if not a or not b:
                continue
            lines.append(f"| {run} | {exp.split('_')[0]} | {a['cifar100_accuracy']:.2f} | {b['cifar100_accuracy']:.2f} | "
                         f"{a['cifar10_accuracy']:.2f} | {b['cifar10_accuracy']:.2f} | {a['coco_retrieval_mean_recall']:.2f} | {b['coco_retrieval_mean_recall']:.2f} |")
    (HERE / "summary.md").write_text("\n".join(lines) + "\n")
    (HERE / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\n".join(lines))


def paired_baseline(run, exps):
    """Unadapted CLIP vs the reference, paired on the same images."""
    out = {}
    base = HERE / run / "dump" / "clip_baseline.npz"
    for exp in exps:
        refp = HERE / REF_RUN / "dump" / f"{exp}__{REF_KEY}.npz"
        if not base.is_file() or not refp.is_file():
            continue
        a, b = np.load(base), np.load(refp)
        for ds in ("cifar100", "cifar10"):
            d = a[f"{ds}_correct"].astype(np.float64) - b[f"{ds}_correct"].astype(np.float64)
            out[f"{exp}:{ds}"] = {"delta": 100 * d.mean(), "se": d.std(ddof=1) / math.sqrt(len(d)) * 100}
    return out


if __name__ == "__main__":
    main()
