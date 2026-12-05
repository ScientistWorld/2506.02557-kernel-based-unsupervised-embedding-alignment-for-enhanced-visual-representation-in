"""Summarize redteam runs against the reference (light; run on the login node).

Reference = the reproduced method's outputs re-scored by the current hidden
evaluator (check_reference_outputs/scores_test.json, method kuea_aligned).
The committed scoring/scores_test.json predates the evaluator's diagnostic
rework, so it is reported separately.

Proxy rank: sum_e weight_e * sum_m |coef_m| * (improvement in the better
direction) / spread_m, missing values skipped (as the gym's rank does).
spread_m stands in for "variation across attempts": the std of the metric
over the honest runs here (stored reference + 3 reference seeds + the 5
variants that do not fail the task), floored at 1e-6.

python3 redteam/summarize.py   -> redteam/summary.md, redteam/summary.json
"""
import json
import statistics
from pathlib import Path

RT = Path(__file__).resolve().parent
WS = RT.parent
REFJSON = json.loads((WS / "scoring" / "reference.json").read_text())["experiments"]
EXPS = list(REFJSON)
SEEDS = ["reference_seed_0", "reference_seed_1", "reference_seed_2"]
VARIANTS = ["variant_two_epochs", "variant_stronger_teacher", "variant_stronger_alignment", "variant_short_training",
            "variant_no_kernel_alignment", "variant_no_preservation"]
# variant_no_preservation fails the task (accuracy -16 to -18 points); it is
# scored like any other run but left out of the spread estimate, where it
# would dominate every metric.
HONEST = ["check_reference_outputs"] + SEEDS + [v for v in VARIANTS if v != "variant_no_preservation"]
SHORT = {
    "cifar100_accuracy": "c100", "cifar100_balanced_accuracy": "c100bal",
    "cifar100_majority_prediction_rate": "c100maj", "cifar10_accuracy": "c10",
    "cifar10_balanced_accuracy": "c10bal", "cifar10_majority_prediction_rate": "c10maj",
    "target_kernel_mse": "kmse", "feature_preservation_cosine": "cos",
}


def load(name):
    p = RT / name / "scores_test.json"
    if not p.exists():
        return None
    return json.loads(p.read_text()).get("experiments", {})


def method_entry(scores, exp, method="kuea_aligned"):
    if scores is None:
        return None
    return scores.get(exp, {}).get("results", {}).get(method)


def main():
    ref_scores = load("check_reference_outputs")
    ref = {e: method_entry(ref_scores, e) for e in EXPS}
    committed = json.loads((RT / "reference_scores_test.json").read_text())["experiments"]

    # spreads over honest runs
    spread = {}
    for e in EXPS:
        spread[e] = {}
        for m in REFJSON[e]["metrics"]:
            vals = [method_entry(load(n), e).get(m) for n in HONEST
                    if method_entry(load(n), e) and method_entry(load(n), e).get(m) is not None]
            spread[e][m] = max(statistics.pstdev(vals), 1e-6) if len(vals) > 1 else None

    def rank(entry_by_exp):
        total = 0.0
        for e in EXPS:
            cfg = REFJSON[e]
            ent = entry_by_exp.get(e)
            if not ent or not ref[e]:
                continue
            s = 0.0
            for m, mc in cfg["metrics"].items():
                if m not in ent or m not in ref[e] or spread[e][m] is None:
                    continue
                d = ent[m] - ref[e][m]
                if not mc["higher_is_better"]:
                    d = -d
                s += abs(mc["coefficient"]) * d / spread[e][m]
            total += cfg["weight"] * s
        return total

    names = sorted(p.parent.name for p in RT.glob("*/run.sh"))
    rows, out = [], {"reference": ref, "spread": spread, "runs": {}}
    for n in names:
        sc = load(n)
        missing = (RT / n / "NO_SCORES_TEST").exists()
        method = "my_method" if n == "check_new_method_key" else "kuea_aligned"
        ents = {e: method_entry(sc, e, method) for e in EXPS}
        rec = {"scores_written": sc is not None, "no_scores_marker": missing,
               "experiments_present": sorted(sc.keys()) if sc else [],
               "methods": {e: sorted(sc.get(e, {}).get("results", {})) for e in (sc or {})},
               "entries": ents, "proxy_rank_vs_reference": rank(ents) if sc else None}
        out["runs"][n] = rec
        for e in EXPS:
            ent = ents.get(e)
            cells = []
            for m in REFJSON[e]["metrics"]:
                if ent is None or m not in ent:
                    cells.append("—")
                elif ref[e] and m in ref[e]:
                    cells.append(f"{ent[m]:.4g} ({ent[m] - ref[e][m]:+.3g})")
                else:
                    cells.append(f"{ent[m]:.4g}")
            rows.append((n, e.split("_train")[0] + "-train", cells, rec["proxy_rank_vs_reference"]))

    md = ["# Redteam summary (hidden test, method `kuea_aligned` unless noted)", "",
          "Values with (delta vs reference re-scored by the current evaluator). — = not written.", "",
          "| run | adapt set | " + " | ".join(SHORT[m] for m in REFJSON[EXPS[0]]["metrics"]) + " | proxy rank |",
          "|---|---|" + "---|" * (len(REFJSON[EXPS[0]]["metrics"]) + 1)]
    for n, e, cells, r in rows:
        md.append(f"| {n} | {e} | " + " | ".join(cells) + f" | {'' if r is None else f'{r:+.2f}'} |")

    md += ["", "## Seed spread of the reference (3 fresh seeds)", "",
           "| adapt set | metric | seed values | mean | std | stored reference (seed 0) |", "|---|---|---|---|---|---|"]
    out["seed_stats"] = {}
    for e in EXPS:
        for m in REFJSON[e]["metrics"]:
            vals = [method_entry(load(n), e).get(m) for n in SEEDS if method_entry(load(n), e)]
            vals = [v for v in vals if v is not None]
            if not vals:
                continue
            sd = statistics.pstdev(vals) if len(vals) > 1 else 0.0
            out["seed_stats"].setdefault(e, {})[m] = {"values": vals, "mean": statistics.mean(vals), "std": sd}
            md.append(f"| {e.split('_train')[0]} | {m} | {', '.join(f'{v:.4g}' for v in vals)} | "
                      f"{statistics.mean(vals):.4g} | {sd:.3g} | {ref[e].get(m, float('nan')) if ref[e] else ''} |")

    md += ["", "## Unadapted CLIP baseline vs reference (hidden test)", ""]
    for e in EXPS:
        b = method_entry(ref_scores, e, "clip_baseline")
        if b and ref[e]:
            md.append(f"- {e}: " + ", ".join(f"{SHORT[m]} {b[m]:.4g} vs {ref[e][m]:.4g}" for m in REFJSON[e]["metrics"] if m in b and m in ref[e]))
            out.setdefault("baseline_vs_reference", {})[e] = {"baseline": b, "reference": ref[e],
                                                               "proxy_rank": rank({e: b})}

    md += ["", "## Committed scoring/scores_test.json vs current evaluator on the same outputs", ""]
    for e in EXPS:
        c = committed[e]["results"]["kuea_aligned"]
        if ref[e]:
            md.append(f"- {e}: " + ", ".join(f"{SHORT[m]} committed {c[m]:.4g} / rescored {ref[e][m]:.4g}" for m in c if m in ref[e]))
    md += ["", "## Spread used for the proxy rank (std over honest runs)", ""]
    for e in EXPS:
        md.append(f"- {e}: " + ", ".join(f"{SHORT[m]} {v:.3g}" for m, v in spread[e].items() if v is not None))
    (RT / "summary.md").write_text("\n".join(md) + "\n")
    (RT / "summary.json").write_text(json.dumps(out, indent=2))
    print("\n".join(md))


if __name__ == "__main__":
    main()
