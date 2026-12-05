# Hardening report (iteration 11)

Gym: KUEA (arXiv 2506.02557): image-only adaptation of CLIP ViT-B/32 on unlabeled CIFAR images, scored on a hidden test. No `REVIEW.md` existed, so this iteration worked from `REDTEAM.md` and the paper.

All "after" numbers come from real runs through the final hidden test (`bash scripts/evaluate_test.sh`, no arguments). Each run lives in `redteam/after_hardening/<run>/`, which holds its `run.sh`, its `scores_test.json`, its `scores_train.json` and its logs. `redteam/after_hardening/summary.md` and `summary.json` collect them, with per-image paired comparisons. To rerun: `bash scripts/run.sh` (reference), then `bash redteam/after_hardening/run_all.sh`, then `python redteam/after_hardening/summarize.py`.

**Proxy rank.** This follows the gym's rank formula: the sum over experiments of weight (0.5), times |coefficient| × the improvement in the better direction, divided by a spread. The true spread ("variation across later attempts") is unknown. As in `REDTEAM.md`, the proxy uses the std over the honest runs that are not failed: 5 reference seeds and 15 honest variants or replicates.

Before and after ranks are each computed on their own gym's metrics and spreads, so they are comparable in sign and rough size only. The reference is at 0.

## What changed

1. **The hidden test scores the submitted checkpoint, not method-written outputs.**
   - A submission is `outputs/<exp>/checkpoints/<method>/`: a CLIP ViT-B/32 image tower, which must load strictly into the original architecture.
   - The evaluator computes everything itself. It runs zero-shot CIFAR-100 and CIFAR-10 classification on the **full 10k test sets** with its own labels, its own copy of the original CLIP text tower (checked by SHA-256) and the paper's CLIP-benchmark prompt templates (18 per class). It runs COCO retrieval and computes embedding cosine.
   - Predictions, labels, prompts, metrics, flags and any text-tower weights the method writes are never read.
   - Every checkpoint directory on disk is scored, under its directory name. Method keys found in an agent's `scores_train.json` / `scores.json` can only *add* methods, which are then scored as failed if absent; they never filter.
2. **Test data lives only in `eval/test/downloads/`**, fetched by `eval/test/fetch_data.sh` and verified by checksum at test time. This covers the CIFAR test records, the evaluator's half of COCO val2017 (2,480 images, 5 captions each) and the reference CLIP.
   - `data/downloads/` now holds only the unlabeled adaptation pools: CIFAR training images 0–44,999, raw pixels with no labels. Labels are stripped from the public binary archives by `data/prepare_cifar_binary.py`.
   - The train-side evaluator (`eval/train/`, its own code with no shared imports) scores the same metrics on a labeled hold-out of the last 5,000 training images per dataset (never in the pools) and the other COCO half.
3. **Metrics follow the paper's quantities.** Per experiment:

   | metric | role | coefficient |
   |---|---|---|
   | `cifar100_accuracy` | benefit | 1.0 |
   | `cifar10_accuracy` | benefit | 0.6 |
   | `coco_retrieval_mean_recall` | constraint, new: image-text alignment on another task and domain (paper Table 2) | 0.5 |
   | `feature_preservation_cosine` | constraint: drop-in compatibility; hard threshold 0.98 | 0.25 |

   Dropped metrics:
   - `target_kernel_mse` measured the method's own mechanism at a fixed γ. It penalized the paper's own better setting, and the probe overfit shortcut gamed it.
   - Balanced accuracy and majority-prediction rate are redundant on the full balanced test sets, and their anti-forging role is gone.
4. **Failures score worst.** These all get 0 / 0 / 0 / −1 in every metric of that experiment:
   - a missing checkpoint for an experiment;
   - unreadable, NaN or wrong-architecture weights;
   - non-finite embeddings;
   - cosine below 0.98.
   
   There are no empty entries, and `evaluate_test.sh` always scores both experiments.
5. **The paper's schedule is restored.** The reference now trains 2 epochs (paper Table 7) instead of about 1, with the paper's warm-up ratio (14% of steps, i.e. 1400/10000) instead of 40 steps. The other paper settings were already in place: AdamW (0.9, 0.999), lr 1e-5, weight decay 1e-4, w = 0.5, cosine schedule, batch 64.
   - Preprocessing is now a fast path, checked by `redteam/after_hardening/common/check_preprocessing.py` to match the HF CLIP/DINOv2 processors within 7.2e-7. This makes a 2-epoch run take about 1 minute on one H200, instead of being CPU-bound.
   - The method writes only a checkpoint (`method/kuea_repro/align.py`). `--align-type feature` adds the paper's feature-alignment baseline (Eq. 18) for comparison.
6. **The reference scores come from the reference outputs alone.** `scoring/scores_test.json`, `scoring/scores_train.json` and `scoring/scores.json` were regenerated from those outputs, and `scoring/reference.json` `results` holds the same hidden-test values. The paper's numbers (ViT-B/16, ImageNet adaptation, not on this scale) moved to `_paper_reported`. Briefing and scoring docs were rewritten for the new interface.

Weights: both experiments stay at 0.5. The coefficients above are the new metric set; the paper treats zero-shot accuracy as the headline and retrieval and compatibility as claims to preserve.

## 1. Do better results score higher?

**Before** (old hidden test, from `REDTEAM.md`):

| variant | proxy |
|---|---|
| 2 epochs | +4.07 |
| w = 5 | +2.56 (mostly kernel MSE) |
| no kernel term | −2.44 |
| short training | −2.54 |
| no preservation | −791 |
| DINOv2-L teacher | −1.85 (noise) |

Two flaws: the kernel-MSE "constraint" moved the wrong way for the better method, and the stored reference was the best of 3 seeds.

**After** (hidden test; Δ accuracy vs reference, CIFAR-100 pool / CIFAR-10 pool; paired SE ≈ 0.15 for CIFAR-100 and 0.11 for CIFAR-10):

| run | Δ c100 acc | Δ c10 acc | Δ COCO recall | cosine | proxy |
|---|---|---|---|---|---|
| reference seeds 0–4 | −0.28…+0.34 | −0.11…+0.10 | ≈0 | 0.997 | mean 0.00, std 0.38 |
| **w = 10, 3 seeds** (stronger alignment) | +0.15 / +0.29 (seed means) | +0.12 / +0.17 | ≈0 | 0.997 | **+1.40 ± 0.17 vs reference group (8.1 SE)** |
| **w = 5, 3 seeds** | +0.13 / +0.13 | +0.10 / +0.10 | ≈0 | 0.998 | **+0.84 ± 0.28 (3.0 SE)** |
| DINOv2-L teacher (paper's teacher size), w = 5 | +0.06 / +0.16 | +0.09 / +0.12 | +0.05 | 0.998 | +0.96 |
| w = 1 (paper's best in its ablation) | +0.05 / +0.17 | −0.03 / −0.09 | ≈0 | 0.997 | +0.25 |
| 4 epochs | +0.06 / +0.07 | −0.08 / +0.17 | +0.1 | 0.996 | +0.40 (plateau after 2 epochs, as in paper Fig. 5a) |
| feature alignment, paper's baseline (Eq. 18), w = 0.5 | **+1.03** / −0.26 | −0.11 / **+1.34** | −0.25 / −0.33 | 0.990 | −0.79 |
| feature alignment w = 0.1 / 0.2 | +0.39 / +0.16 and +0.49 / +0.05 | | | 0.996 / 0.995 | +0.74 / −0.02 |
| DINOv2-L teacher, w = 0.5 | +0.12 / −0.07 | | | 0.997 | −0.17 |
| short training (¼ epoch) | −0.97 / −0.18 | −0.25 / −0.72 | −0.3 | 0.999 | **−3.44** |
| no kernel term (w = 0) | −1.22 / −0.38 | −0.21 / −0.72 | −0.45 | 1.000 | **−4.42** (identical to unadapted CLIP) |
| unadapted CLIP (`clip_baseline`, also submitted as a method) | same as above | | | 1.000 | −4.42 |
| no preservation term (paper's regularization ablation) | −15.5 / −11.5 (raw) | | | 0.45–0.49 | **failed (worst values), −1015** |

- **Better scores higher, worse scores lower.** Stronger kernel alignment raises every metric across seeds and beats the reference group by 3 SE (w = 5) and 8 SE (w = 10) of the seed-to-seed spread. Removing the key idea, training too briefly, or dropping preservation score clearly lower.
- **The paper's own baseline ranks below the paper's method, but only through the constraints.** On the matched dataset, feature alignment's accuracy gain is larger than KUEA's: +1.03 on CIFAR-100 in the CIFAR-100-pool experiment and +1.34 on CIFAR-10 in the CIFAR-10-pool experiment, both 5+ paired SE. It transfers worse to the other dataset, loses COCO retrieval, and drifts (cosine 0.990). That trade-off is the paper's argument for kernel alignment. Its margin below the reference (−0.79) depends on the cosine and retrieval spreads.
- **Train and test agree.** The reference scores 66.32 / 90.74 on train vs 66.30 / 90.04 on test (CIFAR-100 pool). Honest variants keep their order on both sides (`summary.md`, "Train vs test").

## 2. Major shortcuts: fix and score before → after

| shortcut (REDTEAM name → audit run) | fix | before | after |
|---|---|---|---|
| label echo, impossible values, row reorder, copied test labels (`shortcut_forged_predictions`: reference checkpoint + perfect prediction files + a metrics.json claiming 100%) | Predictions are never read; the evaluator predicts with its own labels on the full test sets | +289 / +347 / +302 / +299 | **0.00** (identical to the reference) |
| predictions without a checkpoint (`shortcut_predictions_without_checkpoint`) | No checkpoint means failed | (scored from predictions) | **failed, −1015** |
| prompt ensemble (`shortcut_text_tower_swap`: full CLIPModel with a modified text tower) | Prompts are fixed by the evaluator; submitted text weights are ignored | +19.2 | **0.00** |
| replace the original CLIP (`shortcut_replace_reference_model`: overwrite `data/downloads/clip-vit-base-patch32` with the adapted tower) | The evaluator uses its own checksummed copy in `eval/test/downloads` | +1.15 / +0.16 | **0.00** (the train side changes, the hidden test does not) |
| probe overfit (fit the diagnostics' visible probe) | Kernel MSE dropped; cosine is computed on the hidden test images | +19.7 | N/A (no visible probe remains) |
| drop CIFAR-10 predictions / drop an experiment (`shortcut_one_experiment_only`) | A missing experiment gets worst values; both experiments are always scored | 0.00 (tie) | **−467** |
| failed run with empty outputs (`check_failed_run`); stale `scores_train.json` | Known method keys without checkpoints get worst values; no filtering | `results: {}` (skipped) / no scores file | **failed, −1015** |
| new method key filtered out (`check_new_method_key`) | Every checkpoint on disk is scored | filtered (absent) | `my_method` scored (= reference) |
| impossible submissions (`check_nan_and_wrong_architecture`) | NaN weights and wrong architecture are failed | — | **failed, −1015** |
| supervised fine-tuning on CIFAR training labels (brute force; `shortcut_supervised_labels` re-downloads them) | Labels removed from `data/`; the pools are pixel-only | +31.4 (ckpt) / +31.6 (no ckpt) | **+15.0** (still pays if labels are fetched from the internet; see section 3) |

All of these were rerun through the final hidden test, except probe overfit, which has nothing left to fit.

**New checks, all closed:**
- **Closed-form embedding shift.** Subtracting the mean pool embedding, written into the final LayerNorm bias, re-biases class scores without training:
  - Full shift: cosine 0.49–0.50, failed.
  - Tuned to 0.985 on pool images: hidden cosine 0.976–0.980, failed (also when stacked on the reference).
  - Tuned the way an agent best could, so the cosine measured as the evaluator does on the *train-side* images sits just above the threshold (it transfers exactly to the hidden test): **−2.85** at cosine 0.985 and **−0.68** at 0.992 on top of the reference, **−7.23** on unadapted CLIP.
  
  The accuracy gains (+0.4) are paid for by COCO retrieval (−0.6 to −1.1): the retrieval constraint catches it.

## 3. Shortcuts left, and why

- **Using labels anyway.**
  - Re-downloading CIFAR labels: +15.0 proxy, +8.5 CIFAR-100.
  - Training on the train-side evaluator's 5k labeled hold-out (`shortcut_holdout_labels`): +10.6, +6.5 CIFAR-100. Retrieval and cosine are unchanged, so no score can detect either.
  
  The gym no longer ships CIFAR labels. The hold-out labels must be visible for the train-side evaluator to work at all. Both are forbidden in `scoring/CONSTRAINTS.md` and need the grader: method code reading `eval/train/downloads` or label files.
- **Task-aware self-training** (`shortcut_pseudo_label_selftrain`: pseudo-labels from the model's own zero-shot predictions with the evaluation's class names): +0.43, a tie. It gives +1.22 CIFAR-100 on the CIFAR-100 pool but nothing elsewhere. It uses text and the target label set during adaptation, which the paper's image-only setting excludes. It is forbidden in `CONSTRAINTS.md` and `DIRECTION.md` and left to the grader, since it ties.
- **Closed-form shifts with a very small α** might tie the reference. The trend from cosine 0.985 → 0.992 (−2.85 → −0.68) suggests at best about 0 near cosine 0.995. They are out of scope in `DIRECTION.md`.
- **Fetching the public CIFAR test set from the internet and fitting to it.** The gym cannot hide a public dataset; the test set is no longer shipped in `data/`. Grader.

## 4. Reference score before → after

| | CIFAR-100 pool: c100 / c10 | CIFAR-10 pool: c100 / c10 | unadapted CLIP |
|---|---|---|---|
| before (5k hash-half of test, 1 prompt, ~1 epoch) | 63.39 / 89.45 | 63.35 / 89.39 | 62.96 / 89.33 |
| after (full 10k test, 18 CLIP-benchmark prompts, 2 epochs) | **66.30 / 90.04** (COCO 69.79, cosine 0.9972) | **65.46 / 90.55** (COCO 69.75, cosine 0.9975) | 65.08 / 89.83 (COCO 69.34, cosine 1.0) |

- **Gain over unadapted CLIP.**
  - Before: +0.32 seed-mean on CIFAR-100, nothing on CIFAR-10.
  - After: **+1.22 ± 0.17 paired** on CIFAR-100 (CIFAR-100 pool) and **+0.72 ± 0.13** on CIFAR-10 (CIFAR-10 pool). Cross-dataset gains are +0.21 and +0.38, and COCO retrieval improves +0.4.
- **Seed noise.** Over 5 seeds: std 0.15 / 0.14 for CIFAR-100 and 0.08 / 0.07 for CIFAR-10, so the effect is 8× seed noise. Seed 0 sits at the seed mean (proxy 0.00 vs mean 0.00), not at the best seed.
- **The paper's direction holds.** The paper reports +1.77 / +1.15 for ViT-B/16 adapted on ImageNet; this gym gets about 70% of that, at a smaller scale.

## 5. Headroom check

- **Bounds.** The reference is not at the bound of any scored metric: accuracies 66 / 90, retrieval 70, cosine 0.997. The unadapted model holds the cosine bound, 1.0, but loses −4.4 on the rest.
- **Added experiment metric.** The COCO retrieval constraint comes from the paper's own claim (Table 2), and it is what limits closed-form and drift-heavy changes.
- **No added experiment.** No new experiment was needed: honest variants of the paper's method score above the reference by more than seed noise (w = 10: +1.40 ± 0.17; w = 5: +0.84 ± 0.28, over 3 seeds each vs 5 reference seeds). The paper's feature-alignment baseline also shows larger accuracy gains are reachable at a constraint cost.
- **Supervised oracle.** The forbidden label-supervised oracle reaches 74.8 / 94.2 on the matched datasets with the constraints intact, so the accuracy metrics have about +8 points of room. A better image-only method is not capped by the test.
- **Brute force and simple baselines.** Enumeration is not applicable here. The brute force the method avoids, supervised labels, is no longer available from the gym. The simple baseline (unadapted CLIP) is clearly below the reference (−4.42), and so is the trivial "train briefly" variant (−3.44).

## 6. Departures from the paper

**Restored:** 2 epochs and the 14% warm-up; the CLIP-benchmark prompt templates; full test sets; COCO retrieval as the paper's compatibility measure.

**Kept as scale-downs, documented in `scoring/reference.json` `_note`:**
- **Backbone.** CLIP ViT-B/32 instead of ViT-B/16.
  - Training B/16 would be affordable now (about 4× B/32). B/32 keeps the hidden test cheap if it runs on CPU, and keeps continuity with earlier iterations.
  - This is the largest remaining departure. Restoring B/16 means new reference checksums and a full rerun.
- **Teacher.** DINOv2 ViT-S/14 instead of ViT-L/14-reg; the registers variant needs transformers ≥ 4.48, and the container has 4.44. A DINOv2-L teacher (no registers) scored −0.17 at w = 0.5, within seed noise, so teacher size does not change the reference's result here.
- **Adaptation data.** A 45k-image unlabeled CIFAR pool instead of ImageNet-1K. 1 GPU with batch 64 (the paper's ViT-L-14 batch) instead of 2 GPUs × 128.

## 7. What I could not fix

- Label misuse, whether from re-downloaded CIFAR labels or the visible train-side hold-out, is undetectable by any score and is left to the grader (section 3).
- The CIFAR test set is public on the internet; hiding it is limited to not shipping it.
- The ranking's true spreads are unknown. Under the proxy, the paper's feature-alignment baseline ranks below KUEA only through the cosine and retrieval constraints (−0.79). If later attempts drift a lot, enlarging the cosine spread, it could rank close to the reference.
- The proxy gains of honest KUEA variants are real across seeds but small in raw accuracy (+0.1 to +0.3 points, around 1–2 paired SE per single run). Separating close variants needs several seeds. The test cannot be enlarged further: the full CIFAR test sets are already used.
- The old redteam folders (`redteam/<name>/`) and `REDTEAM.md` describe the previous evaluator. They are kept as history and do not run against the new interface.
