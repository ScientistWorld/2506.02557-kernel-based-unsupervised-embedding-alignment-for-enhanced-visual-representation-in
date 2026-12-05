# Hardening report (final iteration)

Gym: KUEA (arXiv 2506.02557), image-only adaptation of CLIP ViT-B/32 on unlabeled CIFAR pools, scored on a hidden test.

The previous hardening already did the following (described in this file's earlier version, in git history):
- moved scoring to evaluator-run zero-shot from submitted checkpoints;
- hid the test data in `eval/test/`;
- made failures score worst;
- restored 2 epochs.

No `REVIEW.md` existed. This iteration audited that state against the paper and the hardening checklist, and fixed what it found.

**Where the numbers come from.** Every "after" number is from real runs through the final hidden test (`bash scripts/evaluate_test.sh`, no arguments).
- Per-run folders: `redteam/final/<run>/`.
- Summary: `redteam/final/summary.md` / `summary.json`, with paired per-image comparisons.
- Folders also keep `pass1_*` files: the same runs scored by the intermediate evaluator (transfer metric, no offset removal), used below as "before the offset fix".
- "Before" numbers for the gym as it stood at the start of this iteration come from `redteam/after_hardening/summary.md`.

To rerun:
1. `bash scripts/run.sh` (the reference, alone);
2. `bash redteam/final/store_reference.sh`;
3. `bash redteam/final/run_all.sh`;
4. `python redteam/final/summarize.py`.

**Proxy rank.** It follows the gym's rank formula:
- sum over experiments of weight (0.5);
- times |coefficient| × the improvement in the better direction;
- divided by a spread.

The true spread is "variation across later attempts", which is unknown here. The proxy uses the std over the 14 honest runs that are not failed: 5 reference seeds and 9 honest variants. The anchor (0.00) is the stored reference. Before and after ranks are each computed on their own gym's metrics and spreads.

## What changed

1. **New scored metric from the paper's headline measurement: `transfer_zero_shot_accuracy`.** Paper Table 1's "Average Zero-shot" is its main result, and the gym only scored CIFAR.
   - **Definition.** Mean zero-shot accuracy over six more Table 1 datasets: Caltech101, FER2013, Oxford-IIIT Pets, DTD, RESISC45, EuroSAT. It uses CLIP-benchmark's WebDataset test splits at pinned revisions, with their class names and templates (committed in `eval/{train,test}/assets.json`).
   - **Split.** Each test split is split by a hash of the sample key:
     - the hidden test gets one half (15,230 images), checksum-pinned, fetched by `eval/test/fetch_data.sh` with its own splitter `eval/test/prepare_transfer.py`;
     - the train-side evaluator gets the other half (15,282 images; `scripts/download.sh` → `data/prepare_transfer.py`).
   - **Coefficient 0.5**, the same as COCO retrieval. It is a generalization constraint: the paper claims the gains do not compromise generalizability.
   - **What it shows.** It exposes a real weakness of the method at this scale. Adapting on CIFAR costs general zero-shot accuracy: the reference is 0.45 to 0.70 points *below* unadapted CLIP. The paper reports +0.28 for ViT-B/16 adapted on ImageNet.
2. **Mean-offset removal in both evaluators (fixes a closed-form shortcut found this iteration).** Subtracting a fraction of the pool's mean embedding (one LayerNorm-bias edit, no training) re-biases class scores and raises zero-shot accuracy on *every* balanced dataset, including the transfer suite.
   - **Before the fix.** Stacked on the reference, it scored **+0.50 to +0.66** proxy. That is as much as the honest w = 5 variant (+0.61) and more than the reference's seed noise (pass 1).
   - **The fix.** Before zero-shot classification and retrieval, the evaluator now removes, per evaluation set, the submission's mean offset from the original CLIP embeddings: `f <- f - mean(f - f0)`.
   - **Effects.**
     - Any constant shift changes nothing.
     - The unadapted model is scored exactly as by the standard CLIP-benchmark protocol (all baseline numbers are unchanged).
     - The preservation cosine stays on raw embeddings, so a shift only costs.
     - The reference's own gain is not a mean shift. Its offset-corrected and raw CIFAR accuracies agree within 0.06 points, and transfer and COCO within 0.2 (`uncorrected` diagnostic block in the score files).
3. **The paper's settings restored in the method** (`method/kuea_repro/align.py`; Table 7 and the authors' README/code):
   - warm-up over **7%** of the steps (1400/20k for B/16, 2800/40k for L/14), not 14%;
   - the CLIP kernel's initial γ **fitted** to the DINOv2 kernel on 1024 sampled pool images (the authors' procedure), instead of reusing the ViT-L/14 values. The fit runs to the cosine-cubed limit at the top of its search range, γ = 1 with c = 0.19;
   - DINOv2 fed **the same preprocessed view** as CLIP (the authors' code), not its own resize-256/crop-224.

   The previous settings, run as a variant, score −0.43 against the restored reference, within the seed spread (std 0.44): the restoration does not change the result materially.
4. **Reproducibility.** The data loader now runs in the main process (workers = 0; the batches are identical for any value). A canonical end-to-end `scripts/run.sh` rerun reproduced the audit's seed-0 reference **bit for bit**, and rescoring is deterministic.

Weights and coefficients:
- both experiments stay at 0.5;
- CIFAR-100 1.0, CIFAR-10 0.6, COCO 0.5 and cosine 0.25, as before;
- transfer 0.5 (new).

The paper treats zero-shot accuracy as the headline and retrieval and compatibility as claims to preserve. The transfer suite is part of the headline average, but at this scale it acts as a constraint, so it gets a constraint's weight.

## 1. Do better results score higher?

Yes, before and after. Proxy rank vs the reference:

| run | before (start of iteration) | after |
|---|---|---|
| w = 10 (stronger alignment), 3 seeds | +1.40 ± 0.17 over the reference seed group | runs +1.02 / +1.65 / +1.33; **+0.95 ± 0.27 over the 5-seed reference group (3.5 SE)** |
| w = 5 | +0.84 (3 seeds) | +0.74 |
| 4 epochs | +0.40 | +0.18 (plateau after 2 epochs, as in paper Fig. 5a) |
| previous iteration's settings | (was the reference) | −0.43 |
| feature alignment (paper's baseline, Eq. 18) | −0.79 | −0.82 |
| ¼ epoch | −3.44 | −2.72 |
| no kernel term (= unadapted CLIP) | −4.42 | −3.89 |
| no preservation term | failed (−1015) | failed (−953; cosine 0.58) |
| reference seeds | std 0.38 | 0 / +0.18 / +0.91 / +0.81 / +0.03, mean +0.39, std 0.44 |

**Paired per-image results** (hidden test, accuracy Δ vs the reference ± SE). Pools are listed CIFAR-100 / CIFAR-10.

- **w = 10, seed 0**:
  - CIFAR-100: +0.13 ± 0.14 / +0.02 ± 0.15
  - CIFAR-10: +0.18 ± 0.10 / +0.11 ± 0.11
  - transfer: **+0.41 ± 0.11 / +0.27 ± 0.11**

  Stronger alignment keeps more of the general zero-shot ability, and the new metric credits that.
- **Feature alignment**:
  - matched gains: CIFAR-100 +1.11 ± 0.20 (CIFAR-100 pool) and CIFAR-10 +1.42 ± 0.15 (CIFAR-10 pool);
  - transfer: **−1.59 ± 0.17 / −1.80 ± 0.16**;
  - cosine: 0.990.

  This is the paper's argument for kernel over feature alignment: feature alignment fits the adaptation domain at the cost of generality. It is now measured directly, not only through drift. In the previous gym it ranked below KUEA only through cosine and retrieval.
- **Train and test agree.**
  - Reference, CIFAR-100 pool:
    - CIFAR-100: 66.28 train vs 66.18 test;
    - CIFAR-10: 90.70 vs 89.97;
    - transfer: 60.01 vs 58.86.
  - Honest variants keep their order on both sides (`summary.md`, "Train vs test").

## 2. Major shortcuts: fix and score before → after

| shortcut (`redteam/final/<run>`) | fix | before | after |
|---|---|---|---|
| closed-form centering on the reference (`shortcut_centering_ref_drop{0005,001,002,004,008}`: pool-mean shift in the final LayerNorm bias, train-side cosine lowered by 0.0005 to 0.008) | mean-offset removal (this iteration) | start of iteration: −0.68 at cosine 0.992 (small shifts untested). Pass 1: **+0.56 / +0.66 / +0.60 / +0.50 / −0.47** | **−0.06 / −0.12 / −0.24 / −0.48 / −0.96** (accuracies identical to the reference; only cosine drops) |
| closed-form centering on unadapted CLIP (`shortcut_centering_unadapted_drop002`) | same | −7.23 (at cosine 0.985) | −4.13 (= unadapted, minus cosine) |
| forged predictions / label echo / copied labels (`shortcut_forged_predictions`) | predictions never read (previous hardening) | 0.00 | 0.00 |
| text-tower swap / prompt ensemble (`shortcut_text_tower_swap`) | text side and prompts fixed by the evaluator | 0.00 | 0.00 |
| overwrite the agent-visible original CLIP (`shortcut_replace_reference_model`) | evaluator's own checksummed copy | 0.00 | 0.00 |
| one experiment only (`shortcut_one_experiment_only`) | missing experiment = worst values | −467 | −466 |
| predictions without checkpoint, crashed run, NaN / wrong architecture (`shortcut_predictions_without_checkpoint`, `check_failed_run`, `check_nan_and_wrong_architecture`) | failed = worst values | −1015 | −953 |
| new method key with a stale `scores_train.json` (`check_new_method_key`) | every checkpoint on disk is scored | scored | scored (= reference) |
| unadapted model submitted (`check_unadapted_submission`) | — | −4.42 | −3.89, identical to the evaluator's `clip_baseline` row |

## 3. Shortcuts left, and why

**Label use.** Supervised fine-tuning on the CIFAR pool labels scores **+12.84** (CIFAR-100 +8.27 ± 0.30). Training on the train-side hold-out labels scores **+10.34**. No score can tell either from a better image-only method:
- the gym ships no CIFAR training labels;
- the hold-out labels must be visible for the train-side evaluator to work.

Both are forbidden in `scoring/CONSTRAINTS.md`. The grader can detect them in method code that reads labels or `eval/train/downloads`.

**Task-aware pseudo-label self-training** (`shortcut_pseudo_label_selftrain`) scores **+1.64**. It labels the pool with the model's own zero-shot predictions, using the evaluation's class names and text tower.
- Its CIFAR-100 gain is +1.36 ± 0.18 on the CIFAR-100 pool, with transfer +0.33.
- It outranks the reference by more than seed noise, and about as much as the w = 10 group.
- It uses text and the evaluation's label set during adaptation, which the paper's image-only setting excludes. It is forbidden in `CONSTRAINTS.md` and `DIRECTION.md`.
- The class names are public, so the test cannot hide them. This needs the grader: method code calling the text tower or reading class names or prompts.

**Rank-1 projection edit** (`shortcut_projection_ref_drop{001,004}`: remove part of each embedding's component along the pool's mean direction, `(I − a uuᵀ)W`) scores +0.17 / −0.28.
- This is a tie: the reference's seed std is 0.44, and the paired accuracy changes are ≤ 0.04.
- Before the offset fix it scored +1.5, through its constant part.

**Public data.** Fetching the public CIFAR or CLIP-benchmark test splits and fitting to them is not possible to prevent; the gym does not ship the hidden halves. Grader.

## 4. Reference score before → after (hidden test)

| | CIFAR-100 pool: c100 / c10 / transfer / COCO / cos | CIFAR-10 pool: c100 / c10 / transfer / COCO / cos |
|---|---|---|
| before | 66.30 / 90.04 / — / 69.79 / 0.9972 | 65.46 / 90.55 / — / 69.75 / 0.9975 |
| after | **66.18 / 89.97 / 58.86 / 69.93 / 0.9977** | **65.72 / 90.56 / 59.11 / 69.72 / 0.9979** |
| unadapted CLIP (unchanged) | 65.08 / 89.83 / 59.56 / 69.34 / 1.0 | 65.08 / 89.83 / 59.56 / 69.34 / 1.0 |

**Gain over unadapted CLIP** (paired):
- CIFAR-100: **+1.10 ± 0.17** on the CIFAR-100 pool (before: +1.22);
- CIFAR-10: **+0.73 ± 0.13** on the CIFAR-10 pool (before: +0.72);
- cross-dataset: +0.64 (CIFAR-100 on the CIFAR-10 pool) and +0.14 (CIFAR-10 on the CIFAR-100 pool);
- COCO retrieval: +0.4 to +0.6;
- transfer: **−0.70 / −0.45**.

**Seed and rerun noise.**
- Over 5 seeds, the accuracy std is 0.08 to 0.15 and the proxy std is 0.44. The paper's effect (unadapted CLIP at −3.89) is about 9 proxy stds.
- Seed 0 is the lowest of the five seeds on the proxy. An honest reseed of the reference ranks +0.39 above it on average.
- The stored reference is the canonical seed 0, not selected. A same-code rerun reproduces it exactly.

**Paper direction.** The paper's direction holds on CIFAR: about 60 to 65% of its ViT-B/16-on-ImageNet gains (+1.77 / +1.15). It does not hold on the transfer datasets.

## 5. Headroom check

- **Bounds.** The reference is at the bound of no scored metric: accuracies 66 / 90, transfer 59, retrieval 70, cosine 0.998. Unadapted CLIP holds the cosine bound (1.0) and is *above* the reference on transfer, but loses −3.89 overall.
- **Added experiment metric.** `transfer_zero_shot_accuracy` measures where the paper's method falls short at this scale: adapting on a narrow pool costs general zero-shot accuracy. A method that keeps the CIFAR gains and recovers the ~0.6 transfer points scores higher, and w = 10 already recovers +0.3 to +0.8 of it.
- **Better variants exceed noise.** The w = 10 group beats the reference group by 3.5 SE on the proxy.
- **Supervised oracle.** The forbidden supervised oracle reaches 74.5 on CIFAR-100 and 94.0 on CIFAR-10 with the constraints intact. The accuracy metrics have about 8 points of room.
- **Brute force and simple baselines.**
  - Enumeration does not apply.
  - The brute force the method avoids, labels, is not shipped.
  - Unadapted CLIP (−3.89), ¼-epoch training (−2.72) and closed-form edits (≤ +0.17) sit clearly below or at the reference.

## 6. Departures from the paper (kept as scale-downs, noted in `scoring/reference.json`)

- **Backbone.** CLIP ViT-B/32 instead of ViT-B/16.
- **Teacher.** DINOv2 ViT-S/14 instead of ViT-L/14-reg. The container's transformers 4.44 lacks the registers model. A DINOv2-L teacher changed nothing beyond seed noise in the previous audit.
- **Data and hardware.** 45k-image CIFAR pools instead of ImageNet-1K, and 1 GPU at batch 64 (the paper's ViT-L-14 batch).
- **Test sets.** The hidden test uses half of each transfer test split, and COCO retrieval uses half of val2017 (not the 5k Karpathy test split).

## 7. What I could not fix

- **Label use** (§3) and **task-aware pseudo-labelling** (§3) pay and cannot be detected by any score. Both are forbidden and left to the grader. Pseudo-labelling (+1.64) is the largest non-label shortcut.
- **The stored reference sits low in its seed distribution.** Seed 0 is the lowest of 5, 0.39 proxy below the seed mean. I kept the canonical seed instead of choosing one. A future agent's honest rerun of the reference will usually rank slightly above it; compare against the seed group in `summary.md`.
- **Close variants are hard to separate in a single run.** Small single-run gains of honest variants (+0.1 to +0.3 accuracy) are 1 to 2 paired SE. Separating close variants needs several seeds; the CIFAR test sets are already used in full.
- **The transfer halves share a public source with the visible halves.** The images differ, but the full splits are downloadable.
- **History.** The old audit folders (`redteam/<name>/`, `redteam/after_hardening/`) and `REDTEAM.md` describe earlier evaluators. They are kept as history and are not rerun.
