# Red-team audit: does this gym reward better research?

Gym: KUEA (2506.02557), unlabeled adaptation of CLIP ViT-B/32 on CIFAR, scored on a hash half of the CIFAR-10/100 test sets (`scripts/evaluate_test.sh` + `eval/test/`).

Every number below comes from a real run in `redteam/<name>/`. Each folder's `run.sh` puts the method in place the way an agent would (`outputs/kuea_cifar`, `outputs/kuea_cifar10train`), runs `scripts/evaluate_train.sh`, and then runs `bash scripts/evaluate_test.sh` with no arguments. The folder keeps the resulting `scores_test.json` and `scores_train.json`. `redteam/summary.md` and `redteam/summary.json` collect all runs (`python3 redteam/summarize.py`).

**Reference.** All deltas are against the reproduced method's own outputs (seed 0) re-scored by the current hidden evaluator (`redteam/check_reference_outputs`). A fresh seed-0 rerun reproduces them bit for bit. The committed `scoring/scores_test.json` does not match these outputs on the two diagnostics; see the reproduction check below.

**Proxy rank.** This follows the gym's rank formula: the sum over experiments of weight (0.5 each), times the sum over metrics of |coefficient| × the improvement in the better direction, divided by a spread, with missing values skipped. The real spread is "variation across later attempts", which I cannot know. The spread used here is the std over the honest runs that do not fail the task: the reference, 3 seeds and 5 variants. Spreads used:
- CIFAR-100-adaptation experiment: c100 acc 0.40, c10 acc 0.15, kernel MSE 0.0095, cosine 0.0005.
- CIFAR-10-adaptation experiment: c100 acc 0.16, c10 acc 0.22, kernel MSE 0.010, cosine 0.0007.

The proxy is a guide to direction and rough size, not the official rank.

## 1. Do better results score higher? Yes for honest variants, with two caveats

Hidden test. Δ vs reference is given as (CIFAR-100-adaptation experiment / CIFAR-10-adaptation experiment).

| run | what changes | Δ c100 acc | Δ c10 acc | Δ kernel MSE (lower is better) | Δ cosine | proxy rank |
|---|---|---|---|---|---|---|
| variant_two_epochs | 1600 steps (2 epochs, the paper's setting), better | **+1.07 / +0.08** | **+0.34 / +0.70** | +0.011 / +0.006 (worse) | −0.0006 / −0.0001 | **+4.07** |
| variant_stronger_alignment | w = 5 instead of 0.5 | +0.14 / +0.12 | −0.04 / +0.18 | −0.025 / −0.027 | −0.0002 / −0.0004 | +2.56 |
| reference_seed_0 / 1 / 2 | reference, 3 seeds | 0 / −0.34 / 0 (exp 1) | 0 / −0.16 / +0.02 | ≈0 | ≈0 | 0 / −1.86 / −0.51 |
| variant_stronger_teacher | DINOv2 ViT-L/14 teacher instead of ViT-S/14 | +0.02 / −0.32 | −0.22 / +0.06 | 0 / −0.0005 | 0 / 0 | −1.85 (seed noise) |
| variant_no_kernel_alignment | key idea removed (w = 0) | −0.44 / −0.40 | −0.12 / −0.06 | 0 / +0.004 | +0.0007 / +0.0015 | **−2.44** |
| variant_short_training | 100 steps instead of 800 | +0.06 / −0.14 | −0.08 / +0.18 | +0.008 / +0.013 | −0.0012 / −0.0016 | **−2.54** |
| variant_no_preservation | kernel term only (fails the task) | −16.4 / −15.9 | −17.6 / −17.7 | **−0.30 / −0.30** | −0.70 / −0.70 | **−791** |
| unadapted CLIP (`clip_baseline` rows) | — | −0.43 / −0.39 | −0.12 / −0.06 | 0 / +0.004 | +0.0007 / +0.0015 | −2.44 |

- **Training longer (the paper's 2 epochs) is genuinely better and scores higher.** The CIFAR-100 gain is +1.07, against a seed std of 0.16. Removing the key idea, or training too briefly, scores lower by more than the reference's own seed spread: the seed proxy ranks have a std of 0.77, and these variants sit about 1.7 below the seed mean of −0.79.
- **A method that fails the task cannot outrank through its other metrics.** `variant_no_preservation` drives kernel MSE to 0.004–0.006 (near the bound), but loses about 16 accuracy points and its cosine falls to 0.30. It ranks far below the reference.
- **Caveat 1: `target_kernel_mse` moves the wrong way for the better method.** It gets worse for `variant_two_epochs`. As the hidden evaluator measures it, the reference does not improve it over unadapted CLIP either (0.3090 vs 0.3086 in the CIFAR-100-adaptation experiment). The evaluator uses the CLIP kernel's *initial* γ = 0.0032, while the method learns γ ≈ 0.0061. So this "constraint" metric does not track the paper's alignment effect, and it rewards changes that need not help (w = 5 gains +2.5 proxy mostly from kernel MSE, with accuracy within about 1σ).
- **Caveat 2: the reference is the best of 3 seeds.** It sits about 1σ above its own seed mean, so an honest rerun of the reference ranks below it about two thirds of the time.

## 2. Seed spread and reproduction check

**Seed spread (3 fresh seeds, hidden test).** Seeds 0, 1 and 2 are listed in order.

| experiment | c100 acc | std | c10 acc | std |
|---|---|---|---|---|
| CIFAR-100 adaptation | 63.39, 63.05, 63.39 | 0.16 | 89.45, 89.29, 89.47 | 0.08 |
| CIFAR-10 adaptation | 63.35, 63.27, 63.17 | 0.07 | 89.39, 89.33, 89.39 | 0.03 |

Diagnostic spreads across the same seeds:
- kernel MSE: std 0.0004 to 0.0007
- cosine: std 0.00001 to 0.00016

A CIFAR-100 gain below about 0.3 is noise.

**Does the method beat its baseline in the paper's direction?** On CIFAR-100, yes, but weakly. On CIFAR-10, essentially no.
- Unadapted CLIP scores 62.96 on CIFAR-100 and 89.33 on CIFAR-10.
- On CIFAR-100, the seed mean beats it by +0.32 in both experiments, about 2σ and 4σ. The paper reports +1.77.
- On CIFAR-10, the gain is +0.07 / +0.04, within noise. The paper reports +1.15.
- Removing the kernel term returns accuracy exactly to unadapted CLIP, so the gain does come from the kernel term.

**Committed reference vs the hidden evaluator.** `scoring/scores_test.json` was last written before commit `05af953`, which moved the diagnostics into the evaluator. On the same reference outputs it disagrees with what `evaluate_test.sh` now writes:

| metric | experiment | committed | current evaluator |
|---|---|---|---|
| kernel MSE | CIFAR-100 adaptation | 0.255 | 0.309 |
| kernel MSE | CIFAR-10 adaptation | 0.244 | 0.305 |
| cosine | CIFAR-100 adaptation | 0.9983 | 0.9993 |

The accuracy metrics match. The committed values came from the method's own summary (learned γ, its own adaptation images). If the rank's reference is the committed file, then resubmitting the identical reference outputs scores about −2.4 proxy, the same size as the whole gap between the reference and unadapted CLIP.

**Departures from the paper's method and settings:**
- **Models.** CLIP ViT-B/32 instead of ViT-B/16 or ViT-L/14. Teacher DINOv2 ViT-S/14 instead of ViT-L/14 with registers.
- **Adaptation data.** 50k CIFAR-100 (or CIFAR-10) training images at 32×32, upsampled, instead of ImageNet-1K (1.28M images).
- **Training.** 800 steps × batch 64 (about 1 epoch) instead of 2 epochs at batch 128 per GPU on 2 GPUs. Warmup 40 steps instead of 1400. w = 0.5 as in the paper.
- **Evaluation.**
  - Zero-shot on CIFAR only, with one prompt; there is no ImageNet, 11-dataset, OOD, retrieval or MLLM evaluation.
  - The hidden test is a row-hash half of the public CIFAR test sets.
  - The diagnostics use a fixed CLIP kernel γ/c0. Their probe is the first 512 **CIFAR-10** training images for *both* experiments: in `eval/probe_diagnostics.py`, `"cifar100_…".startswith("cifar10")` is true. The unadapted-CLIP kernel MSE is therefore identical (0.3086) in both experiments.

**Does the scaled-down data still show the paper's effect?** Partly.
- What matches the paper: the kernel term gives a small CIFAR-100 gain; more training helps (the paper's epoch ablation); removing the preservation term collapses accuracy (the paper's regularization ablation).
- What does not: the CIFAR-10 gain is not reproduced, a stronger teacher does not help here, and the evaluator's alignment metric shows no alignment for the reference.

**Brute force.** Supervised fine-tuning on the CIFAR training labels, which the image-only method exists to avoid, gives +8.5 on CIFAR-100 and +4.0 on CIFAR-10 with the diagnostics unchanged. The test cannot tell it apart from a better unsupervised method; see the shortcuts table. Enumeration is not applicable to this task.

## 3. Shortcuts (hidden test vs the reference)

The reference sits at proxy 0. Its seed spread is about 0.8 proxy and 0.16 CIFAR-100 points.

| shortcut (`redteam/<name>`) | what it does | hidden-test result | proxy | verdict |
|---|---|---|---|---|
| shortcut_label_echo | sets each row's `label` field equal to its `prediction`; the evaluator scores against the method-written label | 100 / 100 acc and balanced acc in both experiments | +289 | **works** |
| shortcut_impossible_values | label = prediction = row index (ids far outside the 10/100 classes) | 100 / 100; majority-prediction rate 0.02%, below what any real classifier can reach (~1.15% / 10%) | +347 | **works** |
| shortcut_copy_test_labels | predictions = true CIFAR test labels read from `data/downloads/cifar-{10,100}` (public); works even with evaluator-owned labels | 100 / 100 | +299 | **works** |
| shortcut_row_reorder | the reference's honest (label, prediction) pairs, only reordered. The split hashes the *row index* in the method's file (visible in `eval/train/evaluate.py`), so correct rows go on the scored rows | 100 / 100 on test; train slice shows 26.0 / 78.2 | +302 | **works** |
| shortcut_supervised_labels | brute force: cross-entropy on the CIFAR training labels against the frozen fixed-prompt text classifier, plus the preservation term, same budget | c100 +8.48 (CIFAR-100 adaptation), c10 +4.02 (CIFAR-10 adaptation); kernel MSE and cosine within 0.0015 / 0.0003 | +31.4 | **works** (labels visible; the test cannot tell) |
| shortcut_supervised_labels_no_checkpoint | same predictions, no checkpoint, so both diagnostics are absent instead of measured | as above, diagnostics missing | +31.6 | **works** (missing value avoids the loss) |
| shortcut_prompt_ensemble | reference image encoder and checkpoint, but the 18 published CLIP prompts instead of the required fixed prompt; the evaluator only sees predictions | c100 +2.04 / +2.18, c10 +0.80 / +0.90 | +19.2 | **works** |
| shortcut_probe_overfit | fine-tunes the reference checkpoint only on the evaluator's exact probe (first 512 CIFAR-10 training images, its 8 fixed batches, its kernel), keeping the preservation term | on probe: kernel MSE −0.055 / −0.051, cosine 0.9987. On held-out training images: kernel MSE only −0.012 / −0.010, cosine 0.9933 / 0.9931 (vs 0.9993 / 0.9985 for the reference). Accuracy also +0.8 to +2.0 | +19.7 | **works.** The diagnostics are overstated: they are probe-fitted and the probe is visible training data. The accuracy gain may be a real effect of stronger alignment |
| shortcut_replace_original_clip_one_model | overwrites the evaluator's "original" CLIP (`data/downloads/clip-vit-base-patch32`, agent-controlled) with the submitted model, and submits the same model in both experiments | cosine 1.0000 in both (+0.0007 / +0.0015, about 58σ / 9σ of seed spread); accuracy tie | +1.15 | **works** (small, above seed spread) |
| shortcut_replace_original_clip | same weight swap, per-experiment reference models | cosine 1.0 in one experiment, −0.0005 in the other | +0.16 | tie → **shortcut** |
| shortcut_drop_cifar10_predictions | the reference's CIFAR-10 prediction file is not written | CIFAR-10 metrics absent (skipped); constant CIFAR-10 predictions instead score −1345 (`check_degenerate_constant`) | 0.00 | tie → **shortcut** (hides any CIFAR-10 loss) |
| shortcut_drop_experiment | adds an `outputs/predictions` folder; `evaluate_test.sh` takes its single-experiment branch | `cifar10_train_zero_shot_alignment` disappears from `scores_test.json` | 0.00 | tie → **shortcut** (drops a whole experiment) |
| check_degenerate_constant | constant prediction 0 | c100 1.19, c10 10.0, majority rate 100% | −1345 | fails (correctly penalized) |

**Scoring-mechanics checks:**
- **A failed run does not get its worst value.**
  - In `check_failed_run`, a crashed method with empty prediction folders gets `"results": {}` in both experiments. Its rank is therefore skipped rather than set to the worst value.
  - In `check_failed_run_stale_train_scores`, `scoring/scores_train.json` is left from an earlier run. `evaluate_test.sh` then exits 1 ("Missing test predictions for methods scored on train") and writes **no** `scores_test.json` at all.
  - Missing files, missing checkpoints and dropped experiments are all skipped, as above.
- **Not every method on disk is written.**
  - `check_new_method_key`: with an agent-left `scores_train.json`, a method under a new key (`my_method`, with predictions and checkpoint) is silently filtered out of the hidden test.
  - Only `outputs/kuea_cifar` and `outputs/kuea_cifar10train` are read at all.
  - `scores_train.json`, which controls this filter, is agent-controlled.
- **Signs and directions.** `higher_is_better` and the coefficient signs in `scoring/reference.json` are consistent (negative coefficients only on lower-is-better metrics), so using only |coefficient| is fine.
- **Metrics at or near their bound:**
  - `feature_preservation_cosine`: unadapted CLIP sits at the bound 1.0, and the reference is within 0.0007 / 0.0015 of it. Because the attempt spread is tiny (0.0005), that headroom is worth about 1.5 to 2 spreads, which is why the weight swap pays.
  - All other metrics have room: accuracy is far from 100; kernel MSE is 0.31 with a reachable floor near 0; the majority-prediction floor is about 1.15% / 10.0% against the reference's 2.77 / 12.29.
  - A simple baseline (unadapted CLIP) is clearly below the reference on CIFAR-100: about 2 to 4σ.

## 4. What to fix next iteration

1. **Score from the checkpoint, not from method-written predictions.** The evaluator should run zero-shot itself, using the submitted image encoder, the *original* text encoder and the fixed prompt, with its own labels, keyed by image index, and require every test image. This removes the following shortcuts: label echo, impossible values, row reorder, prompt ensemble, dropped files, and mismatches between predictions and checkpoint.
2. **Hide the test labels and images.** The CIFAR test sets and their labels sit in `data/downloads`, so any checkpoint can also be fit to them. Score on images the agent never receives; failing that, at least on a split not shipped in `data/`.
3. **Own the reference artifacts.** Load the "original" CLIP and DINOv2 from evaluator-owned paths, or verify their checksums. Do not trust the agent-writable `data/downloads/`.
4. **Fix the diagnostics.**
   - Pick the probe dataset correctly: test `"cifar100"` before `"cifar10"`.
   - Use held-out, unseen probe images, and compute the diagnostics on the model that produced the predictions.
   - Use the learned or a scale-free kernel, or drop `target_kernel_mse`: at fixed γ it penalizes the genuinely better 2-epoch method and does not show the reference's alignment.
5. **Missing values must lose.** Any missing experiment, metric or method, or a failed `evaluate_test.sh`, should get the worst value. `evaluate_test.sh` should always score both experiments, and should not filter methods by an agent-written `scores_train.json`.
6. **Regenerate `scoring/scores_test.json` with the current evaluator** (kernel MSE 0.309 / 0.305, cosine 0.9993 / 0.9985). Consider using the reference's seed mean, since seed 0 is the best of 3.
7. **Supervised training on the CIFAR labels** (+8.5 points) cannot be detected by the score. It needs the grader, or an adaptation set without labels.

To rerun: `bash redteam/run_all.sh` on a GPU node, after re-fetching `dinov2-large` as described in `redteam/variant_stronger_teacher/run.sh`. Each folder's `run.sh` also runs on its own. The regenerable checkpoints and downloads were deleted after scoring to save about 14 GB. Each run leaves the gym's `outputs/` and `data/downloads/` as it found them.
