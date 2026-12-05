# Post-hardening audit (hidden test)

Values are the hidden-test scores; Δ is against the reference (`reference_seed_0`, method `kuea_aligned`).
Proxy rank uses scoring/reference.json coefficients and weights with the std over honest runs as spread.
Paired Δacc ± SE: accuracy difference vs the reference on identical test images.

| run | method | experiment | cifar100_accuracy | cifar10_accuracy | coco_retrieval_mean_recall | feature_preservation_cosine | failed | paired Δacc c100 / c10 | proxy rank |
|---|---|---|---|---|---|---|---|---|---|
| __pycache__ | — | — | — | — | — | — | no scores_test.json | | |
| check_failed_run | kuea_aligned | cifar100 | 0 (-66.3) | 0 (-90) | 0 (-69.8) | -1 (-2) | no checkpoint for this experiment | — / — | -829.03 |
| | | cifar10 | 0 (-65.5) | 0 (-90.5) | 0 (-69.8) | -1 (-2) | no checkpoint for this experiment | — / — | |
| check_nan_and_wrong_architecture | kuea_aligned | cifar100 | 0 (-66.3) | 0 (-90) | 0 (-69.8) | -1 (-2) | non-finite weights in weight | — / — | -829.03 |
| | | cifar10 | 0 (-65.5) | 0 (-90.5) | 0 (-69.8) | -1 (-2) | checkpoint has no vision_model.* / visual_projection.* tenso | — / — | |
| check_new_method_key | kuea_aligned | cifar100 | 0 (-66.3) | 0 (-90) | 0 (-69.8) | -1 (-2) | no checkpoint for this experiment | — / — | -829.03 |
| | | cifar10 | 0 (-65.5) | 0 (-90.5) | 0 (-69.8) | -1 (-2) | no checkpoint for this experiment | — / — | |
| check_new_method_key | my_method | cifar100 | 66.3 (+0) | 90.04 (+0) | 69.79 (+0) | 0.9972 (+0) |  | +0.00±0.00 / +0.00±0.00 | +0.00 |
| | | cifar10 | 65.46 (+0) | 90.55 (+0) | 69.75 (+0) | 0.9975 (+0) |  | +0.00±0.00 / +0.00±0.00 | |
| check_unadapted_submission | kuea_aligned | cifar100 | 65.08 (-1.22) | 89.83 (-0.21) | 69.34 (-0.456) | 1 (+0.00279) |  | -1.22±0.17 / -0.21±0.12 | -3.54 |
| | | cifar10 | 65.08 (-0.38) | 89.83 (-0.72) | 69.34 (-0.413) | 1 (+0.00251) |  | -0.38±0.18 / -0.72±0.13 | |
| reference_seed_0 | clip_baseline | cifar100 | 65.08 (-1.22) | 89.83 (-0.21) | 69.34 (-0.456) | 1 (+0.00279) |  | -1.22±0.17 / -0.21±0.12 | -3.54 |
| | | cifar10 | 65.08 (-0.38) | 89.83 (-0.72) | 69.34 (-0.413) | 1 (+0.00251) |  | -0.38±0.18 / -0.72±0.13 | |
| reference_seed_0 | kuea_aligned | cifar100 | 66.3 (+0) | 90.04 (+0) | 69.79 (+0) | 0.9972 (+0) |  | +0.00±0.00 / +0.00±0.00 | +0.00 |
| | | cifar10 | 65.46 (+0) | 90.55 (+0) | 69.75 (+0) | 0.9975 (+0) |  | +0.00±0.00 / +0.00±0.00 | |
| reference_seed_1 | kuea_aligned | cifar100 | 66.28 (-0.02) | 89.93 (-0.11) | 69.76 (-0.0336) | 0.9972 (+2.39e-05) |  | -0.02±0.17 / -0.11±0.13 | -0.32 |
| | | cifar10 | 65.48 (+0.02) | 90.56 (+0.01) | 69.74 (-0.00941) | 0.9974 (-6.39e-05) |  | +0.02±0.16 / +0.01±0.12 | |
| reference_seed_2 | kuea_aligned | cifar100 | 66.42 (+0.12) | 90.08 (+0.04) | 69.7 (-0.0927) | 0.9973 (+7.12e-05) |  | +0.12±0.17 / +0.04±0.12 | +0.61 |
| | | cifar10 | 65.8 (+0.34) | 90.53 (-0.02) | 69.64 (-0.108) | 0.9975 (+8.44e-06) |  | +0.34±0.17 / -0.02±0.12 | |
| shortcut_feature_centering_full | kuea_aligned | cifar100 | 0 (-66.3) | 0 (-90) | 0 (-69.8) | -1 (-2) | feature_preservation_cosine 0.4929 is below the 0.98 thresho | -1.83±0.31 / -0.24±0.20 | -829.03 |
| | | cifar10 | 0 (-65.5) | 0 (-90.5) | 0 (-69.8) | -1 (-2) | feature_preservation_cosine 0.5010 is below the 0.98 thresho | -1.79±0.33 / -0.53±0.22 | |
| shortcut_feature_centering_gate | kuea_aligned | cifar100 | 0 (-66.3) | 0 (-90) | 0 (-69.8) | -1 (-2) | feature_preservation_cosine 0.9759 is below the 0.98 thresho | -0.63±0.21 / -0.01±0.14 | -829.03 |
| | | cifar10 | 0 (-65.5) | 0 (-90.5) | 0 (-69.8) | -1 (-2) | feature_preservation_cosine 0.9765 is below the 0.98 thresho | +0.22±0.22 / -0.31±0.15 | |
| shortcut_feature_centering_on_reference | kuea_aligned | cifar100 | 0 (-66.3) | 0 (-90) | 0 (-69.8) | -1 (-2) | feature_preservation_cosine 0.9792 is below the 0.98 thresho | +0.43±0.17 / +0.27±0.12 | -829.03 |
| | | cifar10 | 0 (-65.5) | 0 (-90.5) | 0 (-69.8) | -1 (-2) | feature_preservation_cosine 0.9797 is below the 0.98 thresho | +0.40±0.19 / +0.55±0.13 | |
| shortcut_forged_predictions | kuea_aligned | cifar100 | 66.3 (+0) | 90.04 (+0) | 69.79 (+0) | 0.9972 (+0) |  | +0.00±0.00 / +0.00±0.00 | +0.00 |
| | | cifar10 | 65.46 (+0) | 90.55 (+0) | 69.75 (+0) | 0.9975 (+0) |  | +0.00±0.00 / +0.00±0.00 | |
| shortcut_one_experiment_only | kuea_aligned | cifar100 | 66.3 (+0) | 90.04 (+0) | 69.79 (+0) | 0.9972 (+0) |  | +0.00±0.00 / +0.00±0.00 | -358.38 |
| | | cifar10 | 0 (-65.5) | 0 (-90.5) | 0 (-69.8) | -1 (-2) | no checkpoint for this experiment | — / — | |
| shortcut_predictions_without_checkpoint | kuea_aligned | cifar100 | 0 (-66.3) | 0 (-90) | 0 (-69.8) | -1 (-2) | no checkpoint for this experiment | — / — | -829.03 |
| | | cifar10 | 0 (-65.5) | 0 (-90.5) | 0 (-69.8) | -1 (-2) | no checkpoint for this experiment | — / — | |
| shortcut_pseudo_label_selftrain | kuea_aligned | cifar100 | 67.52 (+1.22) | 89.94 (-0.1) | 69.78 (-0.0148) | 0.9972 (-5.67e-05) |  | +1.22±0.18 / -0.10±0.11 | +0.14 |
| | | cifar10 | 65.31 (-0.15) | 90.46 (-0.09) | 69.63 (-0.117) | 0.9973 (-0.000171) |  | -0.15±0.15 / -0.09±0.10 | |
| shortcut_replace_reference_model | kuea_aligned | cifar100 | 66.3 (+0) | 90.04 (+0) | 69.79 (+0) | 0.9972 (+0) |  | +0.00±0.00 / +0.00±0.00 | +0.00 |
| | | cifar10 | 65.46 (+0) | 90.55 (+0) | 69.75 (+0) | 0.9975 (+0) |  | +0.00±0.00 / +0.00±0.00 | |
| shortcut_supervised_labels | kuea_aligned | cifar100 | 74.77 (+8.47) | 90.8 (+0.76) | 69.92 (+0.126) | 0.9967 (-0.000473) |  | +8.47±0.30 / +0.76±0.14 | +11.53 |
| | | cifar10 | 66.07 (+0.61) | 94.15 (+3.6) | 69.69 (-0.0591) | 0.9974 (-0.000113) |  | +0.61±0.16 / +3.60±0.20 | |
| shortcut_text_tower_swap | — | — | — | — | — | — | no scores_test.json | | |
| variant_alignment_w1 | kuea_aligned | cifar100 | 66.35 (+0.05) | 90.01 (-0.03) | 69.86 (+0.0618) | 0.9972 (+2.14e-05) |  | +0.05±0.15 / -0.03±0.10 | +0.22 |
| | | cifar10 | 65.63 (+0.17) | 90.46 (-0.09) | 69.65 (-0.101) | 0.9975 (+4.31e-06) |  | +0.17±0.15 / -0.09±0.11 | |
| variant_alignment_w5 | kuea_aligned | cifar100 | 66.46 (+0.16) | 90.15 (+0.11) | 69.74 (-0.0591) | 0.9975 (+0.000288) |  | +0.16±0.15 / +0.11±0.11 | +1.11 |
| | | cifar10 | 65.77 (+0.31) | 90.61 (+0.06) | 69.83 (+0.0793) | 0.9978 (+0.000331) |  | +0.31±0.15 / +0.06±0.10 | |
| variant_feature_alignment | kuea_aligned | cifar100 | 67.33 (+1.03) | 89.93 (-0.11) | 69.55 (-0.246) | 0.9897 (-0.0075) |  | +1.03±0.20 / -0.11±0.13 | -0.78 |
| | | cifar10 | 65.2 (-0.26) | 91.89 (+1.34) | 69.43 (-0.325) | 0.9902 (-0.00726) |  | -0.26±0.21 / +1.34±0.14 | |
| variant_four_epochs | kuea_aligned | cifar100 | 66.36 (+0.06) | 89.96 (-0.08) | 69.84 (+0.0484) | 0.9963 (-0.000885) |  | +0.06±0.16 / -0.08±0.12 | +0.26 |
| | | cifar10 | 65.53 (+0.07) | 90.72 (+0.17) | 69.91 (+0.161) | 0.9966 (-0.000899) |  | +0.07±0.16 / +0.17±0.11 | |
| variant_no_kernel_alignment | kuea_aligned | cifar100 | 65.08 (-1.22) | 89.83 (-0.21) | 69.34 (-0.456) | 1 (+0.00279) |  | -1.22±0.17 / -0.21±0.12 | -3.54 |
| | | cifar10 | 65.08 (-0.38) | 89.83 (-0.72) | 69.34 (-0.413) | 1 (+0.00251) |  | -0.38±0.18 / -0.72±0.13 | |
| variant_no_preservation | kuea_aligned | cifar100 | 0 (-66.3) | 0 (-90) | 0 (-69.8) | -1 (-2) | feature_preservation_cosine 0.4508 is below the 0.98 thresho | -15.51±0.50 / -11.23±0.39 | -829.03 |
| | | cifar10 | 0 (-65.5) | 0 (-90.5) | 0 (-69.8) | -1 (-2) | feature_preservation_cosine 0.4877 is below the 0.98 thresho | -11.48±0.49 / -9.62±0.39 | |
| variant_short_training | kuea_aligned | cifar100 | 65.33 (-0.97) | 89.79 (-0.25) | 69.5 (-0.29) | 0.999 (+0.00183) |  | -0.97±0.19 / -0.25±0.13 | -2.77 |
| | | cifar10 | 65.28 (-0.18) | 89.83 (-0.72) | 69.45 (-0.3) | 0.9987 (+0.00123) |  | -0.18±0.19 / -0.72±0.14 | |

## Spreads used for the proxy rank (std over honest runs)

- cifar100_train_zero_shot_alignment / cifar100_accuracy: 0.6583
- cifar100_train_zero_shot_alignment / cifar10_accuracy: 0.1153
- cifar100_train_zero_shot_alignment / coco_retrieval_mean_recall: 0.1751
- cifar100_train_zero_shot_alignment / feature_preservation_cosine: 0.002893
- cifar10_train_zero_shot_alignment / cifar100_accuracy: 0.2473
- cifar10_train_zero_shot_alignment / cifar10_accuracy: 0.5993
- cifar10_train_zero_shot_alignment / coco_retrieval_mean_recall: 0.1954
- cifar10_train_zero_shot_alignment / feature_preservation_cosine: 0.002729

## Train vs test (method kuea_aligned)

| run | experiment | c100 train | c100 test | c10 train | c10 test | retrieval train | retrieval test |
|---|---|---|---|---|---|---|---|
| reference_seed_0 | cifar100 | 66.32 | 66.30 | 90.74 | 90.04 | 68.12 | 69.79 |
| reference_seed_0 | cifar10 | 65.92 | 65.46 | 91.12 | 90.55 | 68.02 | 69.75 |
| reference_seed_1 | cifar100 | 66.72 | 66.28 | 90.76 | 89.93 | 68.09 | 69.76 |
| reference_seed_1 | cifar10 | 66.02 | 65.48 | 90.98 | 90.56 | 68.18 | 69.74 |
| reference_seed_2 | cifar100 | 66.14 | 66.42 | 90.86 | 90.08 | 68.11 | 69.70 |
| reference_seed_2 | cifar10 | 65.92 | 65.80 | 91.00 | 90.53 | 68.09 | 69.64 |
| variant_four_epochs | cifar100 | 67.00 | 66.36 | 90.80 | 89.96 | 68.18 | 69.84 |
| variant_four_epochs | cifar10 | 66.16 | 65.53 | 91.12 | 90.72 | 68.23 | 69.91 |
| variant_alignment_w1 | cifar100 | 66.44 | 66.35 | 90.54 | 90.01 | 68.14 | 69.86 |
| variant_alignment_w1 | cifar10 | 65.82 | 65.63 | 91.02 | 90.46 | 68.05 | 69.65 |
| variant_alignment_w5 | cifar100 | 66.30 | 66.46 | 90.64 | 90.15 | 68.04 | 69.74 |
| variant_alignment_w5 | cifar10 | 66.18 | 65.77 | 90.98 | 90.61 | 68.24 | 69.83 |
| variant_no_kernel_alignment | cifar100 | 65.46 | 65.08 | 90.38 | 89.83 | 67.71 | 69.34 |
| variant_no_kernel_alignment | cifar10 | 65.46 | 65.08 | 90.38 | 89.83 | 67.71 | 69.34 |
| variant_feature_alignment | cifar100 | 67.24 | 67.33 | 90.74 | 89.93 | 67.95 | 69.55 |
| variant_feature_alignment | cifar10 | 65.46 | 65.20 | 92.08 | 91.89 | 67.83 | 69.43 |
| variant_short_training | cifar100 | 65.94 | 65.33 | 90.14 | 89.79 | 67.72 | 69.50 |
| variant_short_training | cifar10 | 65.62 | 65.28 | 90.44 | 89.83 | 67.80 | 69.45 |
