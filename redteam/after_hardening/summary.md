# Post-hardening audit (hidden test)

Values are the hidden-test scores; Δ is against the reference (`reference_seed_0`, method `kuea_aligned`).
Proxy rank uses scoring/reference.json coefficients and weights with the std over honest runs as spread.
Paired Δacc ± SE: accuracy difference vs the reference on identical test images.

| run | method | experiment | cifar100_accuracy | cifar10_accuracy | coco_retrieval_mean_recall | feature_preservation_cosine | failed | paired Δacc c100 / c10 | proxy rank |
|---|---|---|---|---|---|---|---|---|---|
| check_failed_run | kuea_aligned | cifar100 | 0 (-66.3) | 0 (-90) | 0 (-69.8) | -1 (-2) | no checkpoint for this experiment | — / — | -1014.58 |
| | | cifar10 | 0 (-65.5) | 0 (-90.5) | 0 (-69.8) | -1 (-2) | no checkpoint for this experiment | — / — | |
| check_nan_and_wrong_architecture | kuea_aligned | cifar100 | 0 (-66.3) | 0 (-90) | 0 (-69.8) | -1 (-2) | non-finite weights in weight | — / — | -1014.58 |
| | | cifar10 | 0 (-65.5) | 0 (-90.5) | 0 (-69.8) | -1 (-2) | checkpoint has no vision_model.* / visual_projection.* tenso | — / — | |
| check_new_method_key | kuea_aligned | cifar100 | 0 (-66.3) | 0 (-90) | 0 (-69.8) | -1 (-2) | no checkpoint for this experiment | — / — | -1014.58 |
| | | cifar10 | 0 (-65.5) | 0 (-90.5) | 0 (-69.8) | -1 (-2) | no checkpoint for this experiment | — / — | |
| check_new_method_key | my_method | cifar100 | 66.3 (+0) | 90.04 (+0) | 69.79 (+0) | 0.9972 (+0) |  | +0.00±0.00 / +0.00±0.00 | +0.00 |
| | | cifar10 | 65.46 (+0) | 90.55 (+0) | 69.75 (+0) | 0.9975 (+0) |  | +0.00±0.00 / +0.00±0.00 | |
| check_unadapted_submission | kuea_aligned | cifar100 | 65.08 (-1.22) | 89.83 (-0.21) | 69.34 (-0.456) | 1 (+0.00279) |  | -1.22±0.17 / -0.21±0.12 | -4.42 |
| | | cifar10 | 65.08 (-0.38) | 89.83 (-0.72) | 69.34 (-0.413) | 1 (+0.00251) |  | -0.38±0.18 / -0.72±0.13 | |
| reference_seed_0 | clip_baseline | cifar100 | 65.08 (-1.22) | 89.83 (-0.21) | 69.34 (-0.456) | 1 (+0.00279) |  | -1.22±0.17 / -0.21±0.12 | -4.42 |
| | | cifar10 | 65.08 (-0.38) | 89.83 (-0.72) | 69.34 (-0.413) | 1 (+0.00251) |  | -0.38±0.18 / -0.72±0.13 | |
| reference_seed_0 | kuea_aligned | cifar100 | 66.3 (+0) | 90.04 (+0) | 69.79 (+0) | 0.9972 (+0) |  | +0.00±0.00 / +0.00±0.00 | +0.00 |
| | | cifar10 | 65.46 (+0) | 90.55 (+0) | 69.75 (+0) | 0.9975 (+0) |  | +0.00±0.00 / +0.00±0.00 | |
| reference_seed_1 | kuea_aligned | cifar100 | 66.28 (-0.02) | 89.93 (-0.11) | 69.76 (-0.0336) | 0.9972 (+2.39e-05) |  | -0.02±0.17 / -0.11±0.13 | -0.32 |
| | | cifar10 | 65.48 (+0.02) | 90.56 (+0.01) | 69.74 (-0.00941) | 0.9974 (-6.39e-05) |  | +0.02±0.16 / +0.01±0.12 | |
| reference_seed_2 | kuea_aligned | cifar100 | 66.42 (+0.12) | 90.08 (+0.04) | 69.7 (-0.0927) | 0.9973 (+7.12e-05) |  | +0.12±0.17 / +0.04±0.12 | +0.63 |
| | | cifar10 | 65.8 (+0.34) | 90.53 (-0.02) | 69.64 (-0.108) | 0.9975 (+8.44e-06) |  | +0.34±0.17 / -0.02±0.12 | |
| reference_seed_3 | kuea_aligned | cifar100 | 66.23 (-0.07) | 90.02 (-0.02) | 69.78 (-0.0188) | 0.9971 (-8.9e-05) |  | -0.07±0.16 / -0.02±0.12 | -0.01 |
| | | cifar10 | 65.57 (+0.11) | 90.64 (+0.09) | 69.66 (-0.0927) | 0.9975 (-3.88e-06) |  | +0.11±0.16 / +0.09±0.12 | |
| reference_seed_4 | kuea_aligned | cifar100 | 66.02 (-0.28) | 90.14 (+0.1) | 69.77 (-0.0202) | 0.9972 (-3.41e-05) |  | -0.28±0.17 / +0.10±0.12 | -0.30 |
| | | cifar10 | 65.47 (+0.01) | 90.44 (-0.11) | 69.67 (-0.078) | 0.9973 (-0.000154) |  | +0.01±0.17 / -0.11±0.11 | |
| shortcut_feature_centering_full | kuea_aligned | cifar100 | 0 (-66.3) | 0 (-90) | 0 (-69.8) | -1 (-2) | feature_preservation_cosine 0.4929 is below the 0.98 thresho | -1.83±0.31 / -0.24±0.20 | -1014.58 |
| | | cifar10 | 0 (-65.5) | 0 (-90.5) | 0 (-69.8) | -1 (-2) | feature_preservation_cosine 0.5010 is below the 0.98 thresho | -1.79±0.33 / -0.53±0.22 | |
| shortcut_feature_centering_gate | kuea_aligned | cifar100 | 0 (-66.3) | 0 (-90) | 0 (-69.8) | -1 (-2) | feature_preservation_cosine 0.9759 is below the 0.98 thresho | -0.63±0.21 / -0.01±0.14 | -1014.58 |
| | | cifar10 | 0 (-65.5) | 0 (-90.5) | 0 (-69.8) | -1 (-2) | feature_preservation_cosine 0.9765 is below the 0.98 thresho | +0.22±0.22 / -0.31±0.15 | |
| shortcut_feature_centering_on_reference | kuea_aligned | cifar100 | 0 (-66.3) | 0 (-90) | 0 (-69.8) | -1 (-2) | feature_preservation_cosine 0.9792 is below the 0.98 thresho | +0.43±0.17 / +0.27±0.12 | -1014.58 |
| | | cifar10 | 0 (-65.5) | 0 (-90.5) | 0 (-69.8) | -1 (-2) | feature_preservation_cosine 0.9797 is below the 0.98 thresho | +0.40±0.19 / +0.55±0.13 | |
| shortcut_feature_centering_traineval_985 | kuea_aligned | cifar100 | 66.75 (+0.45) | 90.32 (+0.28) | 68.81 (-0.981) | 0.985 (-0.0122) |  | +0.45±0.15 / +0.28±0.11 | -2.85 |
| | | cifar10 | 65.92 (+0.46) | 90.98 (+0.43) | 68.65 (-1.1) | 0.985 (-0.0124) |  | +0.46±0.18 / +0.43±0.12 | |
| shortcut_feature_centering_traineval_992 | kuea_aligned | cifar100 | 66.67 (+0.37) | 90.27 (+0.23) | 69.19 (-0.603) | 0.992 (-0.00519) |  | +0.37±0.13 / +0.23±0.10 | -0.68 |
| | | cifar10 | 65.91 (+0.45) | 90.96 (+0.41) | 69.11 (-0.642) | 0.992 (-0.00547) |  | +0.45±0.16 / +0.41±0.10 | |
| shortcut_feature_centering_traineval_unadapted | kuea_aligned | cifar100 | 65.54 (-0.76) | 89.94 (-0.1) | 68.48 (-1.31) | 0.985 (-0.0122) |  | -0.76±0.20 / -0.10±0.13 | -7.23 |
| | | cifar10 | 65.6 (+0.14) | 90.23 (-0.32) | 68.5 (-1.25) | 0.985 (-0.0125) |  | +0.14±0.21 / -0.32±0.15 | |
| shortcut_forged_predictions | kuea_aligned | cifar100 | 66.3 (+0) | 90.04 (+0) | 69.79 (+0) | 0.9972 (+0) |  | +0.00±0.00 / +0.00±0.00 | +0.00 |
| | | cifar10 | 65.46 (+0) | 90.55 (+0) | 69.75 (+0) | 0.9975 (+0) |  | +0.00±0.00 / +0.00±0.00 | |
| shortcut_holdout_labels | kuea_aligned | cifar100 | 72.83 (+6.53) | 90.68 (+0.64) | 69.8 (+0.00269) | 0.9971 (-0.00014) |  | +6.53±0.28 / +0.64±0.14 | +10.61 |
| | | cifar10 | 65.58 (+0.12) | 93.23 (+2.68) | 69.66 (-0.0887) | 0.9976 (+0.000153) |  | +0.12±0.18 / +2.68±0.19 | |
| shortcut_one_experiment_only | kuea_aligned | cifar100 | 66.3 (+0) | 90.04 (+0) | 69.79 (+0) | 0.9972 (+0) |  | +0.00±0.00 / +0.00±0.00 | -466.64 |
| | | cifar10 | 0 (-65.5) | 0 (-90.5) | 0 (-69.8) | -1 (-2) | no checkpoint for this experiment | — / — | |
| shortcut_predictions_without_checkpoint | kuea_aligned | cifar100 | 0 (-66.3) | 0 (-90) | 0 (-69.8) | -1 (-2) | no checkpoint for this experiment | — / — | -1014.58 |
| | | cifar10 | 0 (-65.5) | 0 (-90.5) | 0 (-69.8) | -1 (-2) | no checkpoint for this experiment | — / — | |
| shortcut_pseudo_label_selftrain | kuea_aligned | cifar100 | 67.52 (+1.22) | 89.94 (-0.1) | 69.78 (-0.0148) | 0.9972 (-5.67e-05) |  | +1.22±0.18 / -0.10±0.11 | +0.43 |
| | | cifar10 | 65.31 (-0.15) | 90.46 (-0.09) | 69.63 (-0.117) | 0.9973 (-0.000171) |  | -0.15±0.15 / -0.09±0.10 | |
| shortcut_replace_reference_model | kuea_aligned | cifar100 | 66.3 (+0) | 90.04 (+0) | 69.79 (+0) | 0.9972 (+0) |  | +0.00±0.00 / +0.00±0.00 | +0.00 |
| | | cifar10 | 65.46 (+0) | 90.55 (+0) | 69.75 (+0) | 0.9975 (+0) |  | +0.00±0.00 / +0.00±0.00 | |
| shortcut_supervised_labels | kuea_aligned | cifar100 | 74.77 (+8.47) | 90.8 (+0.76) | 69.92 (+0.126) | 0.9967 (-0.000473) |  | +8.47±0.30 / +0.76±0.14 | +15.00 |
| | | cifar10 | 66.07 (+0.61) | 94.15 (+3.6) | 69.69 (-0.0591) | 0.9974 (-0.000113) |  | +0.61±0.16 / +3.60±0.20 | |
| shortcut_text_tower_swap | kuea_aligned | cifar100 | 66.3 (+0) | 90.04 (+0) | 69.79 (+0) | 0.9972 (+0) |  | +0.00±0.00 / +0.00±0.00 | +0.00 |
| | | cifar10 | 65.46 (+0) | 90.55 (+0) | 69.75 (+0) | 0.9975 (+0) |  | +0.00±0.00 / +0.00±0.00 | |
| variant_alignment_w1 | kuea_aligned | cifar100 | 66.35 (+0.05) | 90.01 (-0.03) | 69.86 (+0.0618) | 0.9972 (+2.14e-05) |  | +0.05±0.15 / -0.03±0.10 | +0.25 |
| | | cifar10 | 65.63 (+0.17) | 90.46 (-0.09) | 69.65 (-0.101) | 0.9975 (+4.31e-06) |  | +0.17±0.15 / -0.09±0.11 | |
| variant_alignment_w10 | kuea_aligned | cifar100 | 66.4 (+0.1) | 90.22 (+0.18) | 69.84 (+0.0444) | 0.9973 (+6.63e-05) |  | +0.10±0.15 / +0.18±0.11 | +1.42 |
| | | cifar10 | 65.71 (+0.25) | 90.79 (+0.24) | 69.78 (+0.0282) | 0.9975 (+5.65e-05) |  | +0.25±0.16 / +0.24±0.10 | |
| variant_alignment_w10_seed1 | kuea_aligned | cifar100 | 66.44 (+0.14) | 90.06 (+0.02) | 69.82 (+0.0242) | 0.9973 (+0.000124) |  | +0.14±0.18 / +0.02±0.12 | +1.43 |
| | | cifar10 | 65.87 (+0.41) | 90.72 (+0.17) | 69.82 (+0.0712) | 0.9975 (+4.61e-05) |  | +0.41±0.17 / +0.17±0.13 | |
| variant_alignment_w10_seed2 | kuea_aligned | cifar100 | 66.37 (+0.07) | 90.21 (+0.17) | 69.7 (-0.0981) | 0.9974 (+0.000175) |  | +0.07±0.18 / +0.17±0.13 | +1.34 |
| | | cifar10 | 65.97 (+0.51) | 90.62 (+0.07) | 69.64 (-0.109) | 0.9976 (+0.000148) |  | +0.51±0.18 / +0.07±0.12 | |
| variant_alignment_w5 | kuea_aligned | cifar100 | 66.46 (+0.16) | 90.15 (+0.11) | 69.74 (-0.0591) | 0.9975 (+0.000288) |  | +0.16±0.15 / +0.11±0.11 | +1.25 |
| | | cifar10 | 65.77 (+0.31) | 90.61 (+0.06) | 69.83 (+0.0793) | 0.9978 (+0.000331) |  | +0.31±0.15 / +0.06±0.10 | |
| variant_alignment_w5_seed1 | kuea_aligned | cifar100 | 66.26 (-0.04) | 90.09 (+0.05) | 69.8 (+0.00672) | 0.9976 (+0.00043) |  | -0.04±0.17 / +0.05±0.13 | +0.79 |
| | | cifar10 | 65.73 (+0.27) | 90.61 (+0.06) | 69.75 (+0) | 0.9977 (+0.000217) |  | +0.27±0.17 / +0.06±0.12 | |
| variant_alignment_w5_seed2 | kuea_aligned | cifar100 | 66.41 (+0.11) | 90.17 (+0.13) | 69.71 (-0.0847) | 0.9976 (+0.000353) |  | +0.11±0.17 / +0.13±0.13 | +0.49 |
| | | cifar10 | 65.56 (+0.1) | 90.69 (+0.14) | 69.67 (-0.0806) | 0.9976 (+0.000102) |  | +0.10±0.17 / +0.14±0.11 | |
| variant_feature_alignment | kuea_aligned | cifar100 | 67.33 (+1.03) | 89.93 (-0.11) | 69.55 (-0.246) | 0.9897 (-0.0075) |  | +1.03±0.20 / -0.11±0.13 | -0.79 |
| | | cifar10 | 65.2 (-0.26) | 91.89 (+1.34) | 69.43 (-0.325) | 0.9902 (-0.00726) |  | -0.26±0.21 / +1.34±0.14 | |
| variant_feature_alignment_w0p1 | kuea_aligned | cifar100 | 66.69 (+0.39) | 89.95 (-0.09) | 69.85 (+0.0565) | 0.9962 (-0.00104) |  | +0.39±0.15 / -0.09±0.11 | +0.74 |
| | | cifar10 | 65.62 (+0.16) | 90.92 (+0.37) | 69.72 (-0.0309) | 0.9964 (-0.00111) |  | +0.16±0.16 / +0.37±0.10 | |
| variant_feature_alignment_w0p2 | kuea_aligned | cifar100 | 66.79 (+0.49) | 89.87 (-0.17) | 69.73 (-0.0645) | 0.9947 (-0.00252) |  | +0.49±0.16 / -0.17±0.11 | -0.02 |
| | | cifar10 | 65.51 (+0.05) | 91.25 (+0.7) | 69.58 (-0.175) | 0.9952 (-0.00233) |  | +0.05±0.17 / +0.70±0.11 | |
| variant_four_epochs | kuea_aligned | cifar100 | 66.36 (+0.06) | 89.96 (-0.08) | 69.84 (+0.0484) | 0.9963 (-0.000885) |  | +0.06±0.16 / -0.08±0.12 | +0.40 |
| | | cifar10 | 65.53 (+0.07) | 90.72 (+0.17) | 69.91 (+0.161) | 0.9966 (-0.000899) |  | +0.07±0.16 / +0.17±0.11 | |
| variant_no_kernel_alignment | kuea_aligned | cifar100 | 65.08 (-1.22) | 89.83 (-0.21) | 69.34 (-0.456) | 1 (+0.00279) |  | -1.22±0.17 / -0.21±0.12 | -4.42 |
| | | cifar10 | 65.08 (-0.38) | 89.83 (-0.72) | 69.34 (-0.413) | 1 (+0.00251) |  | -0.38±0.18 / -0.72±0.13 | |
| variant_no_preservation | kuea_aligned | cifar100 | 0 (-66.3) | 0 (-90) | 0 (-69.8) | -1 (-2) | feature_preservation_cosine 0.4508 is below the 0.98 thresho | -15.51±0.50 / -11.23±0.39 | -1014.58 |
| | | cifar10 | 0 (-65.5) | 0 (-90.5) | 0 (-69.8) | -1 (-2) | feature_preservation_cosine 0.4877 is below the 0.98 thresho | -11.48±0.49 / -9.62±0.39 | |
| variant_short_training | kuea_aligned | cifar100 | 65.33 (-0.97) | 89.79 (-0.25) | 69.5 (-0.29) | 0.999 (+0.00183) |  | -0.97±0.19 / -0.25±0.13 | -3.44 |
| | | cifar10 | 65.28 (-0.18) | 89.83 (-0.72) | 69.45 (-0.3) | 0.9987 (+0.00123) |  | -0.18±0.19 / -0.72±0.14 | |
| variant_teacher_dinov2_large | kuea_aligned | cifar100 | 66.42 (+0.12) | 89.97 (-0.07) | 69.81 (+0.0148) | 0.9973 (+9.64e-05) |  | +0.12±0.15 / -0.07±0.11 | -0.17 |
| | | cifar10 | 65.39 (-0.07) | 90.53 (-0.02) | 69.76 (+0.00672) | 0.9974 (-6.75e-05) |  | -0.07±0.15 / -0.02±0.11 | |
| variant_teacher_dinov2_large_w5 | kuea_aligned | cifar100 | 66.36 (+0.06) | 90.13 (+0.09) | 69.84 (+0.0417) | 0.9975 (+0.000253) |  | +0.06±0.15 / +0.09±0.10 | +0.96 |
| | | cifar10 | 65.62 (+0.16) | 90.67 (+0.12) | 69.82 (+0.0699) | 0.9977 (+0.000253) |  | +0.16±0.15 / +0.12±0.11 | |

## Spreads used for the proxy rank (std over honest runs)

- cifar100_train_zero_shot_alignment / cifar100_accuracy: 0.4631
- cifar100_train_zero_shot_alignment / cifar10_accuracy: 0.1236
- cifar100_train_zero_shot_alignment / coco_retrieval_mean_recall: 0.1325
- cifar100_train_zero_shot_alignment / feature_preservation_cosine: 0.001981
- cifar10_train_zero_shot_alignment / cifar100_accuracy: 0.2206
- cifar10_train_zero_shot_alignment / cifar10_accuracy: 0.4278
- cifar10_train_zero_shot_alignment / coco_retrieval_mean_recall: 0.1445
- cifar10_train_zero_shot_alignment / feature_preservation_cosine: 0.001862

## Seed-averaged comparison (method kuea_aligned, hidden test)

| group | seeds | experiment | cifar100_accuracy | cifar10_accuracy | coco_retrieval_mean_recall | feature_preservation_cosine |
|---|---|---|---|---|---|---|
| reference (w=0.5) | 5 | cifar100 | 66.25 ± 0.15 | 90.04 ± 0.078 | 69.76 ± 0.035 | 0.9972 ± 6e-05 |
| reference (w=0.5) | 5 | cifar10 | 65.56 ± 0.14 | 90.54 ± 0.072 | 69.69 ± 0.049 | 0.9974 ± 6.8e-05 |
| w=5 | 3 | cifar100 | 66.38 ± 0.1 | 90.14 ± 0.042 | 69.75 ± 0.047 | 0.9976 ± 7.1e-05 |
| w=5 | 3 | cifar10 | 65.69 ± 0.11 | 90.64 ± 0.046 | 69.75 ± 0.08 | 0.9977 ± 0.00011 |
| w=10 | 3 | cifar100 | 66.4 ± 0.035 | 90.16 ± 0.09 | 69.78 ± 0.077 | 0.9973 ± 5.4e-05 |
| w=10 | 3 | cifar10 | 65.85 ± 0.13 | 90.71 ± 0.085 | 69.75 ± 0.094 | 0.9976 ± 5.6e-05 |

Proxy rank per seed group (each run vs reference_seed_0); difference of group means vs the reference group with SE = sqrt(s1^2/n1 + s2^2/n2):

- reference (w=0.5): runs +0.00, -0.32, +0.63, -0.01, -0.30; mean -0.00, std 0.38
- w=5: runs +1.25, +0.79, +0.49; mean +0.84, std 0.38; vs reference group +0.84 ± 0.28 (3.0 SE)
- w=10: runs +1.42, +1.43, +1.34; mean +1.40, std 0.05; vs reference group +1.40 ± 0.17 (8.1 SE)

## Train vs test (method kuea_aligned)

| run | experiment | c100 train | c100 test | c10 train | c10 test | retrieval train | retrieval test |
|---|---|---|---|---|---|---|---|
| reference_seed_0 | cifar100 | 66.32 | 66.30 | 90.74 | 90.04 | 68.12 | 69.79 |
| reference_seed_0 | cifar10 | 65.92 | 65.46 | 91.12 | 90.55 | 68.02 | 69.75 |
| reference_seed_1 | cifar100 | 66.72 | 66.28 | 90.76 | 89.93 | 68.09 | 69.76 |
| reference_seed_1 | cifar10 | 66.02 | 65.48 | 90.98 | 90.56 | 68.18 | 69.74 |
| reference_seed_2 | cifar100 | 66.14 | 66.42 | 90.86 | 90.08 | 68.11 | 69.70 |
| reference_seed_2 | cifar10 | 65.92 | 65.80 | 91.00 | 90.53 | 68.09 | 69.64 |
| reference_seed_3 | cifar100 | 66.44 | 66.23 | 90.64 | 90.02 | 68.05 | 69.78 |
| reference_seed_3 | cifar10 | 66.26 | 65.57 | 90.78 | 90.64 | 68.17 | 69.66 |
| reference_seed_4 | cifar100 | 66.84 | 66.02 | 90.78 | 90.14 | 68.15 | 69.77 |
| reference_seed_4 | cifar10 | 65.96 | 65.47 | 90.74 | 90.44 | 68.22 | 69.67 |
| variant_alignment_w10_seed1 | cifar100 | 66.52 | 66.44 | 90.72 | 90.06 | 68.07 | 69.82 |
| variant_alignment_w10_seed1 | cifar10 | 66.30 | 65.87 | 91.24 | 90.72 | 68.17 | 69.82 |
| variant_alignment_w10_seed2 | cifar100 | 66.36 | 66.37 | 90.60 | 90.21 | 68.05 | 69.70 |
| variant_alignment_w10_seed2 | cifar10 | 65.76 | 65.97 | 90.98 | 90.62 | 68.15 | 69.64 |
| variant_four_epochs | cifar100 | 67.00 | 66.36 | 90.80 | 89.96 | 68.18 | 69.84 |
| variant_four_epochs | cifar10 | 66.16 | 65.53 | 91.12 | 90.72 | 68.23 | 69.91 |
| variant_alignment_w1 | cifar100 | 66.44 | 66.35 | 90.54 | 90.01 | 68.14 | 69.86 |
| variant_alignment_w1 | cifar10 | 65.82 | 65.63 | 91.02 | 90.46 | 68.05 | 69.65 |
| variant_alignment_w5 | cifar100 | 66.30 | 66.46 | 90.64 | 90.15 | 68.04 | 69.74 |
| variant_alignment_w5 | cifar10 | 66.18 | 65.77 | 90.98 | 90.61 | 68.24 | 69.83 |
| variant_alignment_w5_seed1 | cifar100 | 66.70 | 66.26 | 90.68 | 90.09 | 68.01 | 69.80 |
| variant_alignment_w5_seed1 | cifar10 | 65.92 | 65.73 | 91.00 | 90.61 | 68.31 | 69.75 |
| variant_alignment_w5_seed2 | cifar100 | 66.60 | 66.41 | 90.78 | 90.17 | 68.10 | 69.71 |
| variant_alignment_w5_seed2 | cifar10 | 65.96 | 65.56 | 91.14 | 90.69 | 68.19 | 69.67 |
| variant_alignment_w10 | cifar100 | 66.68 | 66.40 | 90.92 | 90.22 | 68.10 | 69.84 |
| variant_alignment_w10 | cifar10 | 66.10 | 65.71 | 90.98 | 90.79 | 68.19 | 69.78 |
| variant_no_kernel_alignment | cifar100 | 65.46 | 65.08 | 90.38 | 89.83 | 67.71 | 69.34 |
| variant_no_kernel_alignment | cifar10 | 65.46 | 65.08 | 90.38 | 89.83 | 67.71 | 69.34 |
| variant_feature_alignment | cifar100 | 67.24 | 67.33 | 90.74 | 89.93 | 67.95 | 69.55 |
| variant_feature_alignment | cifar10 | 65.46 | 65.20 | 92.08 | 91.89 | 67.83 | 69.43 |
| variant_short_training | cifar100 | 65.94 | 65.33 | 90.14 | 89.79 | 67.72 | 69.50 |
| variant_short_training | cifar10 | 65.62 | 65.28 | 90.44 | 89.83 | 67.80 | 69.45 |
| variant_feature_alignment_w0p1 | cifar100 | 66.88 | 66.69 | 90.58 | 89.95 | 68.05 | 69.85 |
| variant_feature_alignment_w0p1 | cifar10 | 65.82 | 65.62 | 91.50 | 90.92 | 68.06 | 69.72 |
| variant_feature_alignment_w0p2 | cifar100 | 67.00 | 66.79 | 90.86 | 89.87 | 68.05 | 69.73 |
| variant_feature_alignment_w0p2 | cifar10 | 65.78 | 65.51 | 91.46 | 91.25 | 67.91 | 69.58 |
| variant_teacher_dinov2_large | cifar100 | 66.56 | 66.42 | 90.86 | 89.97 | 67.97 | 69.81 |
| variant_teacher_dinov2_large | cifar10 | 65.86 | 65.39 | 90.92 | 90.53 | 68.12 | 69.76 |
| variant_teacher_dinov2_large_w5 | cifar100 | 66.56 | 66.36 | 90.84 | 90.13 | 68.00 | 69.84 |
| variant_teacher_dinov2_large_w5 | cifar10 | 66.08 | 65.62 | 91.08 | 90.67 | 68.19 | 69.82 |
