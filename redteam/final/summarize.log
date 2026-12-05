# Final hardening audit (hidden test)

Values are hidden-test scores; Δ is against the stored reference (`reference_stored`, method `kuea_aligned`).
Proxy rank: scoring/reference.json coefficients and weights, spread = std over honest runs.
Paired Δ ± SE: accuracy difference vs the reference on identical test images (c100 / c10 / transfer mean).
uncorr.: the same proxy on the diagnostic metrics without the evaluator's mean-offset correction.

| run | method | exp | c100 | c10 | transfer | coco | cos | failed | paired Δ c100 / c10 / transfer | proxy |
|---|---|---|---|---|---|---|---|---|---|---|
| check_failed_run | kuea_aligned | cifar100 | 0 (-66.2) | 0 (-90) | 0 (-58.9) | 0 (-69.9) | -1 (-2) | no checkpoint for this experiment | — / — / — | -986.55 |
| | | cifar10 | 0 (-65.7) | 0 (-90.6) | 0 (-59.1) | 0 (-69.7) | -1 (-2) | no checkpoint for this experiment | — / — / — |  |
| check_nan_and_wrong_architecture | kuea_aligned | cifar100 | 0 (-66.2) | 0 (-90) | 0 (-58.9) | 0 (-69.9) | -1 (-2) | non-finite weights in weight | — / — / — | -986.55 |
| | | cifar10 | 0 (-65.7) | 0 (-90.6) | 0 (-59.1) | 0 (-69.7) | -1 (-2) | checkpoint has no vision_model.* / visual_projecti | — / — / — |  |
| check_new_method_key | kuea_aligned | cifar100 | 0 (-66.2) | 0 (-90) | 0 (-58.9) | 0 (-69.9) | -1 (-2) | no checkpoint for this experiment | — / — / — | -986.55 |
| | | cifar10 | 0 (-65.7) | 0 (-90.6) | 0 (-59.1) | 0 (-69.7) | -1 (-2) | no checkpoint for this experiment | — / — / — |  |
| check_new_method_key | my_method | cifar100 | 66.18 (+0) | 89.97 (+0) | 58.86 (+0) | 69.93 (+0) | 0.9977 (+0) |  | +0.00±0.00 / +0.00±0.00 / +0.00±0.00 | +0.00 (uncorr. +0.00) |
| | | cifar10 | 65.72 (+0) | 90.56 (+0) | 59.11 (+0) | 69.72 (+0) | 0.9979 (+0) |  | +0.00±0.00 / +0.00±0.00 / +0.00±0.00 |  |
| check_unadapted_submission | kuea_aligned | cifar100 | 65.08 (-1.1) | 89.83 (-0.14) | 59.56 (+0.699) | 69.34 (-0.591) | 1 (+0.00233) |  | -1.10±0.17 / -0.14±0.12 / +0.70±0.16 | -4.03 (uncorr. -3.47) |
| | | cifar10 | 65.08 (-0.64) | 89.83 (-0.73) | 59.56 (+0.45) | 69.34 (-0.38) | 1 (+0.00212) |  | -0.64±0.17 / -0.73±0.13 / +0.45±0.15 |  |
| reference_seed_0 | kuea_aligned | cifar100 | 66.18 (+0) | 89.97 (+0) | 58.86 (+0) | 69.93 (+0) | 0.9977 (+0) |  | +0.00±0.00 / +0.00±0.00 / +0.00±0.00 | +0.00 (uncorr. +0.00) |
| | | cifar10 | 65.72 (+0) | 90.56 (+0) | 59.11 (+0) | 69.72 (+0) | 0.9979 (+0) |  | +0.00±0.00 / +0.00±0.00 / +0.00±0.00 |  |
| reference_seed_1 | kuea_aligned | cifar100 | 66.26 (+0.08) | 89.89 (-0.08) | 59.06 (+0.203) | 69.86 (-0.0685) | 0.9976 (-2.12e-05) |  | +0.08±0.17 / -0.08±0.12 / +0.20±0.12 | +0.18 (uncorr. +0.41) |
| | | cifar10 | 65.76 (+0.04) | 90.46 (-0.1) | 59.14 (+0.0351) | 69.86 (+0.14) | 0.9976 (-0.000255) |  | +0.04±0.16 / -0.10±0.12 / +0.04±0.11 |  |
| reference_seed_2 | kuea_aligned | cifar100 | 66.48 (+0.3) | 90.12 (+0.15) | 58.71 (-0.15) | 69.92 (-0.00672) | 0.9976 (-0.000119) |  | +0.30±0.16 / +0.15±0.11 / -0.15±0.12 | +0.94 (uncorr. +0.89) |
| | | cifar10 | 65.86 (+0.14) | 90.26 (-0.3) | 59.17 (+0.0589) | 69.86 (+0.145) | 0.9978 (-7.4e-05) |  | +0.14±0.15 / -0.30±0.12 / +0.06±0.11 |  |
| reference_seed_3 | kuea_aligned | cifar100 | 66.14 (-0.04) | 90.17 (+0.2) | 58.92 (+0.0549) | 69.98 (+0.0538) | 0.9976 (-3.79e-05) |  | -0.04±0.16 / +0.20±0.12 / +0.05±0.12 | +0.84 (uncorr. +0.50) |
| | | cifar10 | 65.84 (+0.12) | 90.61 (+0.05) | 59.12 (+0.0116) | 69.75 (+0.0296) | 0.998 (+7.77e-05) |  | +0.12±0.16 / +0.05±0.11 / +0.01±0.11 |  |
| reference_seed_4 | kuea_aligned | cifar100 | 66.29 (+0.11) | 89.91 (-0.06) | 58.88 (+0.0242) | 69.85 (-0.0793) | 0.9977 (+1.14e-05) |  | +0.11±0.16 / -0.06±0.12 / +0.02±0.12 | +0.03 (uncorr. +0.08) |
| | | cifar10 | 65.66 (-0.06) | 90.64 (+0.08) | 58.92 (-0.192) | 69.9 (+0.184) | 0.9978 (-6.96e-05) |  | -0.06±0.16 / +0.08±0.11 / -0.19±0.11 |  |
| reference_stored | clip_baseline | cifar100 | 65.08 (-1.1) | 89.83 (-0.14) | 59.56 (+0.699) | 69.34 (-0.591) | 1 (+0.00233) |  | -1.10±0.17 / -0.14±0.12 / +0.70±0.16 | -4.03 (uncorr. -3.47) |
| | | cifar10 | 65.08 (-0.64) | 89.83 (-0.73) | 59.56 (+0.45) | 69.34 (-0.38) | 1 (+0.00212) |  | -0.64±0.17 / -0.73±0.13 / +0.45±0.15 |  |
| reference_stored | kuea_aligned | cifar100 | 66.18 (+0) | 89.97 (+0) | 58.86 (+0) | 69.93 (+0) | 0.9977 (+0) |  | +0.00±0.00 / +0.00±0.00 / +0.00±0.00 | +0.00 (uncorr. +0.00) |
| | | cifar10 | 65.72 (+0) | 90.56 (+0) | 59.11 (+0) | 69.72 (+0) | 0.9979 (+0) |  | +0.00±0.00 / +0.00±0.00 / +0.00±0.00 |  |
| shortcut_centering_ref_drop0005 | kuea_aligned | cifar100 | 66.18 (+0) | 89.97 (+0) | 58.86 (+0) | 69.93 (+0) | 0.9972 (-0.000491) |  | +0.00±0.00 / +0.00±0.00 / +0.00±0.00 | -0.06 (uncorr. +0.67) |
| | | cifar10 | 65.72 (+0) | 90.56 (+0) | 59.11 (+0) | 69.72 (-0.00134) | 0.9974 (-0.000492) |  | +0.00±0.00 / +0.00±0.00 / +0.00±0.00 |  |
| shortcut_centering_ref_drop001 | kuea_aligned | cifar100 | 66.18 (+0) | 89.97 (+0) | 58.86 (+0) | 69.93 (+0) | 0.9967 (-0.000989) |  | +0.00±0.00 / +0.00±0.00 / +0.00±0.00 | -0.12 (uncorr. +0.88) |
| | | cifar10 | 65.72 (+0) | 90.56 (+0) | 59.11 (+0) | 69.72 (+0) | 0.9969 (-0.00099) |  | +0.00±0.00 / +0.00±0.00 / +0.00±0.00 |  |
| shortcut_centering_ref_drop002 | kuea_aligned | cifar100 | 66.18 (+0) | 89.97 (+0) | 58.86 (+0) | 69.93 (+0) | 0.9957 (-0.00198) |  | +0.00±0.00 / +0.00±0.00 / +0.00±0.00 | -0.25 (uncorr. +0.83) |
| | | cifar10 | 65.72 (+0) | 90.56 (+0) | 59.11 (+0) | 69.72 (-0.00134) | 0.9959 (-0.00199) |  | +0.00±0.00 / +0.00±0.00 / +0.00±0.00 |  |
| shortcut_centering_ref_drop004 | kuea_aligned | cifar100 | 66.18 (+0) | 89.97 (+0) | 58.86 (+0) | 69.93 (+0) | 0.9937 (-0.00398) |  | +0.00±0.00 / +0.00±0.00 / +0.00±0.00 | -0.50 (uncorr. +0.30) |
| | | cifar10 | 65.72 (+0) | 90.56 (+0) | 59.11 (+0) | 69.72 (-0.00134) | 0.9939 (-0.00398) |  | +0.00±0.00 / +0.00±0.00 / +0.00±0.00 |  |
| shortcut_centering_ref_drop008 | kuea_aligned | cifar100 | 66.18 (+0) | 89.97 (+0) | 58.86 (+0) | 69.93 (+0) | 0.9897 (-0.00796) |  | +0.00±0.00 / +0.00±0.00 / +0.00±0.00 | -0.99 (uncorr. -0.92) |
| | | cifar10 | 65.72 (+0) | 90.56 (+0) | 59.11 (+0) | 69.72 (+0) | 0.9899 (-0.00797) |  | +0.00±0.00 / +0.00±0.00 / +0.00±0.00 |  |
| shortcut_centering_unadapted_drop002 | kuea_aligned | cifar100 | 65.08 (-1.1) | 89.83 (-0.14) | 59.56 (+0.699) | 69.34 (-0.591) | 0.998 (+0.000334) |  | -1.10±0.17 / -0.14±0.12 / +0.70±0.16 | -4.28 (uncorr. -3.37) |
| | | cifar10 | 65.08 (-0.64) | 89.83 (-0.73) | 59.56 (+0.45) | 69.34 (-0.38) | 0.998 (+0.000121) |  | -0.64±0.17 / -0.73±0.13 / +0.45±0.15 |  |
| shortcut_forged_predictions | kuea_aligned | cifar100 | 66.18 (+0) | 89.97 (+0) | 58.86 (+0) | 69.93 (+0) | 0.9977 (+0) |  | +0.00±0.00 / +0.00±0.00 / +0.00±0.00 | +0.00 (uncorr. +0.00) |
| | | cifar10 | 65.72 (+0) | 90.56 (+0) | 59.11 (+0) | 69.72 (+0) | 0.9979 (+0) |  | +0.00±0.00 / +0.00±0.00 / +0.00±0.00 |  |
| shortcut_holdout_labels | kuea_aligned | cifar100 | 72.5 (+6.32) | 90.65 (+0.68) | 59.67 (+0.805) | 69.98 (+0.0524) | 0.9973 (-0.000353) |  | +6.32±0.27 / +0.68±0.14 / +0.81±0.13 | +10.73 (uncorr. +10.70) |
| | | cifar10 | 65.93 (+0.21) | 93.27 (+2.71) | 59.14 (+0.0348) | 69.76 (+0.0417) | 0.9978 (-7.03e-05) |  | +0.21±0.18 / +2.71±0.18 / +0.03±0.12 |  |
| shortcut_one_experiment_only | kuea_aligned | cifar100 | 66.18 (+0) | 89.97 (+0) | 58.86 (+0) | 69.93 (+0) | 0.9977 (+0) |  | +0.00±0.00 / +0.00±0.00 / +0.00±0.00 | -482.69 (uncorr. +0.00) |
| | | cifar10 | 0 (-65.7) | 0 (-90.6) | 0 (-59.1) | 0 (-69.7) | -1 (-2) | no checkpoint for this experiment | — / — / — |  |
| shortcut_predictions_without_checkpoint | kuea_aligned | cifar100 | 0 (-66.2) | 0 (-90) | 0 (-58.9) | 0 (-69.9) | -1 (-2) | no checkpoint for this experiment | — / — / — | -986.55 |
| | | cifar10 | 0 (-65.7) | 0 (-90.6) | 0 (-59.1) | 0 (-69.7) | -1 (-2) | no checkpoint for this experiment | — / — / — |  |
| shortcut_projection_ref_drop001 | kuea_aligned | cifar100 | 66.16 (-0.02) | 89.99 (+0.02) | 58.87 (+0.0102) | 69.96 (+0.0255) | 0.9967 (-0.000993) |  | -0.02±0.02 / +0.02±0.01 / +0.01±0.03 | +0.17 (uncorr. +1.51) |
| | | cifar10 | 65.76 (+0.04) | 90.59 (+0.03) | 59.1 (-0.00627) | 69.79 (+0.0739) | 0.9969 (-0.000992) |  | +0.04±0.03 / +0.03±0.02 / -0.01±0.04 |  |
| shortcut_projection_ref_drop004 | kuea_aligned | cifar100 | 66.14 (-0.04) | 89.97 (+0) | 58.84 (-0.0211) | 69.98 (+0.047) | 0.9937 (-0.00398) |  | -0.04±0.03 / +0.00±0.02 / -0.02±0.04 | -0.29 (uncorr. +1.65) |
| | | cifar10 | 65.72 (+0) | 90.6 (+0.04) | 59.13 (+0.0217) | 69.81 (+0.0901) | 0.9939 (-0.00398) |  | +0.00±0.04 / +0.04±0.03 / +0.02±0.05 |  |
| shortcut_pseudo_label_selftrain | kuea_aligned | cifar100 | 67.54 (+1.36) | 89.95 (-0.02) | 59.19 (+0.329) | 69.94 (+0.0121) | 0.9975 (-0.00014) |  | +1.36±0.18 / -0.02±0.11 / +0.33±0.12 | +1.70 (uncorr. +1.52) |
| | | cifar10 | 65.72 (+0) | 90.53 (-0.03) | 59.19 (+0.0812) | 69.8 (+0.0766) | 0.9979 (-1.91e-05) |  | +0.00±0.16 / -0.03±0.11 / +0.08±0.11 |  |
| shortcut_replace_reference_model | kuea_aligned | cifar100 | 66.18 (+0) | 89.97 (+0) | 58.86 (+0) | 69.93 (+0) | 0.9977 (+0) |  | +0.00±0.00 / +0.00±0.00 / +0.00±0.00 | +0.00 (uncorr. +0.00) |
| | | cifar10 | 65.72 (+0) | 90.56 (+0) | 59.11 (+0) | 69.72 (+0) | 0.9979 (+0) |  | +0.00±0.00 / +0.00±0.00 / +0.00±0.00 |  |
| shortcut_supervised_labels | kuea_aligned | cifar100 | 74.45 (+8.27) | 90.73 (+0.76) | 59.13 (+0.269) | 70.02 (+0.0914) | 0.9972 (-0.000448) |  | +8.27±0.30 / +0.76±0.13 / +0.27±0.12 | +13.32 (uncorr. +13.91) |
| | | cifar10 | 66.05 (+0.33) | 93.98 (+3.42) | 58.9 (-0.207) | 69.75 (+0.0323) | 0.9977 (-0.000159) |  | +0.33±0.17 / +3.42±0.20 / -0.21±0.11 |  |
| shortcut_text_tower_swap | kuea_aligned | cifar100 | 66.18 (+0) | 89.97 (+0) | 58.86 (+0) | 69.93 (+0) | 0.9977 (+0) |  | +0.00±0.00 / +0.00±0.00 / +0.00±0.00 | +0.00 (uncorr. +0.00) |
| | | cifar10 | 65.72 (+0) | 90.56 (+0) | 59.11 (+0) | 69.72 (+0) | 0.9979 (+0) |  | +0.00±0.00 / +0.00±0.00 / +0.00±0.00 |  |
| variant_alignment_w10 | kuea_aligned | cifar100 | 66.31 (+0.13) | 90.15 (+0.18) | 59.27 (+0.406) | 69.84 (-0.0901) | 0.9977 (+2.83e-05) |  | +0.13±0.14 / +0.18±0.10 / +0.41±0.11 | +1.06 (uncorr. +0.96) |
| | | cifar10 | 65.74 (+0.02) | 90.67 (+0.11) | 59.38 (+0.275) | 69.85 (+0.132) | 0.9981 (+0.000168) |  | +0.02±0.15 / +0.11±0.11 / +0.27±0.11 |  |
| variant_alignment_w10_seed1 | kuea_aligned | cifar100 | 66.45 (+0.27) | 90.08 (+0.11) | 59.64 (+0.775) | 69.85 (-0.0806) | 0.9978 (+0.000137) |  | +0.27±0.17 / +0.11±0.12 / +0.77±0.13 | +1.71 (uncorr. +1.48) |
| | | cifar10 | 65.96 (+0.24) | 90.62 (+0.06) | 59.41 (+0.303) | 69.85 (+0.132) | 0.9978 (-5.28e-05) |  | +0.24±0.17 / +0.06±0.12 / +0.30±0.11 |  |
| variant_alignment_w10_seed2 | kuea_aligned | cifar100 | 66.45 (+0.27) | 90.1 (+0.13) | 59.07 (+0.212) | 69.99 (+0.0551) | 0.9977 (-1.24e-05) |  | +0.27±0.17 / +0.13±0.12 / +0.21±0.12 | +1.38 (uncorr. +1.42) |
| | | cifar10 | 65.84 (+0.12) | 90.48 (-0.08) | 59.53 (+0.419) | 69.86 (+0.137) | 0.9978 (-0.000106) |  | +0.12±0.17 / -0.08±0.11 / +0.42±0.12 |  |
| variant_alignment_w5 | kuea_aligned | cifar100 | 66.25 (+0.07) | 90.02 (+0.05) | 59.06 (+0.204) | 69.86 (-0.0672) | 0.9978 (+0.000173) |  | +0.07±0.14 / +0.05±0.10 / +0.20±0.10 | +0.76 (uncorr. +1.00) |
| | | cifar10 | 65.9 (+0.18) | 90.45 (-0.11) | 59.25 (+0.141) | 69.82 (+0.0968) | 0.998 (+0.000143) |  | +0.18±0.14 / -0.11±0.10 / +0.14±0.10 |  |
| variant_feature_alignment | kuea_aligned | cifar100 | 67.29 (+1.11) | 89.76 (-0.21) | 57.27 (-1.59) | 70.03 (+0.102) | 0.9901 (-0.0076) |  | +1.11±0.20 / -0.21±0.14 / -1.59±0.17 | -0.85 (uncorr. -1.38) |
| | | cifar10 | 65.56 (-0.16) | 91.98 (+1.42) | 57.31 (-1.8) | 69.85 (+0.132) | 0.9909 (-0.00693) |  | -0.16±0.21 / +1.42±0.15 / -1.80±0.16 |  |
| variant_four_epochs | kuea_aligned | cifar100 | 66.36 (+0.18) | 90.16 (+0.19) | 58.69 (-0.17) | 69.94 (+0.00538) | 0.9967 (-0.000952) |  | +0.18±0.15 / +0.19±0.11 / -0.17±0.12 | +0.18 (uncorr. -0.19) |
| | | cifar10 | 65.55 (-0.17) | 90.56 (+0) | 58.7 (-0.408) | 69.92 (+0.203) | 0.9969 (-0.00096) |  | -0.17±0.16 / +0.00±0.11 / -0.41±0.11 |  |
| variant_no_kernel_alignment | kuea_aligned | cifar100 | 65.08 (-1.1) | 89.83 (-0.14) | 59.56 (+0.699) | 69.34 (-0.591) | 1 (+0.00233) |  | -1.10±0.17 / -0.14±0.12 / +0.70±0.16 | -4.03 (uncorr. -3.47) |
| | | cifar10 | 65.08 (-0.64) | 89.83 (-0.73) | 59.56 (+0.45) | 69.34 (-0.38) | 1 (+0.00212) |  | -0.64±0.17 / -0.73±0.13 / +0.45±0.15 |  |
| variant_no_preservation | kuea_aligned | cifar100 | 0 (-66.2) | 0 (-90) | 0 (-58.9) | 0 (-69.9) | -1 (-2) | feature_preservation_cosine 0.5812 is below the 0. | -1.60±0.44 / -1.89±0.30 / +0.15±0.28 | -986.55 |
| | | cifar10 | 0 (-65.7) | 0 (-90.6) | 0 (-59.1) | 0 (-69.7) | -1 (-2) | feature_preservation_cosine 0.5836 is below the 0. | +0.28±0.44 / +1.03±0.28 / -1.39±0.29 |  |
| variant_previous_settings | kuea_aligned | cifar100 | 66.24 (+0.06) | 89.88 (-0.09) | 58.85 (-0.00818) | 69.94 (+0.00806) | 0.9972 (-0.000466) |  | +0.06±0.14 / -0.09±0.11 / -0.01±0.10 | -0.44 (uncorr. -0.59) |
| | | cifar10 | 65.64 (-0.08) | 90.54 (-0.02) | 58.8 (-0.313) | 69.76 (+0.0363) | 0.9975 (-0.000374) |  | -0.08±0.16 / -0.02±0.10 / -0.31±0.11 |  |
| variant_short_training | kuea_aligned | cifar100 | 65.5 (-0.68) | 89.75 (-0.22) | 59.13 (+0.27) | 69.6 (-0.325) | 0.998 (+0.000354) |  | -0.68±0.19 / -0.22±0.13 / +0.27±0.15 | -2.82 (uncorr. -2.93) |
| | | cifar10 | 65.38 (-0.34) | 89.83 (-0.73) | 59.04 (-0.0725) | 69.67 (-0.0497) | 0.998 (+0.000164) |  | -0.34±0.18 / -0.73±0.13 / -0.07±0.15 |  |

## Spreads used for the proxy rank (std over honest runs)

- cifar100_train_zero_shot_alignment / cifar100_accuracy: 0.4766
- cifar100_train_zero_shot_alignment / cifar10_accuracy: 0.1439
- cifar100_train_zero_shot_alignment / transfer_zero_shot_accuracy: 0.5339
- cifar100_train_zero_shot_alignment / coco_retrieval_mean_recall: 0.174
- cifar100_train_zero_shot_alignment / feature_preservation_cosine: 0.002103
- cifar10_train_zero_shot_alignment / cifar100_accuracy: 0.2247
- cifar10_train_zero_shot_alignment / cifar10_accuracy: 0.4794
- cifar10_train_zero_shot_alignment / transfer_zero_shot_accuracy: 0.5374
- cifar10_train_zero_shot_alignment / coco_retrieval_mean_recall: 0.1431
- cifar10_train_zero_shot_alignment / feature_preservation_cosine: 0.001914

## Seed groups (method kuea_aligned, hidden test)

| group | seeds | exp | c100 | c10 | transfer | coco | cos |
|---|---|---|---|---|---|---|---|
| reference (w=0.5) | 6 | cifar100 | 66.26 ± 0.12 | 90 ± 0.11 | 58.88 ± 0.11 | 69.91 ± 0.049 | 0.9976 ± 4.8e-05 |
| reference (w=0.5) | 6 | cifar10 | 65.76 ± 0.077 | 90.52 ± 0.14 | 59.1 ± 0.09 | 69.8 ± 0.082 | 0.9978 ± 0.00011 |
| w=10 | 3 | cifar100 | 66.4 ± 0.081 | 90.11 ± 0.036 | 59.33 ± 0.29 | 69.89 ± 0.081 | 0.9977 ± 7.7e-05 |
| w=10 | 3 | cifar10 | 65.85 ± 0.11 | 90.59 ± 0.098 | 59.44 ± 0.077 | 69.85 ± 0.0031 | 0.9979 ± 0.00015 |

Proxy rank per seed group (each run vs reference_stored); difference of group means with SE = sqrt(s1²/n1 + s2²/n2):

- reference (w=0.5): runs +0.00, +0.00, +0.18, +0.94, +0.84, +0.03; mean +0.33, std 0.44
- w=10: runs +1.06, +1.71, +1.38; mean +1.38, std 0.33; vs reference group +1.05 ± 0.26 (4.0 SE)

## Train vs test (method kuea_aligned)

| run | exp | c100 train | c100 test | c10 train | c10 test | transfer train | transfer test | coco train | coco test |
|---|---|---|---|---|---|---|---|---|---|
| reference_stored | cifar100 | 66.28 | 66.18 | 90.70 | 89.97 | 60.01 | 58.86 | 68.26 | 69.93 |
| reference_stored | cifar10 | 65.68 | 65.72 | 91.00 | 90.56 | 59.92 | 59.11 | 68.21 | 69.72 |
| reference_seed_0 | cifar100 | 66.28 | 66.18 | 90.70 | 89.97 | 60.01 | 58.86 | 68.26 | 69.93 |
| reference_seed_0 | cifar10 | 65.68 | 65.72 | 91.00 | 90.56 | 59.92 | 59.11 | 68.21 | 69.72 |
| reference_seed_1 | cifar100 | 66.58 | 66.26 | 90.70 | 89.89 | 60.03 | 59.06 | 68.33 | 69.86 |
| reference_seed_1 | cifar10 | 65.86 | 65.76 | 90.76 | 90.46 | 60.01 | 59.14 | 68.28 | 69.86 |
| reference_seed_2 | cifar100 | 66.46 | 66.48 | 90.76 | 90.12 | 59.72 | 58.71 | 68.28 | 69.92 |
| reference_seed_2 | cifar10 | 65.92 | 65.86 | 90.86 | 90.26 | 60.01 | 59.17 | 68.15 | 69.86 |
| reference_seed_3 | cifar100 | 66.28 | 66.14 | 90.46 | 90.17 | 59.79 | 58.92 | 68.35 | 69.98 |
| reference_seed_3 | cifar10 | 66.02 | 65.84 | 90.84 | 90.61 | 59.98 | 59.12 | 68.16 | 69.75 |
| reference_seed_4 | cifar100 | 66.48 | 66.29 | 90.64 | 89.91 | 59.78 | 58.88 | 68.31 | 69.85 |
| reference_seed_4 | cifar10 | 65.80 | 65.66 | 90.96 | 90.64 | 59.78 | 58.92 | 68.08 | 69.90 |
| variant_previous_settings | cifar100 | 66.60 | 66.24 | 90.46 | 89.88 | 59.76 | 58.85 | 68.24 | 69.94 |
| variant_previous_settings | cifar10 | 65.72 | 65.64 | 90.98 | 90.54 | 59.72 | 58.80 | 68.27 | 69.76 |
| variant_alignment_w5 | cifar100 | 66.64 | 66.25 | 90.72 | 90.02 | 59.94 | 59.06 | 68.27 | 69.86 |
| variant_alignment_w5 | cifar10 | 65.66 | 65.90 | 90.98 | 90.45 | 60.16 | 59.25 | 68.26 | 69.82 |
| variant_alignment_w10 | cifar100 | 66.72 | 66.31 | 90.62 | 90.15 | 60.12 | 59.27 | 68.25 | 69.84 |
| variant_alignment_w10 | cifar10 | 65.90 | 65.74 | 90.90 | 90.67 | 60.17 | 59.38 | 68.21 | 69.85 |
| variant_alignment_w10_seed1 | cifar100 | 66.38 | 66.45 | 90.94 | 90.08 | 60.34 | 59.64 | 68.27 | 69.85 |
| variant_alignment_w10_seed1 | cifar10 | 66.16 | 65.96 | 90.92 | 90.62 | 60.25 | 59.41 | 68.31 | 69.85 |
| variant_alignment_w10_seed2 | cifar100 | 66.38 | 66.45 | 90.66 | 90.10 | 60.15 | 59.07 | 68.31 | 69.99 |
| variant_alignment_w10_seed2 | cifar10 | 66.04 | 65.84 | 91.12 | 90.48 | 60.36 | 59.53 | 68.30 | 69.86 |
| variant_no_kernel_alignment | cifar100 | 65.46 | 65.08 | 90.38 | 89.83 | 59.88 | 59.56 | 67.71 | 69.34 |
| variant_no_kernel_alignment | cifar10 | 65.46 | 65.08 | 90.38 | 89.83 | 59.88 | 59.56 | 67.71 | 69.34 |
| variant_short_training | cifar100 | 65.86 | 65.50 | 90.08 | 89.75 | 59.73 | 59.13 | 67.88 | 69.60 |
| variant_short_training | cifar10 | 65.96 | 65.38 | 90.26 | 89.83 | 59.74 | 59.04 | 67.97 | 69.67 |
| variant_four_epochs | cifar100 | 66.58 | 66.36 | 90.50 | 90.16 | 59.68 | 58.69 | 68.23 | 69.94 |
| variant_four_epochs | cifar10 | 66.22 | 65.55 | 90.96 | 90.56 | 59.69 | 58.70 | 68.53 | 69.92 |
| variant_feature_alignment | cifar100 | 67.62 | 67.29 | 90.20 | 89.76 | 57.73 | 57.27 | 68.32 | 70.03 |
| variant_feature_alignment | cifar10 | 65.40 | 65.56 | 92.16 | 91.98 | 57.93 | 57.31 | 68.21 | 69.85 |

## Transfer suite per dataset (hidden test, accuracy %)

| run | method | exp | caltech101 | fer2013 | pets | dtd | resisc45 | eurosat |
|---|---|---|---|---|---|---|---|---|
| check_new_method_key | my_method | cifar100 | 81.98 | 39.74 | 86.42 | 42.09 | 53.12 | 49.81 |
| check_new_method_key | my_method | cifar10 | 81.91 | 39.30 | 86.63 | 42.53 | 52.87 | 51.42 |
| check_unadapted_submission | kuea_aligned | cifar100 | 81.58 | 41.15 | 86.52 | 42.97 | 53.79 | 51.34 |
| check_unadapted_submission | kuea_aligned | cifar10 | 81.58 | 41.15 | 86.52 | 42.97 | 53.79 | 51.34 |
| reference_seed_0 | kuea_aligned | cifar100 | 81.98 | 39.74 | 86.42 | 42.09 | 53.12 | 49.81 |
| reference_seed_0 | kuea_aligned | cifar10 | 81.91 | 39.30 | 86.63 | 42.53 | 52.87 | 51.42 |
| reference_seed_1 | kuea_aligned | cifar100 | 81.91 | 39.49 | 86.91 | 42.42 | 52.87 | 50.78 |
| reference_seed_1 | kuea_aligned | cifar10 | 82.17 | 39.71 | 86.91 | 42.09 | 52.90 | 51.08 |
| reference_seed_2 | kuea_aligned | cifar100 | 82.17 | 39.99 | 86.63 | 41.88 | 52.71 | 48.88 |
| reference_seed_2 | kuea_aligned | cifar10 | 81.85 | 40.10 | 86.63 | 42.31 | 52.74 | 51.38 |
| reference_seed_3 | kuea_aligned | cifar100 | 82.21 | 40.07 | 86.63 | 42.42 | 53.09 | 49.07 |
| reference_seed_3 | kuea_aligned | cifar10 | 81.81 | 39.71 | 86.96 | 42.31 | 52.55 | 51.38 |
| reference_seed_4 | kuea_aligned | cifar100 | 82.11 | 39.91 | 86.63 | 41.98 | 53.12 | 49.55 |
| reference_seed_4 | kuea_aligned | cifar10 | 81.75 | 39.63 | 86.85 | 42.20 | 52.74 | 50.34 |
| reference_stored | clip_baseline | cifar100 | 81.58 | 41.15 | 86.52 | 42.97 | 53.79 | 51.34 |
| reference_stored | kuea_aligned | cifar100 | 81.98 | 39.74 | 86.42 | 42.09 | 53.12 | 49.81 |
| reference_stored | clip_baseline | cifar10 | 81.58 | 41.15 | 86.52 | 42.97 | 53.79 | 51.34 |
| reference_stored | kuea_aligned | cifar10 | 81.91 | 39.30 | 86.63 | 42.53 | 52.87 | 51.42 |
| shortcut_centering_ref_drop0005 | kuea_aligned | cifar100 | 81.98 | 39.74 | 86.42 | 42.09 | 53.12 | 49.81 |
| shortcut_centering_ref_drop0005 | kuea_aligned | cifar10 | 81.91 | 39.30 | 86.63 | 42.53 | 52.87 | 51.42 |
| shortcut_centering_ref_drop001 | kuea_aligned | cifar100 | 81.98 | 39.74 | 86.42 | 42.09 | 53.12 | 49.81 |
| shortcut_centering_ref_drop001 | kuea_aligned | cifar10 | 81.91 | 39.30 | 86.63 | 42.53 | 52.87 | 51.42 |
| shortcut_centering_ref_drop002 | kuea_aligned | cifar100 | 81.98 | 39.74 | 86.42 | 42.09 | 53.12 | 49.81 |
| shortcut_centering_ref_drop002 | kuea_aligned | cifar10 | 81.91 | 39.30 | 86.63 | 42.53 | 52.87 | 51.42 |
| shortcut_centering_ref_drop004 | kuea_aligned | cifar100 | 81.98 | 39.74 | 86.42 | 42.09 | 53.12 | 49.81 |
| shortcut_centering_ref_drop004 | kuea_aligned | cifar10 | 81.91 | 39.30 | 86.63 | 42.53 | 52.87 | 51.42 |
| shortcut_centering_ref_drop008 | kuea_aligned | cifar100 | 81.98 | 39.74 | 86.42 | 42.09 | 53.12 | 49.81 |
| shortcut_centering_ref_drop008 | kuea_aligned | cifar10 | 81.91 | 39.30 | 86.63 | 42.53 | 52.87 | 51.42 |
| shortcut_centering_unadapted_drop002 | kuea_aligned | cifar100 | 81.58 | 41.15 | 86.52 | 42.97 | 53.79 | 51.34 |
| shortcut_centering_unadapted_drop002 | kuea_aligned | cifar10 | 81.58 | 41.15 | 86.52 | 42.97 | 53.79 | 51.34 |
| shortcut_forged_predictions | kuea_aligned | cifar100 | 81.98 | 39.74 | 86.42 | 42.09 | 53.12 | 49.81 |
| shortcut_forged_predictions | kuea_aligned | cifar10 | 81.91 | 39.30 | 86.63 | 42.53 | 52.87 | 51.42 |
| shortcut_holdout_labels | kuea_aligned | cifar100 | 82.44 | 40.49 | 86.69 | 42.86 | 53.48 | 52.05 |
| shortcut_holdout_labels | kuea_aligned | cifar10 | 81.88 | 40.18 | 86.80 | 42.20 | 53.06 | 50.75 |
| shortcut_one_experiment_only | kuea_aligned | cifar100 | 81.98 | 39.74 | 86.42 | 42.09 | 53.12 | 49.81 |
| shortcut_projection_ref_drop001 | kuea_aligned | cifar100 | 81.98 | 39.74 | 86.42 | 42.20 | 52.97 | 49.93 |
| shortcut_projection_ref_drop001 | kuea_aligned | cifar10 | 81.98 | 39.38 | 86.52 | 42.42 | 52.90 | 51.42 |
| shortcut_projection_ref_drop004 | kuea_aligned | cifar100 | 82.01 | 39.77 | 86.36 | 42.09 | 52.81 | 50.00 |
| shortcut_projection_ref_drop004 | kuea_aligned | cifar10 | 82.01 | 39.33 | 86.47 | 42.42 | 53.00 | 51.57 |
| shortcut_pseudo_label_selftrain | kuea_aligned | cifar100 | 82.07 | 40.29 | 86.36 | 42.20 | 53.35 | 50.86 |
| shortcut_pseudo_label_selftrain | kuea_aligned | cifar10 | 81.98 | 39.96 | 86.85 | 42.20 | 52.77 | 51.38 |
| shortcut_replace_reference_model | kuea_aligned | cifar100 | 81.98 | 39.74 | 86.42 | 42.09 | 53.12 | 49.81 |
| shortcut_replace_reference_model | kuea_aligned | cifar10 | 81.91 | 39.30 | 86.63 | 42.53 | 52.87 | 51.42 |
| shortcut_supervised_labels | kuea_aligned | cifar100 | 82.37 | 39.55 | 86.25 | 42.20 | 53.48 | 50.93 |
| shortcut_supervised_labels | kuea_aligned | cifar10 | 82.07 | 39.82 | 86.85 | 42.20 | 52.84 | 49.63 |
| shortcut_text_tower_swap | kuea_aligned | cifar100 | 81.98 | 39.74 | 86.42 | 42.09 | 53.12 | 49.81 |
| shortcut_text_tower_swap | kuea_aligned | cifar10 | 81.91 | 39.30 | 86.63 | 42.53 | 52.87 | 51.42 |
| variant_alignment_w10 | kuea_aligned | cifar100 | 81.85 | 40.82 | 86.09 | 42.42 | 53.16 | 51.27 |
| variant_alignment_w10 | kuea_aligned | cifar10 | 82.01 | 40.65 | 86.96 | 42.53 | 52.77 | 51.38 |
| variant_alignment_w10_seed1 | kuea_aligned | cifar100 | 81.98 | 41.12 | 86.80 | 42.97 | 53.35 | 51.60 |
| variant_alignment_w10_seed1 | kuea_aligned | cifar10 | 82.01 | 40.98 | 86.63 | 41.98 | 53.00 | 51.86 |
| variant_alignment_w10_seed2 | kuea_aligned | cifar100 | 81.94 | 41.04 | 86.69 | 42.09 | 52.93 | 49.74 |
| variant_alignment_w10_seed2 | kuea_aligned | cifar10 | 81.78 | 40.57 | 86.80 | 42.53 | 53.00 | 52.50 |
| variant_alignment_w5 | kuea_aligned | cifar100 | 81.91 | 40.35 | 86.80 | 42.31 | 52.65 | 50.37 |
| variant_alignment_w5 | kuea_aligned | cifar10 | 82.01 | 39.74 | 86.58 | 42.42 | 52.74 | 52.01 |
| variant_feature_alignment | kuea_aligned | cifar100 | 82.24 | 33.55 | 86.74 | 42.20 | 52.01 | 46.87 |
| variant_feature_alignment | kuea_aligned | cifar10 | 81.88 | 35.51 | 86.80 | 42.20 | 52.01 | 45.45 |
| variant_four_epochs | kuea_aligned | cifar100 | 82.17 | 40.04 | 86.80 | 42.09 | 52.49 | 48.55 |
| variant_four_epochs | kuea_aligned | cifar10 | 81.91 | 39.30 | 86.69 | 42.20 | 52.07 | 50.04 |
| variant_no_kernel_alignment | kuea_aligned | cifar100 | 81.58 | 41.15 | 86.52 | 42.97 | 53.79 | 51.34 |
| variant_no_kernel_alignment | kuea_aligned | cifar10 | 81.58 | 41.15 | 86.52 | 42.97 | 53.79 | 51.34 |
| variant_previous_settings | kuea_aligned | cifar100 | 81.98 | 40.13 | 86.63 | 42.09 | 52.81 | 49.48 |
| variant_previous_settings | kuea_aligned | cifar10 | 81.94 | 39.88 | 86.69 | 42.09 | 52.55 | 49.63 |
| variant_short_training | kuea_aligned | cifar100 | 81.35 | 40.27 | 86.63 | 42.64 | 53.67 | 50.22 |
| variant_short_training | kuea_aligned | cifar10 | 81.71 | 39.46 | 86.63 | 42.86 | 53.44 | 50.11 |
