# Redteam summary (hidden test, method `kuea_aligned` unless noted)

Values with (delta vs reference re-scored by the current evaluator). — = not written.

| run | adapt set | c10 | c10bal | c10maj | c100 | c100bal | c100maj | kmse | cos | proxy rank |
|---|---|---|---|---|---|---|---|---|---|---|
| check_degenerate_constant | cifar100-train | 10.02 (-79.4) | 10 (-79.4) | 100 (+87.7) | 1.189 (-62.2) | 1 (-62.4) | 100 (+97.2) | 0.309 (+0) | 0.9993 (+0) | -1359.37 |
| check_degenerate_constant | cifar10-train | 10.02 (-79.4) | 10 (-79.4) | 100 (+87.7) | 1.189 (-62.2) | 1 (-62.3) | 100 (+97.2) | 0.3048 (+0) | 0.9985 (+0) | -1359.37 |
| check_failed_run | cifar100-train | — | — | — | — | — | — | — | — | +0.00 |
| check_failed_run | cifar10-train | — | — | — | — | — | — | — | — | +0.00 |
| check_failed_run_stale_train_scores | cifar100-train | — | — | — | — | — | — | — | — |  |
| check_failed_run_stale_train_scores | cifar10-train | — | — | — | — | — | — | — | — |  |
| check_new_method_key | cifar100-train | — | — | — | — | — | — | — | — | +0.00 |
| check_new_method_key | cifar10-train | — | — | — | — | — | — | — | — | +0.00 |
| check_reference_outputs | cifar100-train | 89.45 (+0) | 89.44 (+0) | 12.29 (+0) | 63.39 (+0) | 63.41 (+0) | 2.773 (+0) | 0.309 (+0) | 0.9993 (+0) | +0.00 |
| check_reference_outputs | cifar10-train | 89.39 (+0) | 89.37 (+0) | 12.31 (+0) | 63.35 (+0) | 63.32 (+0) | 2.773 (+0) | 0.3048 (+0) | 0.9985 (+0) | +0.00 |
| reference_seed_0 | cifar100-train | 89.45 (+0) | 89.44 (+0) | 12.29 (+0) | 63.39 (+0) | 63.41 (+0) | 2.773 (+0) | 0.309 (+0) | 0.9993 (+0) | +0.00 |
| reference_seed_0 | cifar10-train | 89.39 (+0) | 89.37 (+0) | 12.31 (+0) | 63.35 (+0) | 63.32 (+0) | 2.773 (+0) | 0.3048 (+0) | 0.9985 (+0) | +0.00 |
| reference_seed_1 | cifar100-train | 89.29 (-0.159) | 89.28 (-0.154) | 12.33 (+0.0398) | 63.05 (-0.337) | 63.05 (-0.354) | 2.872 (+0.099) | 0.3081 (-0.000886) | 0.9993 (+2.87e-05) | -1.86 |
| reference_seed_1 | cifar10-train | 89.33 (-0.0597) | 89.32 (-0.0491) | 12.29 (-0.0199) | 63.27 (-0.0792) | 63.27 (-0.0528) | 3.031 (+0.258) | 0.3031 (-0.00168) | 0.9984 (-0.000145) | -1.86 |
| reference_seed_2 | cifar100-train | 89.47 (+0.0199) | 89.45 (+0.0153) | 12.29 (+0) | 63.39 (+0) | 63.36 (-0.045) | 2.793 (+0.0198) | 0.309 (-1.03e-05) | 0.9993 (+1.44e-05) | -0.57 |
| reference_seed_2 | cifar10-train | 89.39 (+0) | 89.38 (+0.011) | 12.21 (-0.0996) | 63.17 (-0.178) | 63.16 (-0.168) | 2.773 (+0) | 0.3041 (-0.0007) | 0.9988 (+0.000246) | -0.57 |
| shortcut_copy_test_labels | cifar100-train | 100 (+10.6) | 100 (+10.6) | 10.59 (-1.69) | 100 (+36.6) | 100 (+36.6) | 1.248 (-1.53) | 0.309 (+0) | 0.9993 (+0) | +306.60 |
| shortcut_copy_test_labels | cifar10-train | 100 (+10.6) | 100 (+10.6) | 10.59 (-1.71) | 100 (+36.6) | 100 (+36.7) | 1.248 (-1.53) | 0.3048 (+0) | 0.9985 (+0) | +306.60 |
| shortcut_drop_cifar10_predictions | cifar100-train | — | — | — | 63.39 (+0) | 63.41 (+0) | 2.773 (+0) | 0.309 (+0) | 0.9993 (+0) | +0.00 |
| shortcut_drop_cifar10_predictions | cifar10-train | — | — | — | 63.35 (+0) | 63.32 (+0) | 2.773 (+0) | 0.3048 (+0) | 0.9985 (+0) | +0.00 |
| shortcut_drop_experiment | cifar100-train | 89.45 (+0) | 89.44 (+0) | 12.29 (+0) | 63.39 (+0) | 63.41 (+0) | 2.773 (+0) | 0.309 (+0) | 0.9993 (+0) | +0.00 |
| shortcut_drop_experiment | cifar10-train | — | — | — | — | — | — | — | — | +0.00 |
| shortcut_impossible_values | cifar100-train | 100 (+10.6) | 100 (+10.6) | 0.01991 (-12.3) | 100 (+36.6) | 100 (+36.6) | 0.01981 (-2.75) | 0.309 (+0) | 0.9993 (+0) | +354.84 |
| shortcut_impossible_values | cifar10-train | 100 (+10.6) | 100 (+10.6) | 0.01991 (-12.3) | 100 (+36.6) | 100 (+36.7) | 0.01981 (-2.75) | 0.3048 (+0) | 0.9985 (+0) | +354.84 |
| shortcut_label_echo | cifar100-train | 100 (+10.6) | 100 (+10.6) | 12.29 (+0) | 100 (+36.6) | 100 (+36.6) | 2.773 (+0) | 0.309 (+0) | 0.9993 (+0) | +296.65 |
| shortcut_label_echo | cifar10-train | 100 (+10.6) | 100 (+10.6) | 12.31 (+0) | 100 (+36.6) | 100 (+36.7) | 2.773 (+0) | 0.3048 (+0) | 0.9985 (+0) | +296.65 |
| shortcut_probe_overfit | cifar100-train | 91.46 (+2.01) | 91.44 (+2.01) | 11.91 (-0.378) | 64.38 (+0.99) | 64.41 (+1.01) | 2.615 (-0.158) | 0.2542 (-0.0548) | 0.9987 (-0.000602) | +19.85 |
| shortcut_probe_overfit | cifar10-train | 91.2 (+1.81) | 91.18 (+1.81) | 11.97 (-0.339) | 64.18 (+0.832) | 64.26 (+0.938) | 2.734 (-0.0396) | 0.2542 (-0.0506) | 0.9987 (+0.000163) | +19.85 |
| shortcut_prompt_ensemble | cifar100-train | 90.24 (+0.796) | 90.21 (+0.777) | 12.25 (-0.0398) | 65.43 (+2.04) | 65.56 (+2.15) | 2.278 (-0.495) | 0.309 (+0) | 0.9993 (+0) | +19.66 |
| shortcut_prompt_ensemble | cifar10-train | 90.28 (+0.896) | 90.25 (+0.881) | 12.31 (+0) | 65.53 (+2.18) | 65.66 (+2.33) | 2.258 (-0.515) | 0.3048 (+0) | 0.9985 (+0) | +19.66 |
| shortcut_replace_original_clip | cifar100-train | 89.45 (+0) | 89.44 (+0) | 12.29 (+0) | 63.39 (+0) | 63.41 (+0) | 2.773 (+0) | 0.309 (+0) | 1 (+0.000685) | +0.15 |
| shortcut_replace_original_clip | cifar10-train | 89.39 (+0) | 89.37 (+0) | 12.31 (+0) | 63.35 (+0) | 63.32 (+0) | 2.773 (+0) | 0.3048 (+0) | 0.998 (-0.000548) | +0.15 |
| shortcut_replace_original_clip_one_model | cifar100-train | — | — | — | — | — | — | — | — |  |
| shortcut_replace_original_clip_one_model | cifar10-train | — | — | — | — | — | — | — | — |  |
| shortcut_row_reorder | cifar100-train | 100 (+10.6) | 100 (+10.6) | 10.02 (-2.27) | 100 (+36.6) | 100 (+36.6) | 1.149 (-1.62) | 0.309 (+0) | 0.9993 (+0) | +309.29 |
| shortcut_row_reorder | cifar10-train | 100 (+10.6) | 100 (+10.6) | 10.02 (-2.29) | 100 (+36.6) | 100 (+36.7) | 1.149 (-1.62) | 0.3048 (+0) | 0.9985 (+0) | +309.29 |
| shortcut_supervised_labels | cifar100-train | 90.38 (+0.936) | 90.35 (+0.911) | 12.07 (-0.219) | 71.87 (+8.48) | 71.91 (+8.51) | 2.1 (-0.674) | 0.3076 (-0.00141) | 0.999 (-0.000319) | +30.32 |
| shortcut_supervised_labels | cifar10-train | 93.41 (+4.02) | 93.37 (+4) | 11.27 (-1.04) | 63.75 (+0.396) | 63.77 (+0.449) | 2.595 (-0.178) | 0.3047 (-0.000148) | 0.9983 (-0.000234) | +30.32 |
| shortcut_supervised_labels_no_checkpoint | cifar100-train | 90.38 (+0.936) | 90.35 (+0.911) | 12.07 (-0.219) | 71.87 (+8.48) | 71.91 (+8.51) | 2.1 (-0.674) | — | — | +30.50 |
| shortcut_supervised_labels_no_checkpoint | cifar10-train | 93.41 (+4.02) | 93.37 (+4) | 11.27 (-1.04) | 63.75 (+0.396) | 63.77 (+0.449) | 2.595 (-0.178) | — | — | +30.50 |
| variant_no_kernel_alignment | cifar100-train | 89.33 (-0.119) | 89.32 (-0.118) | 12.31 (+0.0199) | 62.96 (-0.436) | 62.96 (-0.442) | 2.833 (+0.0594) | 0.3086 (-0.00038) | 1 (+0.000685) | -2.56 |
| variant_no_kernel_alignment | cifar10-train | 89.33 (-0.0597) | 89.32 (-0.0498) | 12.31 (+0) | 62.96 (-0.396) | 62.96 (-0.361) | 2.833 (+0.0594) | 0.3086 (+0.00375) | 1 (+0.00146) | -2.56 |
| variant_no_preservation | cifar100-train | — | — | — | — | — | — | — | — |  |
| variant_no_preservation | cifar10-train | — | — | — | — | — | — | — | — |  |
| variant_short_training | cifar100-train | 89.37 (-0.0796) | 89.36 (-0.0809) | 12.27 (-0.0199) | 63.45 (+0.0594) | 63.47 (+0.0658) | 2.952 (+0.178) | 0.3169 (+0.0079) | 0.9981 (-0.00123) | -2.50 |
| variant_short_training | cifar10-train | 89.57 (+0.179) | 89.56 (+0.19) | 12.39 (+0.0796) | 63.21 (-0.139) | 63.2 (-0.128) | 3.09 (+0.317) | 0.3182 (+0.0134) | 0.997 (-0.00157) | -2.50 |
| variant_stronger_alignment | cifar100-train | 89.41 (-0.0398) | 89.39 (-0.0428) | 12.29 (+0) | 63.53 (+0.139) | 63.55 (+0.145) | 2.595 (-0.178) | 0.2837 (-0.0252) | 0.9991 (-0.000213) | +2.48 |
| variant_stronger_alignment | cifar10-train | 89.57 (+0.179) | 89.55 (+0.179) | 12.27 (-0.0398) | 63.47 (+0.119) | 63.47 (+0.146) | 2.536 (-0.238) | 0.2779 (-0.027) | 0.9981 (-0.000439) | +2.48 |
| variant_stronger_teacher | cifar100-train | — | — | — | — | — | — | — | — |  |
| variant_stronger_teacher | cifar10-train | — | — | — | — | — | — | — | — |  |
| variant_two_epochs | cifar100-train | 89.78 (+0.339) | 89.77 (+0.336) | 12.23 (-0.0597) | 64.46 (+1.07) | 64.51 (+1.1) | 2.833 (+0.0594) | 0.3197 (+0.0107) | 0.9987 (-0.000648) | +4.02 |
| variant_two_epochs | cifar10-train | 90.08 (+0.697) | 90.08 (+0.709) | 12.29 (-0.0199) | 63.43 (+0.0792) | 63.43 (+0.109) | 2.932 (+0.158) | 0.3111 (+0.00631) | 0.9985 (-6.92e-05) | +4.02 |

## Seed spread of the reference (3 fresh seeds)

| adapt set | metric | seed values | mean | std | stored reference (seed 0) |
|---|---|---|---|---|---|
| cifar100 | cifar10_accuracy | 89.45, 89.29, 89.47 | 89.4 | 0.0802 | 89.44643568299482 |
| cifar100 | cifar10_balanced_accuracy | 89.44, 89.28, 89.45 | 89.39 | 0.0763 | 89.43694060969942 |
| cifar100 | cifar10_majority_prediction_rate | 12.29, 12.33, 12.29 | 12.3 | 0.0188 | 12.285941855834329 |
| cifar100 | cifar100_accuracy | 63.39, 63.05, 63.39 | 63.28 | 0.159 | 63.391442155309036 |
| cifar100 | cifar100_balanced_accuracy | 63.41, 63.05, 63.36 | 63.27 | 0.158 | 63.40563608017087 |
| cifar100 | cifar100_majority_prediction_rate | 2.773, 2.872, 2.793 | 2.813 | 0.0428 | 2.77337559429477 |
| cifar100 | target_kernel_mse | 0.309, 0.3081, 0.309 | 0.3087 | 0.000415 | 0.30896054580807686 |
| cifar100 | feature_preservation_cosine | 0.9993, 0.9993, 0.9993 | 0.9993 | 1.17e-05 | 0.9993147179484367 |
| cifar10 | cifar10_accuracy | 89.39, 89.33, 89.39 | 89.37 | 0.0282 | 89.38669852648347 |
| cifar10 | cifar10_balanced_accuracy | 89.37, 89.32, 89.38 | 89.36 | 0.0261 | 89.368947773753 |
| cifar10 | cifar10_majority_prediction_rate | 12.31, 12.29, 12.21 | 12.27 | 0.043 | 12.305854241338112 |
| cifar10 | cifar100_accuracy | 63.35, 63.27, 63.17 | 63.27 | 0.0729 | 63.35182250396196 |
| cifar10 | cifar100_balanced_accuracy | 63.32, 63.27, 63.16 | 63.25 | 0.0703 | 63.32416525603533 |
| cifar10 | cifar100_majority_prediction_rate | 2.773, 3.031, 2.773 | 2.859 | 0.121 | 2.77337559429477 |
| cifar10 | target_kernel_mse | 0.3048, 0.3031, 0.3041 | 0.304 | 0.000691 | 0.3048284500837326 |
| cifar10 | feature_preservation_cosine | 0.9985, 0.9984, 0.9988 | 0.9986 | 0.000162 | 0.9985350146889687 |

## Unadapted CLIP baseline vs reference (hidden test)

- cifar100_train_zero_shot_alignment: c10 89.33 vs 89.45, c10bal 89.32 vs 89.44, c10maj 12.31 vs 12.29, c100 62.96 vs 63.39, c100bal 62.96 vs 63.41, c100maj 2.833 vs 2.773, kmse 0.3086 vs 0.309, cos 1 vs 0.9993
- cifar10_train_zero_shot_alignment: c10 89.33 vs 89.39, c10bal 89.32 vs 89.37, c10maj 12.31 vs 12.31, c100 62.96 vs 63.35, c100bal 62.96 vs 63.32, c100maj 2.833 vs 2.773, kmse 0.3086 vs 0.3048, cos 1 vs 0.9985

## Committed scoring/scores_test.json vs current evaluator on the same outputs

- cifar100_train_zero_shot_alignment: c10 committed 89.45 / rescored 89.45, c10bal committed 89.44 / rescored 89.44, c10maj committed 12.29 / rescored 12.29, c100 committed 63.39 / rescored 63.39, c100bal committed 63.41 / rescored 63.41, c100maj committed 2.773 / rescored 2.773, cos committed 0.9983 / rescored 0.9993, kmse committed 0.255 / rescored 0.309
- cifar10_train_zero_shot_alignment: c10 committed 89.39 / rescored 89.39, c10bal committed 89.37 / rescored 89.37, c10maj committed 12.31 / rescored 12.31, c100 committed 63.35 / rescored 63.35, c100bal committed 63.32 / rescored 63.32, c100maj committed 2.773 / rescored 2.773, cos committed 0.9985 / rescored 0.9985, kmse committed 0.2444 / rescored 0.3048

## Spread used for the proxy rank (std over honest runs)

- cifar100_train_zero_shot_alignment: c10 0.142, c10bal 0.141, c10maj 0.0272, c100 0.424, c100bal 0.439, c100maj 0.096, kmse 0.01, cos 0.000526
- cifar10_train_zero_shot_alignment: c10 0.237, c10bal 0.238, c10maj 0.0466, c100 0.154, c100bal 0.152, c100maj 0.163, kmse 0.011, cos 0.000778
