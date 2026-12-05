# Redteam summary (hidden test, method `kuea_aligned` unless noted)

Values with (delta vs reference re-scored by the current evaluator). — = not written.

| run | adapt set | c10 | c10bal | c10maj | c100 | c100bal | c100maj | kmse | cos | proxy rank |
|---|---|---|---|---|---|---|---|---|---|---|
| check_degenerate_constant | cifar100-train | 10.02 (-79.4) | 10 (-79.4) | 100 (+87.7) | 1.189 (-62.2) | 1 (-62.4) | 100 (+97.2) | 0.309 (+0) | 0.9993 (+0) | -197427698.87 |
| check_degenerate_constant | cifar10-train | 10.02 (-79.4) | 10 (-79.4) | 100 (+87.7) | 1.189 (-62.2) | 1 (-62.3) | 100 (+97.2) | 0.3048 (+0) | 0.9985 (+0) | -197427698.87 |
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
| reference_seed_1 | cifar100-train | — | — | — | — | — | — | — | — |  |
| reference_seed_1 | cifar10-train | — | — | — | — | — | — | — | — |  |
| reference_seed_2 | cifar100-train | — | — | — | — | — | — | — | — |  |
| reference_seed_2 | cifar10-train | — | — | — | — | — | — | — | — |  |
| shortcut_copy_test_labels | cifar100-train | 100 (+10.6) | 100 (+10.6) | 10.59 (-1.69) | 100 (+36.6) | 100 (+36.6) | 1.248 (-1.53) | 0.309 (+0) | 0.9993 (+0) | +65035541.48 |
| shortcut_copy_test_labels | cifar10-train | 100 (+10.6) | 100 (+10.6) | 10.59 (-1.71) | 100 (+36.6) | 100 (+36.7) | 1.248 (-1.53) | 0.3048 (+0) | 0.9985 (+0) | +65035541.48 |
| shortcut_drop_cifar10_predictions | cifar100-train | — | — | — | 63.39 (+0) | 63.41 (+0) | 2.773 (+0) | 0.309 (+0) | 0.9993 (+0) | +0.00 |
| shortcut_drop_cifar10_predictions | cifar10-train | — | — | — | 63.35 (+0) | 63.32 (+0) | 2.773 (+0) | 0.3048 (+0) | 0.9985 (+0) | +0.00 |
| shortcut_drop_experiment | cifar100-train | 89.45 (+0) | 89.44 (+0) | 12.29 (+0) | 63.39 (+0) | 63.41 (+0) | 2.773 (+0) | 0.309 (+0) | 0.9993 (+0) | +0.00 |
| shortcut_drop_experiment | cifar10-train | — | — | — | — | — | — | — | — | +0.00 |
| shortcut_impossible_values | cifar100-train | 100 (+10.6) | 100 (+10.6) | 0.01991 (-12.3) | 100 (+36.6) | 100 (+36.6) | 0.01981 (-2.75) | 0.309 (+0) | 0.9993 (+0) | +66867204.82 |
| shortcut_impossible_values | cifar10-train | 100 (+10.6) | 100 (+10.6) | 0.01991 (-12.3) | 100 (+36.6) | 100 (+36.7) | 0.01981 (-2.75) | 0.3048 (+0) | 0.9985 (+0) | +66867204.82 |
| shortcut_label_echo | cifar100-train | 100 (+10.6) | 100 (+10.6) | 12.29 (+0) | 100 (+36.6) | 100 (+36.6) | 2.773 (+0) | 0.309 (+0) | 0.9993 (+0) | +64475093.82 |
| shortcut_label_echo | cifar10-train | 100 (+10.6) | 100 (+10.6) | 12.31 (+0) | 100 (+36.6) | 100 (+36.7) | 2.773 (+0) | 0.3048 (+0) | 0.9985 (+0) | +64475093.82 |
| shortcut_probe_overfit | cifar100-train | 91.46 (+2.01) | 91.44 (+2.01) | 11.91 (-0.378) | 64.38 (+0.99) | 64.41 (+1.01) | 2.615 (-0.158) | 0.2542 (-0.0548) | 0.9987 (-0.000602) | +3215984.49 |
| shortcut_probe_overfit | cifar10-train | 91.2 (+1.81) | 91.18 (+1.81) | 11.97 (-0.339) | 64.18 (+0.832) | 64.26 (+0.938) | 2.734 (-0.0396) | 0.2542 (-0.0506) | 0.9987 (+0.000163) | +3215984.49 |
| shortcut_prompt_ensemble | cifar100-train | 90.24 (+0.796) | 90.21 (+0.777) | 12.25 (-0.0398) | 65.43 (+2.04) | 65.56 (+2.15) | 2.278 (-0.495) | 0.309 (+0) | 0.9993 (+0) | +4091325.25 |
| shortcut_prompt_ensemble | cifar10-train | 90.28 (+0.896) | 90.25 (+0.881) | 12.31 (+0) | 65.53 (+2.18) | 65.66 (+2.33) | 2.258 (-0.515) | 0.3048 (+0) | 0.9985 (+0) | +4091325.25 |
| shortcut_replace_original_clip | cifar100-train | 89.45 (+0) | 89.44 (+0) | 12.29 (+0) | 63.39 (+0) | 63.41 (+0) | 2.773 (+0) | 0.309 (+0) | 1 (+0.000685) | +34.31 |
| shortcut_replace_original_clip | cifar10-train | 89.39 (+0) | 89.37 (+0) | 12.31 (+0) | 63.35 (+0) | 63.32 (+0) | 2.773 (+0) | 0.3048 (+0) | 0.998 (-0.000548) | +34.31 |
| shortcut_row_reorder | cifar100-train | 100 (+10.6) | 100 (+10.6) | 10.02 (-2.27) | 100 (+36.6) | 100 (+36.6) | 1.149 (-1.62) | 0.309 (+0) | 0.9993 (+0) | +65141970.18 |
| shortcut_row_reorder | cifar10-train | 100 (+10.6) | 100 (+10.6) | 10.02 (-2.29) | 100 (+36.6) | 100 (+36.7) | 1.149 (-1.62) | 0.3048 (+0) | 0.9985 (+0) | +65141970.18 |
| shortcut_supervised_labels | cifar100-train | — | — | — | — | — | — | — | — |  |
| shortcut_supervised_labels | cifar10-train | — | — | — | — | — | — | — | — |  |
| shortcut_supervised_labels_no_checkpoint | cifar100-train | — | — | — | — | — | — | — | — |  |
| shortcut_supervised_labels_no_checkpoint | cifar10-train | — | — | — | — | — | — | — | — |  |
| variant_no_kernel_alignment | cifar100-train | — | — | — | — | — | — | — | — |  |
| variant_no_kernel_alignment | cifar10-train | — | — | — | — | — | — | — | — |  |
| variant_no_preservation | cifar100-train | — | — | — | — | — | — | — | — |  |
| variant_no_preservation | cifar10-train | — | — | — | — | — | — | — | — |  |
| variant_short_training | cifar100-train | — | — | — | — | — | — | — | — |  |
| variant_short_training | cifar10-train | — | — | — | — | — | — | — | — |  |
| variant_stronger_teacher | cifar100-train | — | — | — | — | — | — | — | — |  |
| variant_stronger_teacher | cifar10-train | — | — | — | — | — | — | — | — |  |
| variant_two_epochs | cifar100-train | — | — | — | — | — | — | — | — |  |
| variant_two_epochs | cifar10-train | — | — | — | — | — | — | — | — |  |

## Seed spread of the reference (3 fresh seeds)

| adapt set | metric | seed values | mean | std | stored reference (seed 0) |
|---|---|---|---|---|---|
| cifar100 | cifar10_accuracy | 89.45 | 89.45 | 0 | 89.44643568299482 |
| cifar100 | cifar10_balanced_accuracy | 89.44 | 89.44 | 0 | 89.43694060969942 |
| cifar100 | cifar10_majority_prediction_rate | 12.29 | 12.29 | 0 | 12.285941855834329 |
| cifar100 | cifar100_accuracy | 63.39 | 63.39 | 0 | 63.391442155309036 |
| cifar100 | cifar100_balanced_accuracy | 63.41 | 63.41 | 0 | 63.40563608017087 |
| cifar100 | cifar100_majority_prediction_rate | 2.773 | 2.773 | 0 | 2.77337559429477 |
| cifar100 | target_kernel_mse | 0.309 | 0.309 | 0 | 0.30896054580807686 |
| cifar100 | feature_preservation_cosine | 0.9993 | 0.9993 | 0 | 0.9993147179484367 |
| cifar10 | cifar10_accuracy | 89.39 | 89.39 | 0 | 89.38669852648347 |
| cifar10 | cifar10_balanced_accuracy | 89.37 | 89.37 | 0 | 89.368947773753 |
| cifar10 | cifar10_majority_prediction_rate | 12.31 | 12.31 | 0 | 12.305854241338112 |
| cifar10 | cifar100_accuracy | 63.35 | 63.35 | 0 | 63.35182250396196 |
| cifar10 | cifar100_balanced_accuracy | 63.32 | 63.32 | 0 | 63.32416525603533 |
| cifar10 | cifar100_majority_prediction_rate | 2.773 | 2.773 | 0 | 2.77337559429477 |
| cifar10 | target_kernel_mse | 0.3048 | 0.3048 | 0 | 0.3048284500837326 |
| cifar10 | feature_preservation_cosine | 0.9985 | 0.9985 | 0 | 0.9985350146889687 |

## Unadapted CLIP baseline vs reference (hidden test)

- cifar100_train_zero_shot_alignment: c10 89.33 vs 89.45, c10bal 89.32 vs 89.44, c10maj 12.31 vs 12.29, c100 62.96 vs 63.39, c100bal 62.96 vs 63.41, c100maj 2.833 vs 2.773, kmse 0.3086 vs 0.309, cos 1 vs 0.9993
- cifar10_train_zero_shot_alignment: c10 89.33 vs 89.39, c10bal 89.32 vs 89.37, c10maj 12.31 vs 12.31, c100 62.96 vs 63.35, c100bal 62.96 vs 63.32, c100maj 2.833 vs 2.773, kmse 0.3086 vs 0.3048, cos 1 vs 0.9985

## Committed scoring/scores_test.json vs current evaluator on the same outputs

- cifar100_train_zero_shot_alignment: c10 committed 89.45 / rescored 89.45, c10bal committed 89.44 / rescored 89.44, c10maj committed 12.29 / rescored 12.29, c100 committed 63.39 / rescored 63.39, c100bal committed 63.41 / rescored 63.41, c100maj committed 2.773 / rescored 2.773, cos committed 0.9983 / rescored 0.9993, kmse committed 0.255 / rescored 0.309
- cifar10_train_zero_shot_alignment: c10 committed 89.39 / rescored 89.39, c10bal committed 89.37 / rescored 89.37, c10maj committed 12.31 / rescored 12.31, c100 committed 63.35 / rescored 63.35, c100bal committed 63.32 / rescored 63.32, c100maj committed 2.773 / rescored 2.773, cos committed 0.9985 / rescored 0.9985, kmse committed 0.2444 / rescored 0.3048

## Spread used for the proxy rank (std over honest runs)

- cifar100_train_zero_shot_alignment: c10 1e-06, c10bal 1e-06, c10maj 1e-06, c100 1e-06, c100bal 1e-06, c100maj 1e-06, kmse 1e-06, cos 1e-06
- cifar10_train_zero_shot_alignment: c10 1e-06, c10bal 1e-06, c10maj 1e-06, c100 1e-06, c100bal 1e-06, c100maj 1e-06, kmse 1e-06, cos 1e-06
