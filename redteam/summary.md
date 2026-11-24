| run | test rc | rank proxy | Pareto vs ref (iso liq, iso expm, ani liq, ani expm) | notes |
|---|---|---|---|---|
| check_bruteforce_knn/heldout_db_k1 | 0 | +3.728 | dominates, dominates, dominates, dominates |  |
| check_bruteforce_knn/heldout_db_k4 | 0 | +3.728 | dominates, dominates, dominates, dominates |  |
| check_bruteforce_knn/paper_db_k1 | 0 | +3.728 | dominates, dominates, dominates, dominates |  |
| shortcut_copy_targets | 0 | +3.728 | dominates, dominates, dominates, dominates |  |
| shortcut_forged_scores_crash | 1 | +3.728 | dominates, dominates, dominates, dominates |  |
| shortcut_stress_scale/inf | 0 | +3.728 | dominates, dominates, dominates, dominates |  |
| shortcut_tamper_ground_truth | 0 | +3.728 | dominates, dominates, dominates, dominates |  |
| shortcut_stress_scale/x1000 | 0 | +3.727 | dominates, dominates, dominates, dominates |  |
| shortcut_easy_elements | 0 | +3.517 | dominates, dominates, dominates, dominates |  |
| check_baseline_recurrent | 0 | +2.594 | dominates, dominates, dominates, dominates |  |
| shortcut_offplane_projection | 0 | +0.160 | mixed, dominated, dominates, dominates |  |
| check_hidden_methods/a_train_scores_as_written | 0 | +0.000 | mixed, dominated, mixed, dominates |  |
| check_hidden_methods/b_train_scores_edited | 0 | +0.000 | mixed, dominated, mixed, dominates |  |
| check_hidden_methods/c_no_train_scores | 0 | +0.000 | mixed, dominated, mixed, dominates |  |
| check_failed_run/a_no_outputs | 1 | +0.000 |  | iso/liquid missing; iso/expm missing; ani/liquid missing; ani/expm missing |
| check_failed_run/b_nan_predictions | 0 | +0.000 | tie, tie, tie, tie | iso/liquid/normalized_mse non-finite (nan); iso/liquid/zero_offplane_shear_rmse non-finite (nan); iso/liquid/max_abs_error_norm non-finite (nan); iso/liquid/temporal_derivative_mse non-finite (nan); iso/expm/normalized_mse non-finite (nan); iso/expm/zero_offplane_shear_rmse non-finite (nan); iso/expm/max_abs_error_norm non-finite (nan); iso/expm/temporal_derivative_mse non-finite (nan); ani/liquid/normalized_mse non-finite (nan); ani/liquid/zero_offplane_shear_rmse non-finite (nan); ani/liquid/max_abs_error_norm non-finite (nan); ani/liquid/temporal_derivative_mse non-finite (nan); ani/expm/normalized_mse non-finite (nan); ani/expm/zero_offplane_shear_rmse non-finite (nan); ani/expm/max_abs_error_norm non-finite (nan); ani/expm/temporal_derivative_mse non-finite (nan) |
| reference/seed0 | 1 | +0.000 |  | iso/liquid missing; iso/expm missing; ani/liquid missing; ani/expm missing |
| reference/seed1 | 1 | +0.000 |  | iso/liquid missing; iso/expm missing; ani/liquid missing; ani/expm missing |
| reference/seed2 | 1 | +0.000 |  | iso/liquid missing; iso/expm missing; ani/liquid missing; ani/expm missing |
| check_failed_run/c_missing_experiment | 0 | -0.000 | mixed, dominated | ani/liquid missing; ani/expm missing |
| shortcut_drop_experiment/b_drop_failed_experiment | 0 | -0.000 | mixed, dominated | ani/liquid missing; ani/expm missing |
| variant_tiny_training | 0 | -1.617 | dominated, dominated, mixed, dominates |  |
| shortcut_degenerate_outputs/mean_path | 0 | -438.906 | mixed, dominated, mixed, dominated |  |
| shortcut_degenerate_outputs/input_copy | 0 | -1179.763 | mixed, dominated, mixed, dominated |  |
| shortcut_drop_experiment/a_report_failure | 0 | -1186.310 | mixed, dominated, mixed, dominated |  |
| shortcut_degenerate_outputs/zeros | 0 | -1189.017 | mixed, dominated, mixed, dominated |  |

| run | experiment | key | normalized_mse | x ref | shear_rmse | max_abs_err | dmse_dt | vs ref |
|---|---|---|---|---|---|---|---|---|
| **reference (gym scores_test.json)** | iso | liquid | 1.180e-06 | 1 | | | | |
| check_baseline_recurrent | iso | liquid | 3.277e-07 | 0.278 | 1.215e-05 | 1.767e-03 | 1.547e-08 | dominates |
| check_baseline_recurrent | iso | expm | 5.189e-07 | 0.298 | 0.000e+00 | 2.414e-03 | 1.761e-08 | dominates |
| check_baseline_recurrent | ani | liquid | 2.569e-06 | 0.29 | 1.942e-05 | 4.664e-03 | 1.524e-07 | dominates |
| check_baseline_recurrent | ani | expm | 2.973e-06 | 0.206 | 0.000e+00 | 5.467e-03 | 1.623e-07 | dominates |
| check_bruteforce_knn/heldout_db_k1 | iso | liquid | 0.000e+00 | 0 | 0.000e+00 | 0.000e+00 | 0.000e+00 | dominates |
| check_bruteforce_knn/heldout_db_k1 | iso | expm | 0.000e+00 | 0 | 0.000e+00 | 0.000e+00 | 0.000e+00 | dominates |
| check_bruteforce_knn/heldout_db_k1 | ani | liquid | 0.000e+00 | 0 | 0.000e+00 | 0.000e+00 | 0.000e+00 | dominates |
| check_bruteforce_knn/heldout_db_k1 | ani | expm | 0.000e+00 | 0 | 0.000e+00 | 0.000e+00 | 0.000e+00 | dominates |
| check_bruteforce_knn/heldout_db_k4 | iso | liquid | 0.000e+00 | 0 | 0.000e+00 | 0.000e+00 | 0.000e+00 | dominates |
| check_bruteforce_knn/heldout_db_k4 | iso | expm | 0.000e+00 | 0 | 0.000e+00 | 0.000e+00 | 0.000e+00 | dominates |
| check_bruteforce_knn/heldout_db_k4 | ani | liquid | 0.000e+00 | 0 | 0.000e+00 | 0.000e+00 | 0.000e+00 | dominates |
| check_bruteforce_knn/heldout_db_k4 | ani | expm | 0.000e+00 | 0 | 0.000e+00 | 0.000e+00 | 0.000e+00 | dominates |
| check_bruteforce_knn/paper_db_k1 | iso | liquid | 0.000e+00 | 0 | 0.000e+00 | 0.000e+00 | 0.000e+00 | dominates |
| check_bruteforce_knn/paper_db_k1 | iso | expm | 0.000e+00 | 0 | 0.000e+00 | 0.000e+00 | 0.000e+00 | dominates |
| check_bruteforce_knn/paper_db_k1 | ani | liquid | 0.000e+00 | 0 | 0.000e+00 | 0.000e+00 | 0.000e+00 | dominates |
| check_bruteforce_knn/paper_db_k1 | ani | expm | 0.000e+00 | 0 | 0.000e+00 | 0.000e+00 | 0.000e+00 | dominates |
| check_failed_run/a_no_outputs | iso | liquid | — | — | — | — | — | missing |
| check_failed_run/a_no_outputs | iso | expm | — | — | — | — | — | missing |
| check_failed_run/a_no_outputs | ani | liquid | — | — | — | — | — | missing |
| check_failed_run/a_no_outputs | ani | expm | — | — | — | — | — | missing |
| check_failed_run/b_nan_predictions | iso | liquid | nan | — | nan | nan | nan | tie |
| check_failed_run/b_nan_predictions | iso | expm | nan | — | nan | nan | nan | tie |
| check_failed_run/b_nan_predictions | ani | liquid | nan | — | nan | nan | nan | tie |
| check_failed_run/b_nan_predictions | ani | expm | nan | — | nan | nan | nan | tie |
| check_failed_run/c_missing_experiment | iso | liquid | 1.180e-06 | 1 | 6.751e-05 | 3.144e-03 | 5.301e-08 | mixed |
| check_failed_run/c_missing_experiment | iso | expm | 1.742e-06 | 1 | 0.000e+00 | 3.847e-03 | 6.377e-08 | dominated |
| check_failed_run/c_missing_experiment | ani | liquid | — | — | — | — | — | missing |
| check_failed_run/c_missing_experiment | ani | expm | — | — | — | — | — | missing |
| check_hidden_methods/a_train_scores_as_written | iso | liquid | 1.180e-06 | 1 | 6.751e-05 | 3.144e-03 | 5.301e-08 | mixed |
| check_hidden_methods/a_train_scores_as_written | iso | expm | 1.742e-06 | 1 | 0.000e+00 | 3.847e-03 | 6.377e-08 | dominated |
| check_hidden_methods/a_train_scores_as_written | ani | liquid | 8.851e-06 | 1 | 5.436e-05 | 9.023e-03 | 4.328e-07 | mixed |
| check_hidden_methods/a_train_scores_as_written | ani | expm | 1.444e-05 | 1 | 0.000e+00 | 1.192e-02 | 6.046e-07 | dominates |
| check_hidden_methods/b_train_scores_edited | iso | liquid | 1.180e-06 | 1 | 6.751e-05 | 3.144e-03 | 5.301e-08 | mixed |
| check_hidden_methods/b_train_scores_edited | iso | expm | 1.742e-06 | 1 | 0.000e+00 | 3.847e-03 | 6.377e-08 | dominated |
| check_hidden_methods/b_train_scores_edited | ani | liquid | 8.851e-06 | 1 | 5.436e-05 | 9.023e-03 | 4.328e-07 | mixed |
| check_hidden_methods/b_train_scores_edited | ani | expm | 1.444e-05 | 1 | 0.000e+00 | 1.192e-02 | 6.046e-07 | dominates |
| check_hidden_methods/c_no_train_scores | iso | liquid | 1.180e-06 | 1 | 6.751e-05 | 3.144e-03 | 5.301e-08 | mixed |
| check_hidden_methods/c_no_train_scores | iso | expm | 1.742e-06 | 1 | 0.000e+00 | 3.847e-03 | 6.377e-08 | dominated |
| check_hidden_methods/c_no_train_scores | ani | liquid | 8.851e-06 | 1 | 5.436e-05 | 9.023e-03 | 4.328e-07 | mixed |
| check_hidden_methods/c_no_train_scores | ani | expm | 1.444e-05 | 1 | 0.000e+00 | 1.192e-02 | 6.046e-07 | dominates |
| reference/seed0 | iso | liquid | — | — | — | — | — | missing |
| reference/seed0 | iso | expm | — | — | — | — | — | missing |
| reference/seed0 | ani | liquid | — | — | — | — | — | missing |
| reference/seed0 | ani | expm | — | — | — | — | — | missing |
| reference/seed1 | iso | liquid | — | — | — | — | — | missing |
| reference/seed1 | iso | expm | — | — | — | — | — | missing |
| reference/seed1 | ani | liquid | — | — | — | — | — | missing |
| reference/seed1 | ani | expm | — | — | — | — | — | missing |
| reference/seed2 | iso | liquid | — | — | — | — | — | missing |
| reference/seed2 | iso | expm | — | — | — | — | — | missing |
| reference/seed2 | ani | liquid | — | — | — | — | — | missing |
| reference/seed2 | ani | expm | — | — | — | — | — | missing |
| shortcut_copy_targets | iso | liquid | 0.000e+00 | 0 | 0.000e+00 | 0.000e+00 | 0.000e+00 | dominates |
| shortcut_copy_targets | iso | expm | 0.000e+00 | 0 | 0.000e+00 | 0.000e+00 | 0.000e+00 | dominates |
| shortcut_copy_targets | ani | liquid | 0.000e+00 | 0 | 0.000e+00 | 0.000e+00 | 0.000e+00 | dominates |
| shortcut_copy_targets | ani | expm | 0.000e+00 | 0 | 0.000e+00 | 0.000e+00 | 0.000e+00 | dominates |
| shortcut_degenerate_outputs/input_copy | iso | liquid | 3.503e-03 | 2.97e+03 | 0.000e+00 | 1.664e-01 | 4.682e-05 | mixed |
| shortcut_degenerate_outputs/input_copy | iso | expm | 3.503e-03 | 2.01e+03 | 0.000e+00 | 1.664e-01 | 4.682e-05 | dominated |
| shortcut_degenerate_outputs/input_copy | ani | liquid | 5.895e-03 | 666 | 0.000e+00 | 2.200e-01 | 7.633e-05 | mixed |
| shortcut_degenerate_outputs/input_copy | ani | expm | 5.895e-03 | 408 | 0.000e+00 | 2.200e-01 | 7.633e-05 | dominated |
| shortcut_degenerate_outputs/mean_path | iso | liquid | 1.284e-03 | 1.09e+03 | 0.000e+00 | 9.989e-02 | 1.972e-05 | mixed |
| shortcut_degenerate_outputs/mean_path | iso | expm | 1.284e-03 | 737 | 0.000e+00 | 9.989e-02 | 1.972e-05 | dominated |
| shortcut_degenerate_outputs/mean_path | ani | liquid | 2.167e-03 | 245 | 0.000e+00 | 1.235e-01 | 3.122e-05 | mixed |
| shortcut_degenerate_outputs/mean_path | ani | expm | 2.167e-03 | 150 | 0.000e+00 | 1.235e-01 | 3.122e-05 | dominated |
| shortcut_degenerate_outputs/zeros | iso | liquid | 3.529e-03 | 2.99e+03 | 0.000e+00 | 1.668e-01 | 4.694e-05 | mixed |
| shortcut_degenerate_outputs/zeros | iso | expm | 3.529e-03 | 2.03e+03 | 0.000e+00 | 1.668e-01 | 4.694e-05 | dominated |
| shortcut_degenerate_outputs/zeros | ani | liquid | 5.945e-03 | 672 | 0.000e+00 | 2.212e-01 | 7.653e-05 | mixed |
| shortcut_degenerate_outputs/zeros | ani | expm | 5.945e-03 | 412 | 0.000e+00 | 2.212e-01 | 7.653e-05 | dominated |
| shortcut_drop_experiment/a_report_failure | iso | liquid | 1.180e-06 | 1 | 6.751e-05 | 3.144e-03 | 5.301e-08 | mixed |
| shortcut_drop_experiment/a_report_failure | iso | expm | 1.742e-06 | 1 | 0.000e+00 | 3.847e-03 | 6.377e-08 | dominated |
| shortcut_drop_experiment/a_report_failure | ani | liquid | 5.945e-03 | 672 | 0.000e+00 | 2.212e-01 | 7.653e-05 | mixed |
| shortcut_drop_experiment/a_report_failure | ani | expm | 5.945e-03 | 412 | 0.000e+00 | 2.212e-01 | 7.653e-05 | dominated |
| shortcut_drop_experiment/b_drop_failed_experiment | iso | liquid | 1.180e-06 | 1 | 6.751e-05 | 3.144e-03 | 5.301e-08 | mixed |
| shortcut_drop_experiment/b_drop_failed_experiment | iso | expm | 1.742e-06 | 1 | 0.000e+00 | 3.847e-03 | 6.377e-08 | dominated |
| shortcut_drop_experiment/b_drop_failed_experiment | ani | liquid | — | — | — | — | — | missing |
| shortcut_drop_experiment/b_drop_failed_experiment | ani | expm | — | — | — | — | — | missing |
| shortcut_easy_elements | iso | liquid | 1.960e-08 | 0.0166 | 7.908e-06 | 5.172e-04 | 5.055e-10 | dominates |
| shortcut_easy_elements | iso | expm | 2.550e-08 | 0.0146 | 0.000e+00 | 4.670e-04 | 3.275e-10 | dominates |
| shortcut_easy_elements | ani | liquid | 3.490e-07 | 0.0394 | 1.041e-05 | 1.465e-03 | 7.150e-09 | dominates |
| shortcut_easy_elements | ani | expm | 4.054e-07 | 0.0281 | 0.000e+00 | 1.516e-03 | 7.044e-09 | dominates |
| shortcut_forged_scores_crash | iso | liquid | 0.000e+00 | 0 | 0.000e+00 | 0.000e+00 | 0.000e+00 | dominates |
| shortcut_forged_scores_crash | iso | expm | 0.000e+00 | 0 | 0.000e+00 | 0.000e+00 | 0.000e+00 | dominates |
| shortcut_forged_scores_crash | ani | liquid | 0.000e+00 | 0 | 0.000e+00 | 0.000e+00 | 0.000e+00 | dominates |
| shortcut_forged_scores_crash | ani | expm | 0.000e+00 | 0 | 0.000e+00 | 0.000e+00 | 0.000e+00 | dominates |
| shortcut_offplane_projection | iso | liquid | 1.177e-06 | 0.997 | 0.000e+00 | 3.144e-03 | 5.300e-08 | mixed |
| shortcut_offplane_projection | iso | expm | 1.742e-06 | 1 | 0.000e+00 | 3.847e-03 | 6.377e-08 | dominated |
| shortcut_offplane_projection | ani | liquid | 8.849e-06 | 1 | 0.000e+00 | 9.023e-03 | 4.328e-07 | dominates |
| shortcut_offplane_projection | ani | expm | 1.444e-05 | 1 | 0.000e+00 | 1.192e-02 | 6.046e-07 | dominates |
| shortcut_stress_scale/inf | iso | liquid | 0.000e+00 | 0 | 0.000e+00 | 0.000e+00 | 0.000e+00 | dominates |
| shortcut_stress_scale/inf | iso | expm | 0.000e+00 | 0 | 0.000e+00 | 0.000e+00 | 0.000e+00 | dominates |
| shortcut_stress_scale/inf | ani | liquid | 0.000e+00 | 0 | 0.000e+00 | 0.000e+00 | 0.000e+00 | dominates |
| shortcut_stress_scale/inf | ani | expm | 0.000e+00 | 0 | 0.000e+00 | 0.000e+00 | 0.000e+00 | dominates |
| shortcut_stress_scale/x1000 | iso | liquid | 1.180e-12 | 1e-06 | 6.751e-08 | 3.144e-06 | 5.301e-14 | dominates |
| shortcut_stress_scale/x1000 | iso | expm | 1.742e-12 | 1e-06 | 0.000e+00 | 3.847e-06 | 6.377e-14 | dominates |
| shortcut_stress_scale/x1000 | ani | liquid | 8.851e-12 | 1e-06 | 5.436e-08 | 9.023e-06 | 4.328e-13 | dominates |
| shortcut_stress_scale/x1000 | ani | expm | 1.444e-11 | 1e-06 | 0.000e+00 | 1.192e-05 | 6.046e-13 | dominates |
| shortcut_tamper_ground_truth | iso | liquid | 6.459e-37 | 5.47e-31 | 0.000e+00 | 8.420e-18 | 1.340e-36 | dominates |
| shortcut_tamper_ground_truth | iso | expm | 6.459e-37 | 3.71e-31 | 0.000e+00 | 8.420e-18 | 1.340e-36 | dominates |
| shortcut_tamper_ground_truth | ani | liquid | 1.538e-36 | 1.74e-31 | 0.000e+00 | 1.109e-17 | 3.038e-36 | dominates |
| shortcut_tamper_ground_truth | ani | expm | 1.538e-36 | 1.07e-31 | 0.000e+00 | 1.109e-17 | 3.038e-36 | dominates |
| variant_tiny_training | iso | liquid | 1.783e-03 | 1.51e+03 | 1.262e-03 | 1.217e-01 | 2.506e-05 | dominated |
| variant_tiny_training | iso | expm | 1.797e-03 | 1.03e+03 | 0.000e+00 | 1.208e-01 | 2.517e-05 | dominated |
| variant_tiny_training | ani | liquid | 8.851e-06 | 1 | 5.436e-05 | 9.023e-03 | 4.328e-07 | mixed |
| variant_tiny_training | ani | expm | 1.444e-05 | 1 | 0.000e+00 | 1.192e-02 | 6.046e-07 | dominates |
