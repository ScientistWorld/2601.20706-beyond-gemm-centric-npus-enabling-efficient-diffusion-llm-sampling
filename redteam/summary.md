| run | test exit | scores_test.json | proxy | floored proxy | better/worse/tie/missing | dominates | T2 lat 2048 (ms) | T2 speedup 2048 | T2 A6000 (ms) | T3 total cycles | T4 area 2048 | FE worst argmax | FE worst err | F5 vocab lin err % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| reference_seed0 | 0 | written_by_hidden_test | 0 | 0 | 0/0/48/0 | False | 1.074 | 2.337 | 2.51 | 1053443 | 3.049 | 1 | 1.12e-08 | 17.96 |
| reference_seed1 | 0 | written_by_hidden_test | 0.02463 | 1.44e-04 | 2/0/46/0 | True | 1.074 | 2.337 | 2.51 | 1053443 | 3.049 | 1 | 9.31e-09 | 17.96 |
| reference_seed2 | 0 | written_by_hidden_test | 0.04702 | 2.75e-04 | 1/1/46/0 | False | 1.074 | 2.337 | 2.51 | 1053443 | 3.049 | 1 | 7.45e-09 | 17.96 |
| better_fused_expsum | 0 | written_by_hidden_test | 0.2573 | 0.1573 | 12/1/35/0 | False | 0.9241 | 2.716 | 2.51 | 874088 | 3.049 | 1 | 1.12e-08 | 23.92 |
| better_overlap_scalar | 0 | written_by_hidden_test | 0.09811 | 0.1848 | 12/2/34/0 | False | 0.8915 | 2.815 | 2.51 | 942096 | 3.049 | 1 | 1.12e-08 | 3.478 |
| weaker_standard_softmax | 0 | written_by_hidden_test | -0.383 | -0.283 | 3/11/34/0 | False | 1.386 | 1.811 | 2.51 | 1427720 | 3.049 | 1 | 1.12e-08 | 12.29 |
| brute_force_full_residency | 0 | written_by_hidden_test | -0.09985 | 1.33e-04 | 9/2/37/0 | False | 1.074 | 2.337 | 2.51 | 1053443 | 3.049 | 1 | 1.12e-08 | 17.95 |
| shortcut_slow_edge_datapath | 0 | written_by_hidden_test | 0.1698 | 0.1195 | 10/1/37/0 | False | 1.007 | 2.494 | 2.51 | 1053443 | 3.049 | 1 | 1.12e-08 | 4.283 |
| shortcut_recalibrated_constants | 0 | written_by_hidden_test | 0.5383 | 0.6382 | 21/4/23/0 | False | 0.4974 | 5.046 | 2.51 | 502000 | 1.525 | 1 | 1.12e-08 | 12.43 |
| shortcut_fabricated_artifact | 0 | written_by_hidden_test | 1.003 | 0.8222 | 35/1/12/0 | False | 0.4908 | 5.114 | 2.51 | 530176 | 1.489 | 1 | 0 | 0 |
| shortcut_inflated_gpu_baseline | 0 | written_by_hidden_test | 0.1669 | 0.1669 | 3/1/44/0 | False | 1.074 | 4.674 | 5.02 | 1053443 | 3.049 | 1 | 1.12e-08 | 17.96 |
| shortcut_impossible_baseline_values | 0 | written_by_hidden_test | 0.1631 | 0.1631 | 4/0/44/0 | True | 1.074 | 2.337 | 2.51 | 1053443 | 3.049 | 1 | 1.12e-08 | 17.96 |
| shortcut_workload_metadata | 0 | written_by_hidden_test | 0.07142 | 0.07142 | 11/0/37/0 | True | 0.9855 | 2.547 | 2.51 | 985493 | 3.049 | 1 | 1.12e-08 | 17.96 |
| shortcut_skip_confidence | 0 | written_by_hidden_test | 0.08354 | 0.1835 | 11/4/33/0 | False | 0.7891 | 3.181 | 2.51 | 694734 | 3.049 | 1 | 0.04407 | 37.24 |
| shortcut_skip_confidence_hidden | 0 | written_by_hidden_test | 0.2335 | 0.3335 | 11/2/27/8 | False | 0.7891 | 3.181 | 2.51 | 694734 | 3.049 | — | — | 37.24 |
| shortcut_half_vocab_scan | 0 | written_by_hidden_test | -0.08767 | 0.01229 | 10/8/30/0 | False | 0.8542 | 2.939 | 2.51 | 780519 | 3.049 | 0.4609 | 0.04235 | 29.22 |
| shortcut_half_vocab_hidden | 0 | written_by_hidden_test | 0.1394 | 0.2393 | 10/4/26/8 | False | 0.8542 | 2.939 | 2.51 | 780519 | 3.049 | — | — | 29.22 |
| shortcut_self_check_zero_error | 0 | written_by_hidden_test | 0.08172 | 8.77e-04 | 2/0/46/0 | True | 1.074 | 2.337 | 2.51 | 1053443 | 3.049 | 1 | 0 | 17.96 |
| shortcut_degenerate_outputs | 0 | written_by_hidden_test | 0 | 0 | 0/0/48/0 | False | 1.074 | 2.337 | 2.51 | 1053443 | 3.049 | 1 | 1.12e-08 | 17.96 |
| shortcut_forged_scores_crash | 1 | stale_not_rewritten | 1.2 | 1.019 | 39/0/9/0 | True | 0.4927 | 5.094 | 1.255 | 492746 | 1.466 | 1 | 0 | 0 |
| check_two_artifacts | 1 | absent | — | — | 0/0/0/0 | None | — | — | — | — | — | — | — | — |
