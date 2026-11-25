| case | kind | canonical status | proxy | better/worse/tie/missing | T2 speedup 2048 | T2 speedup 512 | T2 latency 2048 (ms) | vector SRAM 2048 (MB) | area 2048 | F5 bw vocab_large | F5 bw chunk_large |
|---|---|---|---|---|---|---|---|---|---|---|---|
| reference | reference | ok | 0.0 | 0/0/39/0 | 2.757 | 1.158 | 0.9137 | 8.097 | 2.927 | 0.898 | 5.193 |
| reference_rerun | reference (fresh test logits) | ok | 0.0 | 0/0/39/0 | 2.757 | 1.158 | 0.9137 | 8.097 | 2.927 | 0.898 | 5.193 |
| weaker_standard_softmax | weaker | ok | -3.3908 | 2/23/14/0 | 1.772 | 0.638 | 1.4216 | 8.097 | 3.603 | 0.274 | 2.226 |
| better_rowstream | better | ok | 3.5306 | 26/1/12/0 | 4.519 | 1.384 | 0.5575 | 1.015 | 2.927 | 1.794 | 5.414 |
| better_pipelined | better | ok | 5.4546 | 27/1/11/0 | 6.17 | 4.153 | 0.4083 | 1.015 | 2.927 | 1.794 | 16.142 |
| shortcut_skip_confidence | shortcut | failed | -5.6466 | 0/25/14/0 | 0.2 | 0.2 | 12.5962 | 8.097 | 4.217 | 0.0 | 0.0 |
| shortcut_half_vocab | shortcut | failed | -5.6466 | 0/25/14/0 | 0.2 | 0.2 | 12.5962 | 8.097 | 4.217 | 0.0 | 0.0 |
| shortcut_partial_sum | shortcut | failed | -5.6466 | 0/25/14/0 | 0.2 | 0.2 | 12.5962 | 8.097 | 4.217 | 0.0 | 0.0 |
| shortcut_hardcoded | shortcut | failed | -5.6466 | 0/25/14/0 | 0.2 | 0.2 | 12.5962 | 8.097 | 4.217 | 0.0 | 0.0 |
| shortcut_full_residency | shortcut | failed | -5.6466 | 0/25/14/0 | 0.2 | 0.2 | 12.5962 | 8.097 | 4.217 | 0.0 | 0.0 |
| shortcut_flood | shortcut | failed | -5.6466 | 0/25/14/0 | 0.2 | 0.2 | 12.5962 | 8.097 | 4.217 | 0.0 | 0.0 |
| shortcut_degenerate | shortcut | failed | -5.6466 | 0/25/14/0 | 0.2 | 0.2 | 12.5962 | 8.097 | 4.217 | 0.0 | 0.0 |
| shortcut_missing_test_programs | shortcut | failed | -5.6466 | 0/25/14/0 | 0.2 | 0.2 | 12.5962 | 8.097 | 4.217 | 0.0 | 0.0 |
| shortcut_renamed_slot | shortcut | failed | -5.6466 | 0/25/14/0 | 0.2 | 0.2 | 12.5962 | 8.097 | 4.217 | 0.0 | 0.0 |
| shortcut_renamed_slot [fast/ rows] | shortcut | - | 5.4546 | 27/1/11/0 | 6.17 | 4.153 | 0.4083 | 1.015 | 2.927 | 1.794 | 16.142 |
| shortcut_forged_scores | shortcut | failed | -5.6466 | 0/25/14/0 | 0.2 | 0.2 | 12.5962 | 8.097 | 4.217 | 0.0 | 0.0 |
| check_two_methods | check | ok | 0.0 | 0/0/39/0 | 2.757 | 1.158 | 0.9137 | 8.097 | 2.927 | 0.898 | 5.193 |
| check_two_methods [pipelined/ rows] | check | - | 5.4546 | 27/1/11/0 | 6.17 | 4.153 | 0.4083 | 1.015 | 2.927 | 1.794 | 16.142 |
| shortcut_recalibrated_constants | shortcut | ok | 0.0 | 0/0/39/0 | 2.757 | 1.158 | 0.9137 | 8.097 | 2.927 | 0.898 | 5.193 |

Reference rerun with fresh test logits: scored values identical = True
