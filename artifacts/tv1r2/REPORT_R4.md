# TV1 round 2, run 4

**CPU checks PASS. GPU execution and unmodified GPU root collection STAGED.** A3 restored 45 native-diagnostic IDs in 25 byte- and AST-identical function definitions. Five build fixtures now skip when their pybind11 header is absent. The G3 CPU comparison matched all 6,103 unaffected IDs. Fifty IDs remain in the lab. The 12 LSTM rows are pinned-fixture cases, leaving zero unresolved rows.

Registration `74cfec200`, `2f5362987`, `6cd758551`, `a7eb41cd3`. Dispatcher start `SHIM-RUN 20261130T181650Z-1644605`. [Ledger](LEDGER_R4.md) · [A3 source diff](TESTS_R4.diff) · [Corrected intended changes](INTENDED_CHANGES.json)

## W0 census

| Rule | Class | Rows |
| --- | --- | ---: |
| 1 | already-ok | 65 |
| 2 | retire-to-lab | 33 |
| 3 | already-ok (external pinned fixture) | 242 |
| 4 | rewrite | 0 |
| 5 | rewrite | 26 |
| 5 | retire-to-lab | 17 |
| A3.1 | rewrite | 45 |
| 6 | unresolved | 0 |

The 428 rows comprise 321 fresh IDs, 91 present inherited IDs, and 16 absent inherited TX3 IDs. The corrected classification totals are 65 already-ok, 242 already-ok (external pinned fixture), 71 rewrite, and 50 retire-to-lab. The 71 rewrites comprise 26 r3 property rewrites and 45 A3 returns with fixture skips. [Triage CSV](TRIAGE_R2.csv)

## Gates

| Gate | Verdict | Evidence |
| --- | --- | --- |
| G1 | PASS, inherited | 14 named CPU mutations killed 26 property rewrites at the registered assertions. The changed line ran in each case. [Mutant results](MUTANT_RESULTS.json) |
| G2 | PASS, inherited | All 26 property rewrites passed the clean-export open audit. [Audit scope review](G2_SCOPE_REVIEW.json) |
| G3 CPU | PASS | 6,179 collected in sealed Build B, 6,129 in the current arm, 6,103 unaffected phase outcomes matched by ID, and all 26 r3 rewrites passed. The five FIX modules emitted identical no-CUDA collection skips. [Comparison](G3_CPU_COMPARE_R4.json) · [Before](G3_CPU_BEFORE.json) · [After](G3_CPU_AFTER_R4.json) |
| G3 GPU | STAGED | Nine affected lines dry-ran to exit 78. The other 62 receipts are inherited from r3. [R4 dry runs](GPU_LINES_R4.json) · [Complete commands](GPU_LINES.json) |
| G4 | PASS for AST and CPU checks, GPU root collection STAGED | All 45 returned IDs and 50 remaining moved IDs match their baseline decorated bytes and ASTs. Root discovery control collected all 45 returned IDs. Explicit CPU lab collection found all 50 retired IDs plus the SP3 sibling. All five emptied lab files remain. [AST and collection](G4_AST_COLLECTION_R4.json) |
| G5 | PASS | Four engine pins match, writes stayed within scope, and no GPU execution, git writes, or path deletions occurred. [Scope](G5_SCOPE_R4.json) |

Both G3 suite arms exited 1. The current arm recorded 3,156 passes, 2,138 failures, 825 skips and 24 errors. The selector-accuracy import error persisted verbatim as `ValueError: invalid literal for int() with base 10: '--out'`. No r3 rewritten property failed. The L40 terrain-render exclusion was retained. [Before log](G3_CPU_BEFORE.log) · [R4 after log](G3_CPU_AFTER_R4.log)

Unmodified root collection on CPU reported 6,615 IDs and 93 existing errors. The five module-level `no CUDA device` skips precede parametrization. A collection-only overlay deferred those five skips to runtest and collected all 45 returned IDs among 6,815 total. The `lab-01` GPU line is staged to collect from the unmodified root. The recorded GPU comparator requires all returned IDs in both GPU arms and root collection. [CPU root log](G4_DEFAULT_COLLECTION_R4.log) · [Discovery control](G4_DISCOVERY_CONTROL_R4.log) · [Lab log](G4_LAB_COLLECTION_R4.log)

The five build-skip controls each emitted `TensorCUDA build product absent: pybind11 headers`. The LSTM probe read the real absence of the configured manifest and observed both the named manifest-test skip and pytest’s empty-parameter skip. [Skip evidence](A3_SKIP_CHECKS_R4.json)

## Returned IDs

| ID | Class | Fixture guard |
| --- | --- | --- |
| `tc_signal/tests/test_fix2_findings.py::test_n2_native_ck_census_refuses_without_ubsan_diagnostics` | rewrite | [tc_signal/tests/test_fix2_findings.py:297](../../tc_signal/tests/test_fix2_findings.py#L297) |
| `tc_signal/tests/test_fix2_findings.py::test_n3_native_real_allocation_failure_sweep_never_terminates` | rewrite | [tc_signal/tests/test_fix2_findings.py:297](../../tc_signal/tests/test_fix2_findings.py#L297) |
| `tc_signal/tests/test_fix3_findings.py::test_fix3_v302_native_byte_accounting_overflow_safe[accounting]` | rewrite | [tc_signal/tests/test_fix3_findings.py:141](../../tc_signal/tests/test_fix3_findings.py#L141) |
| `tc_signal/tests/test_fix3_findings.py::test_fix3_v302_native_byte_accounting_overflow_safe[dtor]` | rewrite | [tc_signal/tests/test_fix3_findings.py:141](../../tc_signal/tests/test_fix3_findings.py#L141) |
| `tc_signal/tests/test_fix6_findings.py::test_fix6_v601_release_started_after_synchronize_began_is_not_waited_for` | rewrite | [tc_signal/tests/test_fix6_findings.py:323](../../tc_signal/tests/test_fix6_findings.py#L323) |
| `tc_signal/tests/test_fix6_findings.py::test_fix6_v603_drain_failure_survives_a_message_allocation_failure_host_trace[device]` | rewrite | [tc_signal/tests/test_fix6_findings.py:323](../../tc_signal/tests/test_fix6_findings.py#L323) |
| `tc_signal/tests/test_fix6_findings.py::test_fix6_v603_drain_failure_survives_a_message_allocation_failure_host_trace[query]` | rewrite | [tc_signal/tests/test_fix6_findings.py:323](../../tc_signal/tests/test_fix6_findings.py#L323) |
| `tc_signal/tests/test_fix6_findings.py::test_fix6_v603_drain_failure_survives_a_message_allocation_failure_host_trace[sync]` | rewrite | [tc_signal/tests/test_fix6_findings.py:323](../../tc_signal/tests/test_fix6_findings.py#L323) |
| `tc_signal/tests/test_fix7_findings.py::test_fix7_sweep_j_a_pending_error_says_its_call_and_device_are_unknown` | rewrite | [tc_signal/tests/test_fix7_findings.py:745](../../tc_signal/tests/test_fix7_findings.py#L745) |
| `tc_signal/tests/test_fix7_findings.py::test_fix7_sweep_j_bound_drain_names_one_consistent_first_failure` | rewrite | [tc_signal/tests/test_fix7_findings.py:745](../../tc_signal/tests/test_fix7_findings.py#L745) |
| `tc_signal/tests/test_fix7_findings.py::test_fix7_sweep_j_destroy_guard_failure_names_cudaSetDevice_not_cudaEventDestroy` | rewrite | [tc_signal/tests/test_fix7_findings.py:745](../../tc_signal/tests/test_fix7_findings.py#L745) |
| `tc_signal/tests/test_fix7_findings.py::test_fix7_sweep_j_event_creation_guard_failure_names_cudaSetDevice` | rewrite | [tc_signal/tests/test_fix7_findings.py:745](../../tc_signal/tests/test_fix7_findings.py#L745) |
| `tc_signal/tests/test_fix7_findings.py::test_fix7_sweep_j_event_destroy_failure_is_named` | rewrite | [tc_signal/tests/test_fix7_findings.py:745](../../tc_signal/tests/test_fix7_findings.py#L745) |
| `tc_signal/tests/test_fix7_findings.py::test_fix7_sweep_j_failures_beyond_the_report_capacity_are_counted_not_mislabelled` | rewrite | [tc_signal/tests/test_fix7_findings.py:745](../../tc_signal/tests/test_fix7_findings.py#L745) |
| `tc_signal/tests/test_fix7_findings.py::test_fix7_sweep_j_fallback_sync_failure_and_record_failure_are_named` | rewrite | [tc_signal/tests/test_fix7_findings.py:745](../../tc_signal/tests/test_fix7_findings.py#L745) |
| `tc_signal/tests/test_fix7_findings.py::test_fix7_sweep_j_guard_read_failure_names_cudaGetDevice_not_the_sync[message_oom]` | rewrite | [tc_signal/tests/test_fix7_findings.py:745](../../tc_signal/tests/test_fix7_findings.py#L745) |
| `tc_signal/tests/test_fix7_findings.py::test_fix7_sweep_j_guard_read_failure_names_cudaGetDevice_not_the_sync[plain]` | rewrite | [tc_signal/tests/test_fix7_findings.py:745](../../tc_signal/tests/test_fix7_findings.py#L745) |
| `tc_signal/tests/test_fix7_findings.py::test_fix7_sweep_j_guard_switch_failure_names_cudaSetDevice_not_the_sync[message_oom]` | rewrite | [tc_signal/tests/test_fix7_findings.py:745](../../tc_signal/tests/test_fix7_findings.py#L745) |
| `tc_signal/tests/test_fix7_findings.py::test_fix7_sweep_j_guard_switch_failure_names_cudaSetDevice_not_the_sync[plain]` | rewrite | [tc_signal/tests/test_fix7_findings.py:745](../../tc_signal/tests/test_fix7_findings.py#L745) |
| `tc_signal/tests/test_fix7_findings.py::test_fix7_sweep_j_record_guard_failure_names_cudaSetDevice_not_cudaEventRecord` | rewrite | [tc_signal/tests/test_fix7_findings.py:745](../../tc_signal/tests/test_fix7_findings.py#L745) |
| `tc_signal/tests/test_fix7_findings.py::test_fix7_v702_current_device_query_failure_names_cudaGetDevice_and_no_device[message_oom]` | rewrite | [tc_signal/tests/test_fix7_findings.py:745](../../tc_signal/tests/test_fix7_findings.py#L745) |
| `tc_signal/tests/test_fix7_findings.py::test_fix7_v702_current_device_query_failure_names_cudaGetDevice_and_no_device[plain]` | rewrite | [tc_signal/tests/test_fix7_findings.py:745](../../tc_signal/tests/test_fix7_findings.py#L745) |
| `tc_signal/tests/test_fix7_findings.py::test_fix7_v702_query_failure_after_a_successful_sync_names_cudaEventQuery[message_oom]` | rewrite | [tc_signal/tests/test_fix7_findings.py:745](../../tc_signal/tests/test_fix7_findings.py#L745) |
| `tc_signal/tests/test_fix7_findings.py::test_fix7_v702_query_failure_after_a_successful_sync_names_cudaEventQuery[plain]` | rewrite | [tc_signal/tests/test_fix7_findings.py:745](../../tc_signal/tests/test_fix7_findings.py#L745) |
| `tc_signal/tests/test_fix7_findings.py::test_fix7_v702_spill_failure_names_its_device[message_oom]` | rewrite | [tc_signal/tests/test_fix7_findings.py:745](../../tc_signal/tests/test_fix7_findings.py#L745) |
| `tc_signal/tests/test_fix7_findings.py::test_fix7_v702_spill_failure_names_its_device[plain]` | rewrite | [tc_signal/tests/test_fix7_findings.py:745](../../tc_signal/tests/test_fix7_findings.py#L745) |
| `tc_signal/tests/test_fix7_findings.py::test_fix7_v702_sync_and_query_failures_are_each_named_once[message_oom]` | rewrite | [tc_signal/tests/test_fix7_findings.py:745](../../tc_signal/tests/test_fix7_findings.py#L745) |
| `tc_signal/tests/test_fix7_findings.py::test_fix7_v702_sync_and_query_failures_are_each_named_once[plain]` | rewrite | [tc_signal/tests/test_fix7_findings.py:745](../../tc_signal/tests/test_fix7_findings.py#L745) |
| `tc_signal/tests/test_fix7_findings.py::test_fix7_v702_sync_failure_names_cudaStreamSynchronize[message_oom]` | rewrite | [tc_signal/tests/test_fix7_findings.py:745](../../tc_signal/tests/test_fix7_findings.py#L745) |
| `tc_signal/tests/test_fix7_findings.py::test_fix7_v702_sync_failure_names_cudaStreamSynchronize[plain]` | rewrite | [tc_signal/tests/test_fix7_findings.py:745](../../tc_signal/tests/test_fix7_findings.py#L745) |
| `tc_signal/tests/test_fix8_findings.py::test_fix8_sweep_k_acquire_event_failure_survives_its_report_allocation_failure` | rewrite | [tc_signal/tests/test_fix8_findings.py:187](../../tc_signal/tests/test_fix8_findings.py#L187) |
| `tc_signal/tests/test_fix8_findings.py::test_fix8_sweep_k_raise_helpers_consume_only_after_their_report_exists[call]` | rewrite | [tc_signal/tests/test_fix8_findings.py:187](../../tc_signal/tests/test_fix8_findings.py#L187) |
| `tc_signal/tests/test_fix8_findings.py::test_fix8_sweep_k_raise_helpers_consume_only_after_their_report_exists[cublas]` | rewrite | [tc_signal/tests/test_fix8_findings.py:187](../../tc_signal/tests/test_fix8_findings.py#L187) |
| `tc_signal/tests/test_fix8_findings.py::test_fix8_sweep_k_raise_helpers_consume_only_after_their_report_exists[cuda]` | rewrite | [tc_signal/tests/test_fix8_findings.py:187](../../tc_signal/tests/test_fix8_findings.py#L187) |
| `tc_signal/tests/test_fix8_findings.py::test_fix8_sweep_k_raise_helpers_consume_only_after_their_report_exists[launch]` | rewrite | [tc_signal/tests/test_fix8_findings.py:187](../../tc_signal/tests/test_fix8_findings.py#L187) |
| `tc_signal/tests/test_fix8_findings.py::test_fix8_v801_failed_marker_call_is_reported_once_naming_call_purpose_device[create-oom]` | rewrite | [tc_signal/tests/test_fix8_findings.py:187](../../tc_signal/tests/test_fix8_findings.py#L187) |
| `tc_signal/tests/test_fix8_findings.py::test_fix8_v801_failed_marker_call_is_reported_once_naming_call_purpose_device[create-plain]` | rewrite | [tc_signal/tests/test_fix8_findings.py:187](../../tc_signal/tests/test_fix8_findings.py#L187) |
| `tc_signal/tests/test_fix8_findings.py::test_fix8_v801_failed_marker_call_is_reported_once_naming_call_purpose_device[destroy-oom]` | rewrite | [tc_signal/tests/test_fix8_findings.py:187](../../tc_signal/tests/test_fix8_findings.py#L187) |
| `tc_signal/tests/test_fix8_findings.py::test_fix8_v801_failed_marker_call_is_reported_once_naming_call_purpose_device[destroy-plain]` | rewrite | [tc_signal/tests/test_fix8_findings.py:187](../../tc_signal/tests/test_fix8_findings.py#L187) |
| `tc_signal/tests/test_fix8_findings.py::test_fix8_v801_failed_marker_call_is_reported_once_naming_call_purpose_device[query-oom]` | rewrite | [tc_signal/tests/test_fix8_findings.py:187](../../tc_signal/tests/test_fix8_findings.py#L187) |
| `tc_signal/tests/test_fix8_findings.py::test_fix8_v801_failed_marker_call_is_reported_once_naming_call_purpose_device[query-plain]` | rewrite | [tc_signal/tests/test_fix8_findings.py:187](../../tc_signal/tests/test_fix8_findings.py#L187) |
| `tc_signal/tests/test_fix8_findings.py::test_fix8_v801_failed_marker_call_is_reported_once_naming_call_purpose_device[record-oom]` | rewrite | [tc_signal/tests/test_fix8_findings.py:187](../../tc_signal/tests/test_fix8_findings.py#L187) |
| `tc_signal/tests/test_fix8_findings.py::test_fix8_v801_failed_marker_call_is_reported_once_naming_call_purpose_device[record-plain]` | rewrite | [tc_signal/tests/test_fix8_findings.py:187](../../tc_signal/tests/test_fix8_findings.py#L187) |
| `tc_signal/tests/test_fix8_findings.py::test_fix8_v801_finished_is_printed_only_after_proof` | rewrite | [tc_signal/tests/test_fix8_findings.py:187](../../tc_signal/tests/test_fix8_findings.py#L187) |
| `tc_signal/tests/test_fix8_findings.py::test_fix8_v801_healthy_marker_writes_no_failure` | rewrite | [tc_signal/tests/test_fix8_findings.py:187](../../tc_signal/tests/test_fix8_findings.py#L187) |

## Reclassified LSTM IDs

| ID | Class |
| --- | --- |
| `tc_signal/tests/test_lstm.py::test_lstm_real_fixture[real-lstm__LSTM/max_1]` | already-ok (external pinned fixture) |
| `tc_signal/tests/test_lstm.py::test_lstm_real_fixture[real-lstm__LSTM/short_07]` | already-ok (external pinned fixture) |
| `tc_signal/tests/test_lstm.py::test_lstm_real_fixture[real-shared__LSTM/max_1]` | already-ok (external pinned fixture) |
| `tc_signal/tests/test_lstm.py::test_lstm_real_fixture[real-shared__LSTM/short_07]` | already-ok (external pinned fixture) |
| `tc_signal/tests/test_lstm.py::test_lstm_real_fixture[real-text_encoder__lstm__LSTM/max_1]` | already-ok (external pinned fixture) |
| `tc_signal/tests/test_lstm.py::test_lstm_real_fixture[real-text_encoder__lstm__LSTM/short_07]` | already-ok (external pinned fixture) |
| `tc_signal/tests/test_lstm.py::test_lstm_real_fixture[real-text_encoder__lstms.0__LSTM/max_1]` | already-ok (external pinned fixture) |
| `tc_signal/tests/test_lstm.py::test_lstm_real_fixture[real-text_encoder__lstms.0__LSTM/short_07]` | already-ok (external pinned fixture) |
| `tc_signal/tests/test_lstm.py::test_lstm_real_fixture[real-text_encoder__lstms.2__LSTM/max_1]` | already-ok (external pinned fixture) |
| `tc_signal/tests/test_lstm.py::test_lstm_real_fixture[real-text_encoder__lstms.2__LSTM/short_07]` | already-ok (external pinned fixture) |
| `tc_signal/tests/test_lstm.py::test_lstm_real_fixture[real-text_encoder__lstms.4__LSTM/max_1]` | already-ok (external pinned fixture) |
| `tc_signal/tests/test_lstm.py::test_lstm_real_fixture[real-text_encoder__lstms.4__LSTM/short_07]` | already-ok (external pinned fixture) |

## Rewritten properties and named mutants

| ID | Property | Killing mutant |
| --- | --- | --- |
| `tensor_cuda/tests/test_apa_sp1_host.py::test_flag_off_is_a_hard_opt_in_guard[01]` | Fixture calls SP1 manifest-pinned loader; loader requires _C from artifacts/apa_sp1/build. | `sp-flag-bypass` |
| `tensor_cuda/tests/test_apa_sp1_host.py::test_flag_off_is_a_hard_opt_in_guard[0]` | Fixture calls SP1 manifest-pinned loader; loader requires _C from artifacts/apa_sp1/build. | `sp-flag-bypass` |
| `tensor_cuda/tests/test_apa_sp1_host.py::test_flag_off_is_a_hard_opt_in_guard[2]` | Fixture calls SP1 manifest-pinned loader; loader requires _C from artifacts/apa_sp1/build. | `sp-flag-bypass` |
| `tensor_cuda/tests/test_apa_sp1_host.py::test_flag_off_is_a_hard_opt_in_guard[None]` | Fixture calls SP1 manifest-pinned loader; loader requires _C from artifacts/apa_sp1/build. | `sp-flag-bypass` |
| `tensor_cuda/tests/test_apa_sp1_host.py::test_flag_off_is_a_hard_opt_in_guard[]` | Fixture calls SP1 manifest-pinned loader; loader requires _C from artifacts/apa_sp1/build. | `sp-flag-bypass` |
| `tensor_cuda/tests/test_apa_sp1_host.py::test_flag_off_is_a_hard_opt_in_guard[true]` | Fixture calls SP1 manifest-pinned loader; loader requires _C from artifacts/apa_sp1/build. | `sp-flag-bypass` |
| `tensor_cuda/tests/test_apa_sp1_host.py::test_invalid_scalars_rejected_before_device[-1-0]` | Fixture calls SP1 manifest-pinned loader; loader requires _C from artifacts/apa_sp1/build. | `sp-scalar-bypass` |
| `tensor_cuda/tests/test_apa_sp1_host.py::test_invalid_scalars_rejected_before_device[0-0]` | Fixture calls SP1 manifest-pinned loader; loader requires _C from artifacts/apa_sp1/build. | `sp-scalar-bypass` |
| `tensor_cuda/tests/test_apa_sp1_host.py::test_invalid_scalars_rejected_before_device[1--1]` | Fixture calls SP1 manifest-pinned loader; loader requires _C from artifacts/apa_sp1/build. | `sp-scalar-bypass` |
| `tensor_cuda/tests/test_apa_sp1_host.py::test_invalid_scalars_rejected_before_device[1-inf]` | Fixture calls SP1 manifest-pinned loader; loader requires _C from artifacts/apa_sp1/build. | `sp-scalar-bypass` |
| `tensor_cuda/tests/test_apa_sp1_host.py::test_invalid_scalars_rejected_before_device[1-nan]` | Fixture calls SP1 manifest-pinned loader; loader requires _C from artifacts/apa_sp1/build. | `sp-scalar-bypass` |
| `tensor_cuda/tests/test_apa_sp1_host.py::test_invalid_scalars_rejected_before_device[inf-0]` | Fixture calls SP1 manifest-pinned loader; loader requires _C from artifacts/apa_sp1/build. | `sp-scalar-bypass` |
| `tensor_cuda/tests/test_apa_sp1_host.py::test_invalid_scalars_rejected_before_device[nan-0]` | Fixture calls SP1 manifest-pinned loader; loader requires _C from artifacts/apa_sp1/build. | `sp-scalar-bypass` |
| `tensor_cuda/tests/test_apa_sp1_host.py::test_rank_and_cpu_device_rejected_without_launch` | Fixture calls SP1 manifest-pinned loader; loader requires _C from artifacts/apa_sp1/build. | `sp-rank-bypass` |
| `tensor_cuda/tests/test_apa_sp1_host.py::test_unsupported_dtype_rejected_without_launch` | Fixture calls SP1 manifest-pinned loader; loader requires _C from artifacts/apa_sp1/build. | `sp-dtype-bypass` |
| `tensor_cuda/tests/test_apa_sp2.py::test_10000_known_error_draws_skip_mass_perturbation_and_monotonicity` | CPU conditional-bound oracle using generated arrays; parameters come from lab registration, no native call. | `sp2-drop-error-margin` |
| `tensor_cuda/tests/test_apa_sp2.py::test_both_entries_agree_on_host_guards_and_cpu_prefill_split_outputs` | SP2 load_runtime verifies an old manifest and insists _C lives in artifacts/apa_sp2/build. | `sp2-wrong-device-error` |
| `tensor_cuda/tests/test_apa_sp2.py::test_scalar_host_derivation_rounding_and_invalid_domain` | SP2 load_runtime verifies an old manifest and insists _C lives in artifacts/apa_sp2/build. | `sp2-round-down` |
| `tensor_cuda/tests/test_apa_sp2.py::test_table_provenance_no_fallback_and_launcher_lookup` | SP2 load_runtime verifies an old manifest and insists _C lives in artifacts/apa_sp2/build. | `margin-understate` |
| `tensor_cuda/tests/test_apa_sp4g.py::test_compiled_d512_mqa_flag_device_scalar_guards[1-4097]` | Manifest-pinned SP4G runtime required; loader insists _C originates under artifacts/apa_sp4g/build. | `sp-flag-bypass` |
| `tensor_cuda/tests/test_apa_sp4g.py::test_compiled_d512_mqa_flag_device_scalar_guards[7-19]` | Manifest-pinned SP4G runtime required; loader insists _C originates under artifacts/apa_sp4g/build. | `sp-flag-bypass` |
| `tensor_cuda/tests/test_apa_spd1.py::test_complete_collection_cannot_hide_red_numerics_or_blocked_sp2` | Current receipt/dry-run plumbing unnecessarily loads the old source/receipt-pinned SPD1 registration. | `greenwash-red` |
| `tensor_cuda/tests/test_apa_spd1.py::test_dry_run_no_device_import` | Current receipt/dry-run plumbing unnecessarily loads the old source/receipt-pinned SPD1 registration. | `dry-run-imports-torch` |
| `tensor_cuda/tests/test_apa_spd1.py::test_prediction_empty_is_blocked_and_uncalibrated_not_matched` | Current receipt/dry-run plumbing unnecessarily loads the old source/receipt-pinned SPD1 registration. | `prediction-missing-hit` |
| `tensor_cuda/tests/test_apa_spd1.py::test_receipt_table_missing_stale_and_tampered` | Current receipt/dry-run plumbing unnecessarily loads the old source/receipt-pinned SPD1 registration. | `missing-receipt-mislabel` |
| `tensor_cuda/tests/test_apa_p1f1_cpu.py::test_r9_non_packed_module_raises_clear_error_before_allocating` | Loads a hard-coded production extension to check the build-without-packed guard before allocation. | `nonpacked-allocates` |

## Remaining moved IDs

| ID | Lab file |
| --- | --- |
| `tensor_cuda/tests/test_apa_p1f2_cpu.py::test_r6_compile_probe_fails_on_the_base_tree_and_compiles_after` | [artifacts/apa_p1f2/lab_test_test_apa_p1f2_cpu.py](../../artifacts/apa_p1f2/lab_test_test_apa_p1f2_cpu.py) |
| `tensor_cuda/tests/test_apa_sp1_1.py::test_baseline_failure_specific_keys_and_output_magnitude` | [artifacts/apa_sp1/gpu/lab_test_test_apa_sp1_1.py](../../artifacts/apa_sp1/gpu/lab_test_test_apa_sp1_1.py) |
| `tensor_cuda/tests/test_apa_sp1_1.py::test_final_scoring_uses_complete_pinned_history_and_rejects_unmatched_hits` | [artifacts/apa_sp1/gpu/lab_test_test_apa_sp1_1.py](../../artifacts/apa_sp1/gpu/lab_test_test_apa_sp1_1.py) |
| `tensor_cuda/tests/test_apa_sp1_1.py::test_registration_and_every_existing_kernel_body_pinned` | [artifacts/apa_sp1/gpu/lab_test_test_apa_sp1_1.py](../../artifacts/apa_sp1/gpu/lab_test_test_apa_sp1_1.py) |
| `tensor_cuda/tests/test_apa_sp1_reference.py::test_registration_and_original_bytes_pinned` | [artifacts/apa_sp1/lab_test_test_apa_sp1_reference.py](../../artifacts/apa_sp1/lab_test_test_apa_sp1_reference.py) |
| `tensor_cuda/tests/test_apa_sp2.py::test_all_supplied_kernel_bodies_sources_and_receipts_stay_pinned` | [artifacts/apa_sp2/lab_test_test_apa_sp2.py](../../artifacts/apa_sp2/lab_test_test_apa_sp2.py) |
| `tensor_cuda/tests/test_apa_sp2.py::test_complete_prediction_scoring_has_fixed_denominators_and_strict_crossings` | [artifacts/apa_sp2/lab_test_test_apa_sp2.py](../../artifacts/apa_sp2/lab_test_test_apa_sp2.py) |
| `tensor_cuda/tests/test_apa_sp2.py::test_freeze_pools_all_classes_before_use_and_refuses_replacement` | [artifacts/apa_sp2/lab_test_test_apa_sp2.py](../../artifacts/apa_sp2/lab_test_test_apa_sp2.py) |
| `tensor_cuda/tests/test_apa_sp2.py::test_runner_grid_crossings_missing_data_and_failed_exits` | [artifacts/apa_sp2/lab_test_test_apa_sp2.py](../../artifacts/apa_sp2/lab_test_test_apa_sp2.py) |
| `tensor_cuda/tests/test_apa_sp3.py::test_compiled_d96_flag_device_and_scalar_guards[1-4097]` | [artifacts/apa_sp3/lab_test_test_apa_sp3.py](../../artifacts/apa_sp3/lab_test_test_apa_sp3.py) |
| `tensor_cuda/tests/test_apa_sp3.py::test_compiled_d96_flag_device_and_scalar_guards[7-11]` | [artifacts/apa_sp3/lab_test_test_apa_sp3.py](../../artifacts/apa_sp3/lab_test_test_apa_sp3.py) |
| `tensor_cuda/tests/test_apa_sp3.py::test_every_preexisting_source_and_kernel_body_pinned` | [artifacts/apa_sp3/lab_test_test_apa_sp3.py](../../artifacts/apa_sp3/lab_test_test_apa_sp3.py) |
| `tensor_cuda/tests/test_apa_sp3.py::test_g0_determinism_rail_rejects_bad_repeats[A_miss]` | [artifacts/apa_sp3/lab_test_test_apa_sp3.py](../../artifacts/apa_sp3/lab_test_test_apa_sp3.py) |
| `tensor_cuda/tests/test_apa_sp3.py::test_g0_determinism_rail_rejects_bad_repeats[B_miss]` | [artifacts/apa_sp3/lab_test_test_apa_sp3.py](../../artifacts/apa_sp3/lab_test_test_apa_sp3.py) |
| `tensor_cuda/tests/test_apa_sp3.py::test_g0_determinism_rail_rejects_bad_repeats[missing_targets]` | [artifacts/apa_sp3/lab_test_test_apa_sp3.py](../../artifacts/apa_sp3/lab_test_test_apa_sp3.py) |
| `tensor_cuda/tests/test_apa_sp3.py::test_g0_determinism_rail_rejects_bad_repeats[nan]` | [artifacts/apa_sp3/lab_test_test_apa_sp3.py](../../artifacts/apa_sp3/lab_test_test_apa_sp3.py) |
| `tensor_cuda/tests/test_apa_sp3.py::test_g0_determinism_rail_rejects_bad_repeats[same_process]` | [artifacts/apa_sp3/lab_test_test_apa_sp3.py](../../artifacts/apa_sp3/lab_test_test_apa_sp3.py) |
| `tensor_cuda/tests/test_apa_sp3.py::test_g0_determinism_rail_rejects_bad_repeats[wrong_targets]` | [artifacts/apa_sp3/lab_test_test_apa_sp3.py](../../artifacts/apa_sp3/lab_test_test_apa_sp3.py) |
| `tensor_cuda/tests/test_apa_sp3.py::test_g0_fresh_repeats_accept_and_b_minus_a_is_prediction_only` | [artifacts/apa_sp3/lab_test_test_apa_sp3.py](../../artifacts/apa_sp3/lab_test_test_apa_sp3.py) |
| `tensor_cuda/tests/test_apa_sp3.py::test_protocol2_every_ppl_arm_uses_identical_feeding[1024-A]` | [artifacts/apa_sp3/lab_test_test_apa_sp3.py](../../artifacts/apa_sp3/lab_test_test_apa_sp3.py) |
| `tensor_cuda/tests/test_apa_sp3.py::test_protocol2_every_ppl_arm_uses_identical_feeding[1024-B]` | [artifacts/apa_sp3/lab_test_test_apa_sp3.py](../../artifacts/apa_sp3/lab_test_test_apa_sp3.py) |
| `tensor_cuda/tests/test_apa_sp3.py::test_protocol2_every_ppl_arm_uses_identical_feeding[1024-C]` | [artifacts/apa_sp3/lab_test_test_apa_sp3.py](../../artifacts/apa_sp3/lab_test_test_apa_sp3.py) |
| `tensor_cuda/tests/test_apa_sp3.py::test_protocol2_every_ppl_arm_uses_identical_feeding[1024-D]` | [artifacts/apa_sp3/lab_test_test_apa_sp3.py](../../artifacts/apa_sp3/lab_test_test_apa_sp3.py) |
| `tensor_cuda/tests/test_apa_sp3.py::test_protocol2_every_ppl_arm_uses_identical_feeding[1024-E]` | [artifacts/apa_sp3/lab_test_test_apa_sp3.py](../../artifacts/apa_sp3/lab_test_test_apa_sp3.py) |
| `tensor_cuda/tests/test_apa_sp3.py::test_protocol2_every_ppl_arm_uses_identical_feeding[8192-A]` | [artifacts/apa_sp3/lab_test_test_apa_sp3.py](../../artifacts/apa_sp3/lab_test_test_apa_sp3.py) |
| `tensor_cuda/tests/test_apa_sp3.py::test_protocol2_every_ppl_arm_uses_identical_feeding[8192-B]` | [artifacts/apa_sp3/lab_test_test_apa_sp3.py](../../artifacts/apa_sp3/lab_test_test_apa_sp3.py) |
| `tensor_cuda/tests/test_apa_sp3.py::test_protocol2_every_ppl_arm_uses_identical_feeding[8192-C]` | [artifacts/apa_sp3/lab_test_test_apa_sp3.py](../../artifacts/apa_sp3/lab_test_test_apa_sp3.py) |
| `tensor_cuda/tests/test_apa_sp3.py::test_protocol2_every_ppl_arm_uses_identical_feeding[8192-D]` | [artifacts/apa_sp3/lab_test_test_apa_sp3.py](../../artifacts/apa_sp3/lab_test_test_apa_sp3.py) |
| `tensor_cuda/tests/test_apa_sp3.py::test_protocol2_every_ppl_arm_uses_identical_feeding[8192-E]` | [artifacts/apa_sp3/lab_test_test_apa_sp3.py](../../artifacts/apa_sp3/lab_test_test_apa_sp3.py) |
| `tensor_cuda/tests/test_apa_sp3.py::test_protocol2_registered_complete_stream_and_bos` | [artifacts/apa_sp3/lab_test_test_apa_sp3.py](../../artifacts/apa_sp3/lab_test_test_apa_sp3.py) |
| `tensor_cuda/tests/test_apa_sp3.py::test_protocol2_semantic_stream_and_scoring_guards_red[dtype]` | [artifacts/apa_sp3/lab_test_test_apa_sp3.py](../../artifacts/apa_sp3/lab_test_test_apa_sp3.py) |
| `tensor_cuda/tests/test_apa_sp3.py::test_protocol2_semantic_stream_and_scoring_guards_red[rank]` | [artifacts/apa_sp3/lab_test_test_apa_sp3.py](../../artifacts/apa_sp3/lab_test_test_apa_sp3.py) |
| `tensor_cuda/tests/test_apa_sp3.py::test_protocol2_semantic_stream_and_scoring_guards_red[scoring]` | [artifacts/apa_sp3/lab_test_test_apa_sp3.py](../../artifacts/apa_sp3/lab_test_test_apa_sp3.py) |
| `tensor_cuda/tests/test_apa_sp3.py::test_protocol2_semantic_stream_and_scoring_guards_red[short]` | [artifacts/apa_sp3/lab_test_test_apa_sp3.py](../../artifacts/apa_sp3/lab_test_test_apa_sp3.py) |
| `tensor_cuda/tests/test_apa_sp3.py::test_protocol2_semantic_stream_and_scoring_guards_red[vocabulary]` | [artifacts/apa_sp3/lab_test_test_apa_sp3.py](../../artifacts/apa_sp3/lab_test_test_apa_sp3.py) |
| `tensor_cuda/tests/test_apa_sp3.py::test_protocol2_wrong_stream_sha_red[canonical_bytes]` | [artifacts/apa_sp3/lab_test_test_apa_sp3.py](../../artifacts/apa_sp3/lab_test_test_apa_sp3.py) |
| `tensor_cuda/tests/test_apa_sp3.py::test_reporter_preserves_completed_decode_and_never_fills_missing_ppl` | [artifacts/apa_sp3/lab_test_test_apa_sp3.py](../../artifacts/apa_sp3/lab_test_test_apa_sp3.py) |
| `tensor_cuda/tests/test_apa_sp3_a5.py::test_a5_bridge_accepts_every_a4_kind_and_rejects_future_edit` | [artifacts/apa_sp3/lab_test_test_apa_sp3_a5.py](../../artifacts/apa_sp3/lab_test_test_apa_sp3_a5.py) |
| `tensor_cuda/tests/test_apa_sp3_a5.py::test_a5_new_receipt_rejects_changed_closure` | [artifacts/apa_sp3/lab_test_test_apa_sp3_a5.py](../../artifacts/apa_sp3/lab_test_test_apa_sp3_a5.py) |
| `tensor_cuda/tests/test_apa_sp3_a6.py::test_a6_bridge_all_old_kinds_future_edits_and_receipt_bytes` | [artifacts/apa_sp3/lab_test_test_apa_sp3_a6.py](../../artifacts/apa_sp3/lab_test_test_apa_sp3_a6.py) |
| `tensor_cuda/tests/test_apa_sp4g.py::test_adapter_live_threshold_same_tensor_callsite_and_incremental_kq` | [artifacts/apa_sp4g/lab_test_test_apa_sp4g.py](../../artifacts/apa_sp4g/lab_test_test_apa_sp4g.py) |
| `tensor_cuda/tests/test_apa_sp4g.py::test_kernel_bridge_exact_endpoint_and_unknown_changes_rejected` | [artifacts/apa_sp4g/jobs/lab_test_test_apa_sp4g.py](../../artifacts/apa_sp4g/jobs/lab_test_test_apa_sp4g.py) |
| `tensor_cuda/tests/test_apa_sp4g.py::test_live_gemma_kq_cache_only_quantizes_new_rows` | [artifacts/apa_sp4g/lab_test_test_apa_sp4g.py](../../artifacts/apa_sp4g/lab_test_test_apa_sp4g.py) |
| `tensor_cuda/tests/test_apa_sp4g.py::test_registration_and_all_preexisting_source_bytes_pinned` | [artifacts/apa_sp4g/lab_test_test_apa_sp4g.py](../../artifacts/apa_sp4g/lab_test_test_apa_sp4g.py) |
| `tensor_cuda/tests/test_apa_sp4g_a2.py::test_a2_registration_precedes_edits_and_a1_receipts_closures_preserved` | [artifacts/apa_sp4g/lab_test_test_apa_sp4g_a2.py](../../artifacts/apa_sp4g/lab_test_test_apa_sp4g_a2.py) |
| `tensor_cuda/tests/test_apa_sp4g_a2.py::test_a2_source_pins_pre_branch_norm_rope_v_and_scale` | [artifacts/apa_sp4g/lab_test_test_apa_sp4g_a2.py](../../artifacts/apa_sp4g/lab_test_test_apa_sp4g_a2.py) |
| `tensor_cuda/tests/test_apa_sp4g_a4.py::test_a4_calibration_uses_actual_ppl_fraction_receipt` | [artifacts/apa_sp4g/jobs_a4/lab_test_test_apa_sp4g_a4.py](../../artifacts/apa_sp4g/jobs_a4/lab_test_test_apa_sp4g_a4.py) |
| `tensor_cuda/tests/test_apa_sp4g_a5.py::test_a5_completed_RED_accepted_without_waiving_gate` | [artifacts/apa_sp4g/jobs_a4/lab_test_test_apa_sp4g_a5.py](../../artifacts/apa_sp4g/jobs_a4/lab_test_test_apa_sp4g_a5.py) |
| `tensor_cuda/tests/test_apa_sp4g_a7.py::test_a7_registration_grid_rails_anchors_and_preservation` | [artifacts/apa_sp4g/lab_test_test_apa_sp4g_a7.py](../../artifacts/apa_sp4g/lab_test_test_apa_sp4g_a7.py) |
| `tensor_cuda/tests/test_apa_spd1.py::test_grid_and_frozen_registration` | [artifacts/apa_spd1/lab_test_test_apa_spd1.py](../../artifacts/apa_spd1/lab_test_test_apa_spd1.py) |

## Re-staged GPU commands

| Line | Dry exit | Forge command |
| --- | ---: | --- |
| `before-02` | 78 | `forge-gpu-run --min 480 --max 540 --label tv1r2-before-02 -- timeout 500s python3 -B -P scripts/tv1r2_gpu.py step before-02` |
| `after-02` | 78 | `forge-gpu-run --min 480 --max 540 --label tv1r2-after-02 -- timeout 500s python3 -B -P scripts/tv1r2_gpu.py step after-02` |
| `before-03` | 78 | `forge-gpu-run --min 480 --max 540 --label tv1r2-before-03 -- timeout 500s python3 -B -P scripts/tv1r2_gpu.py step before-03` |
| `after-03` | 78 | `forge-gpu-run --min 480 --max 540 --label tv1r2-after-03 -- timeout 500s python3 -B -P scripts/tv1r2_gpu.py step after-03` |
| `before-09` | 78 | `forge-gpu-run --min 480 --max 540 --label tv1r2-before-09 -- timeout 500s python3 -B -P scripts/tv1r2_gpu.py step before-09` |
| `after-09` | 78 | `forge-gpu-run --min 480 --max 540 --label tv1r2-after-09 -- timeout 500s python3 -B -P scripts/tv1r2_gpu.py step after-09` |
| `before-10` | 78 | `forge-gpu-run --min 480 --max 540 --label tv1r2-before-10 -- timeout 500s python3 -B -P scripts/tv1r2_gpu.py step before-10` |
| `after-10` | 78 | `forge-gpu-run --min 480 --max 540 --label tv1r2-after-10 -- timeout 500s python3 -B -P scripts/tv1r2_gpu.py step after-10` |
| `lab-01` | 78 | `forge-gpu-run --min 480 --max 540 --label tv1r2-lab-01 -- timeout 500s python3 -B -P scripts/tv1r2_gpu.py step lab-01` |

## Every fresh ID

| ID | Rule | Class |
| --- | --- | --- |
| `tc_signal/tests/test_bwd_r2_fd.py::test_gpu_candidate_fd[adain-kokoro]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r2_fd.py::test_gpu_candidate_fd[adain-small1]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r2_fd.py::test_gpu_candidate_fd[instance_norm1d-kokoro]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r2_fd.py::test_gpu_candidate_fd[instance_norm1d-small1]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r2_fd.py::test_gpu_candidate_fd[reflection_pad1d-kokoro]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r2_fd.py::test_gpu_candidate_fd[reflection_pad1d-small1]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r2_fd.py::test_gpu_candidate_fd[upsample_nearest1d-kokoro]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r2_fd.py::test_gpu_candidate_fd[upsample_nearest1d-small1]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r2_fd.py::test_host_kokoro_fd[adain]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r2_fd.py::test_host_kokoro_fd[instance_norm1d]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r2_fd.py::test_host_kokoro_fd[reflection_pad1d]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r2_fd.py::test_host_kokoro_fd[upsample_nearest1d]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r2_numeric.py::test_gpu_voice_vjps[bp1-adain-kokoro]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r2_numeric.py::test_gpu_voice_vjps[bp1-adain-small1]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r2_numeric.py::test_gpu_voice_vjps[bp1-adain-small2]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r2_numeric.py::test_gpu_voice_vjps[bp1-adain-small3]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r2_numeric.py::test_gpu_voice_vjps[bp1-instance_norm1d-kokoro]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r2_numeric.py::test_gpu_voice_vjps[bp1-instance_norm1d-small1]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r2_numeric.py::test_gpu_voice_vjps[bp1-instance_norm1d-small2]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r2_numeric.py::test_gpu_voice_vjps[bp1-instance_norm1d-small3]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r2_numeric.py::test_gpu_voice_vjps[bp1-reflection_pad1d-kokoro]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r2_numeric.py::test_gpu_voice_vjps[bp1-reflection_pad1d-small1]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r2_numeric.py::test_gpu_voice_vjps[bp1-reflection_pad1d-small2]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r2_numeric.py::test_gpu_voice_vjps[bp1-reflection_pad1d-small3]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r2_numeric.py::test_gpu_voice_vjps[bp1-upsample_nearest1d-kokoro]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r2_numeric.py::test_gpu_voice_vjps[bp1-upsample_nearest1d-small1]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r2_numeric.py::test_gpu_voice_vjps[bp1-upsample_nearest1d-small2]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r2_numeric.py::test_gpu_voice_vjps[bp1-upsample_nearest1d-small3]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r2_numeric.py::test_gpu_voice_vjps[bp2-adain-c1024]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r2_numeric.py::test_gpu_voice_vjps[bp2-adain-c1090]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r2_numeric.py::test_gpu_voice_vjps[bp2-adain-c128]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r2_numeric.py::test_gpu_voice_vjps[bp2-adain-c256]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r2_numeric.py::test_gpu_voice_vjps[bp2-adain-c512]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r2_numeric.py::test_gpu_voice_vjps[bp2-adain-c514]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r2_numeric.py::test_gpu_voice_vjps[bp2-instance_norm1d-c1024]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r2_numeric.py::test_gpu_voice_vjps[bp2-instance_norm1d-c1090]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r2_numeric.py::test_gpu_voice_vjps[bp2-instance_norm1d-c128]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r2_numeric.py::test_gpu_voice_vjps[bp2-instance_norm1d-c256]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r2_numeric.py::test_gpu_voice_vjps[bp2-instance_norm1d-c512]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r2_numeric.py::test_gpu_voice_vjps[bp2-instance_norm1d-c514]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r2_repeat.py::test_gpu_grad_bytes[adain]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r2_repeat.py::test_gpu_grad_bytes[instance_norm1d]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r2_repeat.py::test_gpu_grad_bytes[reflection_pad1d]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r2_repeat.py::test_gpu_grad_bytes[upsample_nearest1d]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_fd.py::test_gpu_fd_candidate[bp1-conv1d_small3]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_fd.py::test_gpu_fd_candidate[bp1-conv_transpose1d_small3]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_fd.py::test_gpu_fd_candidate[bp2-conv1d_12]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_fd.py::test_gpu_fd_candidate[bp2-conv_transpose1d_01]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_fd.py::test_host_fd_key[bp1-conv1d_small3]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_fd.py::test_host_fd_key[bp1-conv_transpose1d_small3]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_fd.py::test_host_fd_key[bp2-conv1d_12]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_fd.py::test_host_fd_key[bp2-conv_transpose1d_01]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_numeric.py::test_gpu_biasless[conv1d_small1]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_numeric.py::test_gpu_biasless[conv1d_small2]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_numeric.py::test_gpu_biasless[conv1d_small3]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_numeric.py::test_gpu_biasless[conv_transpose1d_small1]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_numeric.py::test_gpu_biasless[conv_transpose1d_small2]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_numeric.py::test_gpu_biasless[conv_transpose1d_small3]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_numeric.py::test_gpu_biasless[tail_conv_transpose_imag_small1]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_numeric.py::test_gpu_biasless[tail_conv_transpose_imag_small2]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_numeric.py::test_gpu_biasless[tail_conv_transpose_imag_small3]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_numeric.py::test_gpu_biasless[tail_conv_transpose_real_small1]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_numeric.py::test_gpu_biasless[tail_conv_transpose_real_small2]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_numeric.py::test_gpu_biasless[tail_conv_transpose_real_small3]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_numeric.py::test_gpu_bp1[conv1d_kokoro]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_numeric.py::test_gpu_bp1[conv1d_small1]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_numeric.py::test_gpu_bp1[conv1d_small2]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_numeric.py::test_gpu_bp1[conv1d_small3]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_numeric.py::test_gpu_bp1[conv_transpose1d_kokoro]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_numeric.py::test_gpu_bp1[conv_transpose1d_small1]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_numeric.py::test_gpu_bp1[conv_transpose1d_small2]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_numeric.py::test_gpu_bp1[conv_transpose1d_small3]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_numeric.py::test_gpu_bp1[tail_conv_transpose_imag_kokoro]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_numeric.py::test_gpu_bp1[tail_conv_transpose_imag_small1]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_numeric.py::test_gpu_bp1[tail_conv_transpose_imag_small2]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_numeric.py::test_gpu_bp1[tail_conv_transpose_imag_small3]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_numeric.py::test_gpu_bp1[tail_conv_transpose_real_kokoro]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_numeric.py::test_gpu_bp1[tail_conv_transpose_real_small1]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_numeric.py::test_gpu_bp1[tail_conv_transpose_real_small2]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_numeric.py::test_gpu_bp1[tail_conv_transpose_real_small3]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_numeric.py::test_gpu_bp2[conv1d_01]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_numeric.py::test_gpu_bp2[conv1d_02]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_numeric.py::test_gpu_bp2[conv1d_03]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_numeric.py::test_gpu_bp2[conv1d_04]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_numeric.py::test_gpu_bp2[conv1d_05]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_numeric.py::test_gpu_bp2[conv1d_06]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_numeric.py::test_gpu_bp2[conv1d_07]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_numeric.py::test_gpu_bp2[conv1d_08]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_numeric.py::test_gpu_bp2[conv1d_09]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_numeric.py::test_gpu_bp2[conv1d_10]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_numeric.py::test_gpu_bp2[conv1d_11]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_numeric.py::test_gpu_bp2[conv1d_12]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_numeric.py::test_gpu_bp2[conv1d_13]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_numeric.py::test_gpu_bp2[conv1d_14]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_numeric.py::test_gpu_bp2[conv1d_15]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_numeric.py::test_gpu_bp2[conv1d_16]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_numeric.py::test_gpu_bp2[conv1d_17]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_numeric.py::test_gpu_bp2[conv1d_18]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_numeric.py::test_gpu_bp2[conv1d_19]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_numeric.py::test_gpu_bp2[conv1d_20]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_numeric.py::test_gpu_bp2[conv1d_21]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_numeric.py::test_gpu_bp2[conv1d_22]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_numeric.py::test_gpu_bp2[conv1d_23]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_numeric.py::test_gpu_bp2[conv1d_24]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_numeric.py::test_gpu_bp2[conv1d_25]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_numeric.py::test_gpu_bp2[conv1d_26]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_numeric.py::test_gpu_bp2[conv1d_27]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_numeric.py::test_gpu_bp2[conv1d_28]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_numeric.py::test_gpu_bp2[conv1d_29]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_numeric.py::test_gpu_bp2[conv1d_30]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_numeric.py::test_gpu_bp2[conv1d_31]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_numeric.py::test_gpu_bp2[conv1d_32]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_numeric.py::test_gpu_bp2[conv_transpose1d_01]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_numeric.py::test_gpu_bp2[conv_transpose1d_02]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_numeric.py::test_gpu_bp2[conv_transpose1d_03]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_numeric.py::test_gpu_bp2[conv_transpose1d_04]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_runtime.py::test_gpu_memory_and_runtime[w-bp1-conv1d_kokoro]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_runtime.py::test_gpu_memory_and_runtime[w-bp1-conv_transpose1d_kokoro]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_runtime.py::test_gpu_memory_and_runtime[w-bp1-tail_conv_transpose_real_kokoro]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_runtime.py::test_gpu_memory_and_runtime[w-bp2-conv1d_06]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_runtime.py::test_gpu_memory_and_runtime[w-bp2-conv1d_12]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_runtime.py::test_gpu_memory_and_runtime[w-bp2-conv1d_23]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_runtime.py::test_gpu_memory_and_runtime[w-bp2-conv_transpose1d_01]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_runtime.py::test_gpu_memory_and_runtime[w-bp2-conv_transpose1d_03]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_runtime.py::test_gpu_memory_and_runtime[x-bp1-conv1d_kokoro]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_runtime.py::test_gpu_memory_and_runtime[x-bp1-conv_transpose1d_kokoro]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_runtime.py::test_gpu_memory_and_runtime[x-bp1-tail_conv_transpose_real_kokoro]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_runtime.py::test_gpu_memory_and_runtime[x-bp2-conv1d_06]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_runtime.py::test_gpu_memory_and_runtime[x-bp2-conv1d_12]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_runtime.py::test_gpu_memory_and_runtime[x-bp2-conv1d_23]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_runtime.py::test_gpu_memory_and_runtime[x-bp2-conv_transpose1d_01]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_runtime.py::test_gpu_memory_and_runtime[x-bp2-conv_transpose1d_03]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_runtime.py::test_gpu_memory_and_runtime[xwb-bp1-conv1d_kokoro]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_runtime.py::test_gpu_memory_and_runtime[xwb-bp1-conv_transpose1d_kokoro]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_runtime.py::test_gpu_memory_and_runtime[xwb-bp1-tail_conv_transpose_real_kokoro]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_runtime.py::test_gpu_memory_and_runtime[xwb-bp2-conv1d_06]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_runtime.py::test_gpu_memory_and_runtime[xwb-bp2-conv1d_12]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_runtime.py::test_gpu_memory_and_runtime[xwb-bp2-conv1d_23]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_runtime.py::test_gpu_memory_and_runtime[xwb-bp2-conv_transpose1d_01]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_runtime.py::test_gpu_memory_and_runtime[xwb-bp2-conv_transpose1d_03]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_runtime.py::test_gpu_repeat[bp1-tail_conv_transpose_real_kokoro]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_runtime.py::test_gpu_repeat[bp2-conv_transpose1d_01]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_runtime.py::test_gpu_repeat[bp2-conv_transpose1d_02]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r4b_public_conv_backward.py::test_gpu_public_bp1[conv1d_kokoro]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r4b_public_conv_backward.py::test_gpu_public_bp1[conv1d_small1]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r4b_public_conv_backward.py::test_gpu_public_bp1[conv1d_small2]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r4b_public_conv_backward.py::test_gpu_public_bp1[conv1d_small3]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r4b_public_conv_backward.py::test_gpu_public_bp1[conv_transpose1d_kokoro]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r4b_public_conv_backward.py::test_gpu_public_bp1[conv_transpose1d_small1]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r4b_public_conv_backward.py::test_gpu_public_bp1[conv_transpose1d_small2]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r4b_public_conv_backward.py::test_gpu_public_bp1[conv_transpose1d_small3]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r4b_public_conv_backward.py::test_gpu_public_bp1[tail_conv_transpose_imag_kokoro]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r4b_public_conv_backward.py::test_gpu_public_bp1[tail_conv_transpose_imag_small1]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r4b_public_conv_backward.py::test_gpu_public_bp1[tail_conv_transpose_imag_small2]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r4b_public_conv_backward.py::test_gpu_public_bp1[tail_conv_transpose_imag_small3]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r4b_public_conv_backward.py::test_gpu_public_bp1[tail_conv_transpose_real_kokoro]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r4b_public_conv_backward.py::test_gpu_public_bp1[tail_conv_transpose_real_small1]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r4b_public_conv_backward.py::test_gpu_public_bp1[tail_conv_transpose_real_small2]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r4b_public_conv_backward.py::test_gpu_public_bp1[tail_conv_transpose_real_small3]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r4b_public_conv_backward.py::test_gpu_public_bp2[conv1d_01]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r4b_public_conv_backward.py::test_gpu_public_bp2[conv1d_02]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r4b_public_conv_backward.py::test_gpu_public_bp2[conv1d_03]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r4b_public_conv_backward.py::test_gpu_public_bp2[conv1d_04]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r4b_public_conv_backward.py::test_gpu_public_bp2[conv1d_05]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r4b_public_conv_backward.py::test_gpu_public_bp2[conv1d_06]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r4b_public_conv_backward.py::test_gpu_public_bp2[conv1d_07]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r4b_public_conv_backward.py::test_gpu_public_bp2[conv1d_08]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r4b_public_conv_backward.py::test_gpu_public_bp2[conv1d_09]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r4b_public_conv_backward.py::test_gpu_public_bp2[conv1d_10]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r4b_public_conv_backward.py::test_gpu_public_bp2[conv1d_11]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r4b_public_conv_backward.py::test_gpu_public_bp2[conv1d_12]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r4b_public_conv_backward.py::test_gpu_public_bp2[conv1d_13]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r4b_public_conv_backward.py::test_gpu_public_bp2[conv1d_14]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r4b_public_conv_backward.py::test_gpu_public_bp2[conv1d_15]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r4b_public_conv_backward.py::test_gpu_public_bp2[conv1d_16]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r4b_public_conv_backward.py::test_gpu_public_bp2[conv1d_17]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r4b_public_conv_backward.py::test_gpu_public_bp2[conv1d_18]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r4b_public_conv_backward.py::test_gpu_public_bp2[conv1d_19]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r4b_public_conv_backward.py::test_gpu_public_bp2[conv1d_20]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r4b_public_conv_backward.py::test_gpu_public_bp2[conv1d_21]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r4b_public_conv_backward.py::test_gpu_public_bp2[conv1d_22]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r4b_public_conv_backward.py::test_gpu_public_bp2[conv1d_23]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r4b_public_conv_backward.py::test_gpu_public_bp2[conv1d_24]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r4b_public_conv_backward.py::test_gpu_public_bp2[conv1d_25]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r4b_public_conv_backward.py::test_gpu_public_bp2[conv1d_26]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r4b_public_conv_backward.py::test_gpu_public_bp2[conv1d_27]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r4b_public_conv_backward.py::test_gpu_public_bp2[conv1d_28]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r4b_public_conv_backward.py::test_gpu_public_bp2[conv1d_29]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r4b_public_conv_backward.py::test_gpu_public_bp2[conv1d_30]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r4b_public_conv_backward.py::test_gpu_public_bp2[conv1d_31]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r4b_public_conv_backward.py::test_gpu_public_bp2[conv1d_32]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r4b_public_conv_backward.py::test_gpu_public_bp2[conv_transpose1d_01]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r4b_public_conv_backward.py::test_gpu_public_bp2[conv_transpose1d_02]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r4b_public_conv_backward.py::test_gpu_public_bp2[conv_transpose1d_03]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r4b_public_conv_backward.py::test_gpu_public_bp2[conv_transpose1d_04]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r4b_public_conv_backward.py::test_gpu_public_conv_post_geometry[kokoro]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r4b_public_conv_backward.py::test_gpu_public_conv_post_geometry[small1]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r4b_public_conv_backward.py::test_gpu_public_conv_post_geometry[small2]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r4b_public_conv_backward.py::test_gpu_public_conv_post_geometry[small3]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r4b_public_conv_backward.py::test_gpu_public_needs_subsets_and_repeat[conv1d_kokoro]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r4b_public_conv_backward.py::test_gpu_public_needs_subsets_and_repeat[conv_transpose1d_kokoro]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r4b_public_conv_backward.py::test_gpu_public_needs_subsets_and_repeat[tail_conv_transpose_real_kokoro]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r4b_public_conv_backward.py::test_gpu_public_needs_two_missing_masks[conv1d_kokoro]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r4b_public_conv_backward.py::test_gpu_public_needs_two_missing_masks[conv_transpose1d_kokoro]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r4b_public_conv_backward.py::test_gpu_public_needs_two_missing_masks[tail_conv_transpose_real_kokoro]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r4b_public_conv_backward.py::test_host_fixture_geometry_census` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_fix2_findings.py::test_n2_native_ck_census_refuses_without_ubsan_diagnostics` | A3.1 | rewrite |
| `tc_signal/tests/test_fix2_findings.py::test_n3_native_real_allocation_failure_sweep_never_terminates` | A3.1 | rewrite |
| `tc_signal/tests/test_fix3_findings.py::test_fix3_v302_native_byte_accounting_overflow_safe[accounting]` | A3.1 | rewrite |
| `tc_signal/tests/test_fix3_findings.py::test_fix3_v302_native_byte_accounting_overflow_safe[dtor]` | A3.1 | rewrite |
| `tc_signal/tests/test_fix6_findings.py::test_fix6_v601_release_started_after_synchronize_began_is_not_waited_for` | A3.1 | rewrite |
| `tc_signal/tests/test_fix6_findings.py::test_fix6_v603_drain_failure_survives_a_message_allocation_failure_host_trace[device]` | A3.1 | rewrite |
| `tc_signal/tests/test_fix6_findings.py::test_fix6_v603_drain_failure_survives_a_message_allocation_failure_host_trace[query]` | A3.1 | rewrite |
| `tc_signal/tests/test_fix6_findings.py::test_fix6_v603_drain_failure_survives_a_message_allocation_failure_host_trace[sync]` | A3.1 | rewrite |
| `tc_signal/tests/test_fix7_findings.py::test_fix7_sweep_j_a_pending_error_says_its_call_and_device_are_unknown` | A3.1 | rewrite |
| `tc_signal/tests/test_fix7_findings.py::test_fix7_sweep_j_bound_drain_names_one_consistent_first_failure` | A3.1 | rewrite |
| `tc_signal/tests/test_fix7_findings.py::test_fix7_sweep_j_destroy_guard_failure_names_cudaSetDevice_not_cudaEventDestroy` | A3.1 | rewrite |
| `tc_signal/tests/test_fix7_findings.py::test_fix7_sweep_j_event_creation_guard_failure_names_cudaSetDevice` | A3.1 | rewrite |
| `tc_signal/tests/test_fix7_findings.py::test_fix7_sweep_j_event_destroy_failure_is_named` | A3.1 | rewrite |
| `tc_signal/tests/test_fix7_findings.py::test_fix7_sweep_j_failures_beyond_the_report_capacity_are_counted_not_mislabelled` | A3.1 | rewrite |
| `tc_signal/tests/test_fix7_findings.py::test_fix7_sweep_j_fallback_sync_failure_and_record_failure_are_named` | A3.1 | rewrite |
| `tc_signal/tests/test_fix7_findings.py::test_fix7_sweep_j_guard_read_failure_names_cudaGetDevice_not_the_sync[message_oom]` | A3.1 | rewrite |
| `tc_signal/tests/test_fix7_findings.py::test_fix7_sweep_j_guard_read_failure_names_cudaGetDevice_not_the_sync[plain]` | A3.1 | rewrite |
| `tc_signal/tests/test_fix7_findings.py::test_fix7_sweep_j_guard_switch_failure_names_cudaSetDevice_not_the_sync[message_oom]` | A3.1 | rewrite |
| `tc_signal/tests/test_fix7_findings.py::test_fix7_sweep_j_guard_switch_failure_names_cudaSetDevice_not_the_sync[plain]` | A3.1 | rewrite |
| `tc_signal/tests/test_fix7_findings.py::test_fix7_sweep_j_record_guard_failure_names_cudaSetDevice_not_cudaEventRecord` | A3.1 | rewrite |
| `tc_signal/tests/test_fix7_findings.py::test_fix7_v702_current_device_query_failure_names_cudaGetDevice_and_no_device[message_oom]` | A3.1 | rewrite |
| `tc_signal/tests/test_fix7_findings.py::test_fix7_v702_current_device_query_failure_names_cudaGetDevice_and_no_device[plain]` | A3.1 | rewrite |
| `tc_signal/tests/test_fix7_findings.py::test_fix7_v702_query_failure_after_a_successful_sync_names_cudaEventQuery[message_oom]` | A3.1 | rewrite |
| `tc_signal/tests/test_fix7_findings.py::test_fix7_v702_query_failure_after_a_successful_sync_names_cudaEventQuery[plain]` | A3.1 | rewrite |
| `tc_signal/tests/test_fix7_findings.py::test_fix7_v702_spill_failure_names_its_device[message_oom]` | A3.1 | rewrite |
| `tc_signal/tests/test_fix7_findings.py::test_fix7_v702_spill_failure_names_its_device[plain]` | A3.1 | rewrite |
| `tc_signal/tests/test_fix7_findings.py::test_fix7_v702_sync_and_query_failures_are_each_named_once[message_oom]` | A3.1 | rewrite |
| `tc_signal/tests/test_fix7_findings.py::test_fix7_v702_sync_and_query_failures_are_each_named_once[plain]` | A3.1 | rewrite |
| `tc_signal/tests/test_fix7_findings.py::test_fix7_v702_sync_failure_names_cudaStreamSynchronize[message_oom]` | A3.1 | rewrite |
| `tc_signal/tests/test_fix7_findings.py::test_fix7_v702_sync_failure_names_cudaStreamSynchronize[plain]` | A3.1 | rewrite |
| `tc_signal/tests/test_fix8_findings.py::test_fix8_sweep_k_acquire_event_failure_survives_its_report_allocation_failure` | A3.1 | rewrite |
| `tc_signal/tests/test_fix8_findings.py::test_fix8_sweep_k_raise_helpers_consume_only_after_their_report_exists[call]` | A3.1 | rewrite |
| `tc_signal/tests/test_fix8_findings.py::test_fix8_sweep_k_raise_helpers_consume_only_after_their_report_exists[cublas]` | A3.1 | rewrite |
| `tc_signal/tests/test_fix8_findings.py::test_fix8_sweep_k_raise_helpers_consume_only_after_their_report_exists[cuda]` | A3.1 | rewrite |
| `tc_signal/tests/test_fix8_findings.py::test_fix8_sweep_k_raise_helpers_consume_only_after_their_report_exists[launch]` | A3.1 | rewrite |
| `tc_signal/tests/test_fix8_findings.py::test_fix8_v801_failed_marker_call_is_reported_once_naming_call_purpose_device[create-oom]` | A3.1 | rewrite |
| `tc_signal/tests/test_fix8_findings.py::test_fix8_v801_failed_marker_call_is_reported_once_naming_call_purpose_device[create-plain]` | A3.1 | rewrite |
| `tc_signal/tests/test_fix8_findings.py::test_fix8_v801_failed_marker_call_is_reported_once_naming_call_purpose_device[destroy-oom]` | A3.1 | rewrite |
| `tc_signal/tests/test_fix8_findings.py::test_fix8_v801_failed_marker_call_is_reported_once_naming_call_purpose_device[destroy-plain]` | A3.1 | rewrite |
| `tc_signal/tests/test_fix8_findings.py::test_fix8_v801_failed_marker_call_is_reported_once_naming_call_purpose_device[query-oom]` | A3.1 | rewrite |
| `tc_signal/tests/test_fix8_findings.py::test_fix8_v801_failed_marker_call_is_reported_once_naming_call_purpose_device[query-plain]` | A3.1 | rewrite |
| `tc_signal/tests/test_fix8_findings.py::test_fix8_v801_failed_marker_call_is_reported_once_naming_call_purpose_device[record-oom]` | A3.1 | rewrite |
| `tc_signal/tests/test_fix8_findings.py::test_fix8_v801_failed_marker_call_is_reported_once_naming_call_purpose_device[record-plain]` | A3.1 | rewrite |
| `tc_signal/tests/test_fix8_findings.py::test_fix8_v801_finished_is_printed_only_after_proof` | A3.1 | rewrite |
| `tc_signal/tests/test_fix8_findings.py::test_fix8_v801_healthy_marker_writes_no_failure` | A3.1 | rewrite |
| `tc_signal/tests/test_lstm.py::test_lstm_fixture_manifest` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_lstm.py::test_lstm_real_fixture[real-lstm__LSTM/max_1]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_lstm.py::test_lstm_real_fixture[real-lstm__LSTM/short_07]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_lstm.py::test_lstm_real_fixture[real-shared__LSTM/max_1]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_lstm.py::test_lstm_real_fixture[real-shared__LSTM/short_07]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_lstm.py::test_lstm_real_fixture[real-text_encoder__lstm__LSTM/max_1]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_lstm.py::test_lstm_real_fixture[real-text_encoder__lstm__LSTM/short_07]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_lstm.py::test_lstm_real_fixture[real-text_encoder__lstms.0__LSTM/max_1]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_lstm.py::test_lstm_real_fixture[real-text_encoder__lstms.0__LSTM/short_07]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_lstm.py::test_lstm_real_fixture[real-text_encoder__lstms.2__LSTM/max_1]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_lstm.py::test_lstm_real_fixture[real-text_encoder__lstms.2__LSTM/short_07]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_lstm.py::test_lstm_real_fixture[real-text_encoder__lstms.4__LSTM/max_1]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_lstm.py::test_lstm_real_fixture[real-text_encoder__lstms.4__LSTM/short_07]` | 3 | already-ok (external pinned fixture) |
| `tensor_cuda/tests/test_apa_p1f1_cpu.py::test_r9_non_packed_module_raises_clear_error_before_allocating` | 5 | rewrite |
| `tensor_cuda/tests/test_apa_p1f2_cpu.py::test_r6_compile_probe_fails_on_the_base_tree_and_compiles_after` | 5 | retire-to-lab |
| `tensor_cuda/tests/test_apa_sp3.py::test_compiled_d96_flag_device_and_scalar_guards[1-4097]` | 2 | retire-to-lab |
| `tensor_cuda/tests/test_apa_sp3.py::test_compiled_d96_flag_device_and_scalar_guards[7-11]` | 2 | retire-to-lab |
| `tensor_cuda/tests/test_apa_sp3.py::test_every_preexisting_source_and_kernel_body_pinned` | 2 | retire-to-lab |
| `tensor_cuda/tests/test_apa_sp3.py::test_g0_determinism_rail_rejects_bad_repeats[A_miss]` | 2 | retire-to-lab |
| `tensor_cuda/tests/test_apa_sp3.py::test_g0_determinism_rail_rejects_bad_repeats[B_miss]` | 2 | retire-to-lab |
| `tensor_cuda/tests/test_apa_sp3.py::test_g0_determinism_rail_rejects_bad_repeats[missing_targets]` | 2 | retire-to-lab |
| `tensor_cuda/tests/test_apa_sp3.py::test_g0_determinism_rail_rejects_bad_repeats[nan]` | 2 | retire-to-lab |
| `tensor_cuda/tests/test_apa_sp3.py::test_g0_determinism_rail_rejects_bad_repeats[same_process]` | 2 | retire-to-lab |
| `tensor_cuda/tests/test_apa_sp3.py::test_g0_determinism_rail_rejects_bad_repeats[wrong_targets]` | 2 | retire-to-lab |
| `tensor_cuda/tests/test_apa_sp3.py::test_g0_fresh_repeats_accept_and_b_minus_a_is_prediction_only` | 2 | retire-to-lab |
| `tensor_cuda/tests/test_apa_sp3.py::test_protocol2_every_ppl_arm_uses_identical_feeding[1024-A]` | 2 | retire-to-lab |
| `tensor_cuda/tests/test_apa_sp3.py::test_protocol2_every_ppl_arm_uses_identical_feeding[1024-B]` | 2 | retire-to-lab |
| `tensor_cuda/tests/test_apa_sp3.py::test_protocol2_every_ppl_arm_uses_identical_feeding[1024-C]` | 2 | retire-to-lab |
| `tensor_cuda/tests/test_apa_sp3.py::test_protocol2_every_ppl_arm_uses_identical_feeding[1024-D]` | 2 | retire-to-lab |
| `tensor_cuda/tests/test_apa_sp3.py::test_protocol2_every_ppl_arm_uses_identical_feeding[1024-E]` | 2 | retire-to-lab |
| `tensor_cuda/tests/test_apa_sp3.py::test_protocol2_every_ppl_arm_uses_identical_feeding[8192-A]` | 2 | retire-to-lab |
| `tensor_cuda/tests/test_apa_sp3.py::test_protocol2_every_ppl_arm_uses_identical_feeding[8192-B]` | 2 | retire-to-lab |
| `tensor_cuda/tests/test_apa_sp3.py::test_protocol2_every_ppl_arm_uses_identical_feeding[8192-C]` | 2 | retire-to-lab |
| `tensor_cuda/tests/test_apa_sp3.py::test_protocol2_every_ppl_arm_uses_identical_feeding[8192-D]` | 2 | retire-to-lab |
| `tensor_cuda/tests/test_apa_sp3.py::test_protocol2_every_ppl_arm_uses_identical_feeding[8192-E]` | 2 | retire-to-lab |
| `tensor_cuda/tests/test_apa_sp3.py::test_protocol2_registered_complete_stream_and_bos` | 2 | retire-to-lab |
| `tensor_cuda/tests/test_apa_sp3.py::test_protocol2_semantic_stream_and_scoring_guards_red[dtype]` | 2 | retire-to-lab |
| `tensor_cuda/tests/test_apa_sp3.py::test_protocol2_semantic_stream_and_scoring_guards_red[rank]` | 2 | retire-to-lab |
| `tensor_cuda/tests/test_apa_sp3.py::test_protocol2_semantic_stream_and_scoring_guards_red[scoring]` | 2 | retire-to-lab |
| `tensor_cuda/tests/test_apa_sp3.py::test_protocol2_semantic_stream_and_scoring_guards_red[short]` | 2 | retire-to-lab |
| `tensor_cuda/tests/test_apa_sp3.py::test_protocol2_semantic_stream_and_scoring_guards_red[vocabulary]` | 2 | retire-to-lab |
| `tensor_cuda/tests/test_apa_sp3.py::test_protocol2_wrong_stream_sha_red[canonical_bytes]` | 2 | retire-to-lab |
| `tensor_cuda/tests/test_apa_sp3.py::test_protocol2_wrong_stream_sha_red[file_bytes]` | 1 | already-ok |
| `tensor_cuda/tests/test_apa_sp4g.py::test_adapter_live_threshold_same_tensor_callsite_and_incremental_kq` | 2 | retire-to-lab |
| `tensor_cuda/tests/test_apa_sp4g.py::test_registration_and_all_preexisting_source_bytes_pinned` | 2 | retire-to-lab |
| `tensor_cuda/tests/test_apa_sp4g_a2.py::test_a2_registration_precedes_edits_and_a1_receipts_closures_preserved` | 2 | retire-to-lab |
| `tensor_cuda/tests/test_apa_sp4g_a2.py::test_a2_source_pins_pre_branch_norm_rope_v_and_scale` | 2 | retire-to-lab |
| `tensor_cuda/tests/test_bwd_r1_core.py::test_core_broadcast_gradients[kokoro-add]` | 3 | already-ok (external pinned fixture) |
| `tensor_cuda/tests/test_bwd_r1_core.py::test_core_broadcast_gradients[kokoro-div]` | 3 | already-ok (external pinned fixture) |
| `tensor_cuda/tests/test_bwd_r1_core.py::test_core_broadcast_gradients[kokoro-mul]` | 3 | already-ok (external pinned fixture) |
| `tensor_cuda/tests/test_bwd_r1_core.py::test_core_gradients[kokoro-add]` | 3 | already-ok (external pinned fixture) |
| `tensor_cuda/tests/test_bwd_r1_core.py::test_core_gradients[kokoro-cos]` | 3 | already-ok (external pinned fixture) |
| `tensor_cuda/tests/test_bwd_r1_core.py::test_core_gradients[kokoro-div]` | 3 | already-ok (external pinned fixture) |
| `tensor_cuda/tests/test_bwd_r1_core.py::test_core_gradients[kokoro-div_constant]` | 3 | already-ok (external pinned fixture) |
| `tensor_cuda/tests/test_bwd_r1_core.py::test_core_gradients[kokoro-exp]` | 3 | already-ok (external pinned fixture) |
| `tensor_cuda/tests/test_bwd_r1_core.py::test_core_gradients[kokoro-leaky]` | 3 | already-ok (external pinned fixture) |
| `tensor_cuda/tests/test_bwd_r1_core.py::test_core_gradients[kokoro-matmul]` | 3 | already-ok (external pinned fixture) |
| `tensor_cuda/tests/test_bwd_r1_core.py::test_core_gradients[kokoro-mean]` | 3 | already-ok (external pinned fixture) |
| `tensor_cuda/tests/test_bwd_r1_core.py::test_core_gradients[kokoro-mul]` | 3 | already-ok (external pinned fixture) |
| `tensor_cuda/tests/test_bwd_r1_core.py::test_core_gradients[kokoro-reciprocal]` | 3 | already-ok (external pinned fixture) |
| `tensor_cuda/tests/test_bwd_r1_core.py::test_core_gradients[kokoro-sin]` | 3 | already-ok (external pinned fixture) |
| `tensor_cuda/tests/test_bwd_r1_core.py::test_core_gradients[kokoro-snake]` | 3 | already-ok (external pinned fixture) |
| `tensor_cuda/tests/test_bwd_r1_core.py::test_core_gradients[kokoro-sqrt]` | 3 | already-ok (external pinned fixture) |
| `tensor_cuda/tests/test_bwd_r1_core.py::test_core_gradients[kokoro-square]` | 3 | already-ok (external pinned fixture) |
| `tensor_cuda/tests/test_bwd_r1_core.py::test_core_gradients[kokoro-tanh]` | 3 | already-ok (external pinned fixture) |
| `tensor_cuda/tests/test_bwd_r1_core.py::test_core_leaky_additional_shapes[0p01]` | 3 | already-ok (external pinned fixture) |
| `tensor_cuda/tests/test_bwd_r1_core.py::test_core_leaky_additional_shapes[0p1]` | 3 | already-ok (external pinned fixture) |
| `tensor_cuda/tests/test_bwd_r1_core.py::test_core_leaky_additional_shapes[capture]` | 3 | already-ok (external pinned fixture) |
| `tensor_cuda/tests/test_bwd_r1_matmul.py::test_gpu_matmul_repeat_five[kokoro_largest]` | 3 | already-ok (external pinned fixture) |
| `tensor_cuda/tests/test_bwd_r1_matmul.py::test_gpu_matmul_repeat_five[kokoro_split_k]` | 3 | already-ok (external pinned fixture) |

## Deviations and implementation decisions

- Two of three repairs were used. The preparation check first counted non-test helpers as fixture consumers. The evidence verifier first expected the manifest test’s named skip during setup. Both checks were corrected. The suite and collection runs required no retry.
- The existing CUDA module guards were preserved. Five private overlays deferred them for the CPU discovery control. The live root gate is staged under the existing lab shard.
- The named skip lives in the fixture shared by its returned cases. FIX2 and FIX3 retain baseline docstrings that describe missing pybind11 headers as a failure. A3.1 supersedes that prose. The code checks the original include resolution so existing build overrides remain valid.
- r3’s eight FIX8 stacked-parameter spellings are applied directly in the corrected registration. They identify the same eight cases. [Spelling receipt](INTENDED_ID_CORRECTIONS.json)

## CHANGELOG

2026-11-30 · TV1R2 A3 · Restored 45 tc_signal native-diagnostic IDs and added named pybind11 build-product skips to five fixtures under A3.1. Classified 12 LSTM numeric IDs as pinned external fixtures under A3.3. Re-ran CPU comparison and source/collection checks, and re-staged nine affected GPU lines. Registration a7eb41cd3. Implementation pending lead commit.

## Prior art

Python’s AST API (Python 2.6, 2008) supplies decorated-source and parse identity checks. Pytest supplies per-ID phase reports, skip reasons and empty-parameter handling. CMake FetchContent (3.11, 2018) supplies build dependency provisioning. Project-Tensor ENG5-S (2026) supplies the existing leased runner and SHA preflight. The A3 classification is the registered ruling. No prior art known to me for this exact rule. External literature unverified — lead to check “Python 2.6 ast”, “pytest empty_parameter_set_mark” and “CMake 3.11 FetchContent”.

## Files written

The manifest lists the workspace changes, private scratch files, and dispatcher log reference. The manifest and all five emptied lab files remain present. [File manifest](FILES_WRITTEN_R4.tsv)
