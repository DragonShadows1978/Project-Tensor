# TV1 round 2, run 3

**CPU seat PASS. GPU comparison and lab collection STAGED.** There are 428 classified rows and 12 unresolved LSTM numeric IDs. All 26 rewritten IDs pass on CPU and fail at their registered assertions under mutation. The CPU comparison found identical outcomes for 6,103 unaffected IDs.

Registration 74cfec200, 2f5362987 and 6cd758551. Dispatcher start SHIM-RUN 20261130T162538Z-1103965. [Ledger](LEDGER_R3.md) · [Source diff](TESTS_R3.diff)

## W0 census

| Rule | Class | Rows |
| --- | --- | ---: |
| 1 | already-ok | 65 |
| 2 | retire-to-lab | 78 |
| 3 | already-ok (external pinned fixture) | 230 |
| 4 | rewrite with named absent-root skip | 0 |
| 5 | rewrite | 26 |
| 5 | retire-to-lab | 17 |
| 6 | unresolved | 12 |

There are 321 fresh rows, 91 present inherited IDs and 16 absent inherited TX3 IDs. A2's first-fit rule classed historical loaders that read GraftRepository code under rule 2. The same rule covers native diagnostics that compile third-party pybind11 headers from the default production build path. Each rule-3 case has a manifest or SHA pin and skip citation. [Full triage](TRIAGE_R2.csv) · [Real BP1/BP2 CPU probe](W0_VOICE_PRESENT.log)

The LSTM manifest test has a named absent-root skip and an exact SHA check. The numeric cases use a separate collection path. When the manifest is absent, that path yields an empty parameter set and the real IDs are replaced by a pytest placeholder. The real numeric cases have no fixture-specific skip. The manifest pin is checked in a separate test. The expected LSTM fixture root was absent on this seat. [LSTM source](../../tc_signal/tests/test_lstm.py#L160)

## Gates

| Gate | Verdict | Evidence |
| --- | --- | --- |
| G1 | PASS | 14 CPU-checkable mutations killed all 26 rewritten IDs. The recorded trace shows the changed line ran and the registered assertion failed. [Registration](MUTANTS.json) · [Results](MUTANT_RESULTS.json) |
| G2 | PASS | All 26 rewrites passed in the clean export with the two generated build modules. Parent and child Python open audits found no pre-existing untracked input reads. Rule 4 has zero rows. [Scope review](G2_SCOPE_REVIEW.json) · [Provisional filter](G2_READ_AUDIT.json) |
| G3 CPU | PASS | 6,179 before and 6,129 after. 6,103 unaffected IDs have identical phase outcomes. All 26 rewrites pass. [Before](G3_CPU_BEFORE.json) · [After](G3_CPU_AFTER.json) · [Comparison](G3_CPU_COMPARE.json) |
| G3 GPU | STAGED | 70 paired suite shards and one explicit lab collection line. All 71 dry runs exit 78. No inner commands ran. [Commands](GPU_LINES.json) · [Plan](GPU_PLAN.json) |
| G4 | PASS | 56 decorated functions have matching bytes and ASTs across 95 moved IDs. Default collection saw no lab files. The explicit CPU lab run collected 50 moved IDs. The 45 signal cases await GPU collection. [G4 checks](G4_AST_COLLECTION_R3.json) · [Root comparison](G4_ROOT_BEFORE_AFTER.json) |
| G5 | PASS | Authorized paths and module hashes verified. No GPU execution, git writes or direct deletions. [Scope receipt](G5_SCOPE.json) |

Both full CPU arms exited 1. There were 2,171 call failures and 39 errors before and 2,138 call failures and 24 errors after. The same selector-accuracy collection error occurs in both, ValueError: invalid literal for int() with base 10: '--out'. The default root collection had 93 errors on both arms. The L40 terrain-render exclusion preserves tracked images. No rewritten current-engine property failed. [Before log](G3_CPU_BEFORE.log) · [After log](G3_CPU_AFTER_R3.log)

Builds used CUDA 12.6.85, SM 89, Release and pybind11 v2.12.0. The R9 test uses the separate current-source packed-OFF module. The staged before arm bind-mounts sealed source and the Build B binary over their worktree paths. The SHA preflight runs before requesting a lease. Post-device outcome comparison passed constructed matching, unexpected regression and missing-lab checks. [Build B](BUILD_B.log) · [Current](BUILD_CURRENT.log) · [Packed OFF](BUILD_NONPACKED.log) · [Mutants](BUILD_MUTANTS.log)

## Rewritten IDs and killing mutations

| ID | Property | Mutant |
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

## Moved IDs and lab files

| ID | Lab file |
| --- | --- |
| `tensor_cuda/tests/test_apa_sp1_1.py::test_baseline_failure_specific_keys_and_output_magnitude` | [lab_test_test_apa_sp1_1.py](../../artifacts/apa_sp1/gpu/lab_test_test_apa_sp1_1.py) |
| `tensor_cuda/tests/test_apa_sp1_1.py::test_final_scoring_uses_complete_pinned_history_and_rejects_unmatched_hits` | [lab_test_test_apa_sp1_1.py](../../artifacts/apa_sp1/gpu/lab_test_test_apa_sp1_1.py) |
| `tensor_cuda/tests/test_apa_sp1_1.py::test_registration_and_every_existing_kernel_body_pinned` | [lab_test_test_apa_sp1_1.py](../../artifacts/apa_sp1/gpu/lab_test_test_apa_sp1_1.py) |
| `tensor_cuda/tests/test_apa_sp1_reference.py::test_registration_and_original_bytes_pinned` | [lab_test_test_apa_sp1_reference.py](../../artifacts/apa_sp1/lab_test_test_apa_sp1_reference.py) |
| `tensor_cuda/tests/test_apa_sp2.py::test_all_supplied_kernel_bodies_sources_and_receipts_stay_pinned` | [lab_test_test_apa_sp2.py](../../artifacts/apa_sp2/lab_test_test_apa_sp2.py) |
| `tensor_cuda/tests/test_apa_sp2.py::test_complete_prediction_scoring_has_fixed_denominators_and_strict_crossings` | [lab_test_test_apa_sp2.py](../../artifacts/apa_sp2/lab_test_test_apa_sp2.py) |
| `tensor_cuda/tests/test_apa_sp2.py::test_freeze_pools_all_classes_before_use_and_refuses_replacement` | [lab_test_test_apa_sp2.py](../../artifacts/apa_sp2/lab_test_test_apa_sp2.py) |
| `tensor_cuda/tests/test_apa_sp2.py::test_runner_grid_crossings_missing_data_and_failed_exits` | [lab_test_test_apa_sp2.py](../../artifacts/apa_sp2/lab_test_test_apa_sp2.py) |
| `tensor_cuda/tests/test_apa_sp3.py::test_reporter_preserves_completed_decode_and_never_fills_missing_ppl` | [lab_test_test_apa_sp3.py](../../artifacts/apa_sp3/lab_test_test_apa_sp3.py) |
| `tensor_cuda/tests/test_apa_sp3_a5.py::test_a5_bridge_accepts_every_a4_kind_and_rejects_future_edit` | [lab_test_test_apa_sp3_a5.py](../../artifacts/apa_sp3/lab_test_test_apa_sp3_a5.py) |
| `tensor_cuda/tests/test_apa_sp3_a5.py::test_a5_new_receipt_rejects_changed_closure` | [lab_test_test_apa_sp3_a5.py](../../artifacts/apa_sp3/lab_test_test_apa_sp3_a5.py) |
| `tensor_cuda/tests/test_apa_sp3_a6.py::test_a6_bridge_all_old_kinds_future_edits_and_receipt_bytes` | [lab_test_test_apa_sp3_a6.py](../../artifacts/apa_sp3/lab_test_test_apa_sp3_a6.py) |
| `tensor_cuda/tests/test_apa_sp4g.py::test_kernel_bridge_exact_endpoint_and_unknown_changes_rejected` | [lab_test_test_apa_sp4g.py](../../artifacts/apa_sp4g/jobs/lab_test_test_apa_sp4g.py) |
| `tensor_cuda/tests/test_apa_sp4g.py::test_live_gemma_kq_cache_only_quantizes_new_rows` | [lab_test_test_apa_sp4g.py](../../artifacts/apa_sp4g/lab_test_test_apa_sp4g.py) |
| `tensor_cuda/tests/test_apa_sp4g_a4.py::test_a4_calibration_uses_actual_ppl_fraction_receipt` | [lab_test_test_apa_sp4g_a4.py](../../artifacts/apa_sp4g/jobs_a4/lab_test_test_apa_sp4g_a4.py) |
| `tensor_cuda/tests/test_apa_sp4g_a5.py::test_a5_completed_RED_accepted_without_waiving_gate` | [lab_test_test_apa_sp4g_a5.py](../../artifacts/apa_sp4g/jobs_a4/lab_test_test_apa_sp4g_a5.py) |
| `tensor_cuda/tests/test_apa_sp4g_a7.py::test_a7_registration_grid_rails_anchors_and_preservation` | [lab_test_test_apa_sp4g_a7.py](../../artifacts/apa_sp4g/lab_test_test_apa_sp4g_a7.py) |
| `tensor_cuda/tests/test_apa_spd1.py::test_grid_and_frozen_registration` | [lab_test_test_apa_spd1.py](../../artifacts/apa_spd1/lab_test_test_apa_spd1.py) |
| `tensor_cuda/tests/test_apa_sp3.py::test_every_preexisting_source_and_kernel_body_pinned` | [lab_test_test_apa_sp3.py](../../artifacts/apa_sp3/lab_test_test_apa_sp3.py) |
| `tensor_cuda/tests/test_apa_sp3.py::test_compiled_d96_flag_device_and_scalar_guards[7-11]` | [lab_test_test_apa_sp3.py](../../artifacts/apa_sp3/lab_test_test_apa_sp3.py) |
| `tensor_cuda/tests/test_apa_sp3.py::test_compiled_d96_flag_device_and_scalar_guards[1-4097]` | [lab_test_test_apa_sp3.py](../../artifacts/apa_sp3/lab_test_test_apa_sp3.py) |
| `tensor_cuda/tests/test_apa_sp4g.py::test_registration_and_all_preexisting_source_bytes_pinned` | [lab_test_test_apa_sp4g.py](../../artifacts/apa_sp4g/lab_test_test_apa_sp4g.py) |
| `tensor_cuda/tests/test_apa_sp4g.py::test_adapter_live_threshold_same_tensor_callsite_and_incremental_kq` | [lab_test_test_apa_sp4g.py](../../artifacts/apa_sp4g/lab_test_test_apa_sp4g.py) |
| `tensor_cuda/tests/test_apa_sp4g_a2.py::test_a2_source_pins_pre_branch_norm_rope_v_and_scale` | [lab_test_test_apa_sp4g_a2.py](../../artifacts/apa_sp4g/lab_test_test_apa_sp4g_a2.py) |
| `tensor_cuda/tests/test_apa_sp4g_a2.py::test_a2_registration_precedes_edits_and_a1_receipts_closures_preserved` | [lab_test_test_apa_sp4g_a2.py](../../artifacts/apa_sp4g/lab_test_test_apa_sp4g_a2.py) |
| `tensor_cuda/tests/test_apa_p1f2_cpu.py::test_r6_compile_probe_fails_on_the_base_tree_and_compiles_after` | [lab_test_test_apa_p1f2_cpu.py](../../artifacts/apa_p1f2/lab_test_test_apa_p1f2_cpu.py) |
| `tensor_cuda/tests/test_apa_sp3.py::test_g0_determinism_rail_rejects_bad_repeats[A_miss]` | [lab_test_test_apa_sp3.py](../../artifacts/apa_sp3/lab_test_test_apa_sp3.py) |
| `tensor_cuda/tests/test_apa_sp3.py::test_g0_determinism_rail_rejects_bad_repeats[B_miss]` | [lab_test_test_apa_sp3.py](../../artifacts/apa_sp3/lab_test_test_apa_sp3.py) |
| `tensor_cuda/tests/test_apa_sp3.py::test_g0_determinism_rail_rejects_bad_repeats[missing_targets]` | [lab_test_test_apa_sp3.py](../../artifacts/apa_sp3/lab_test_test_apa_sp3.py) |
| `tensor_cuda/tests/test_apa_sp3.py::test_g0_determinism_rail_rejects_bad_repeats[nan]` | [lab_test_test_apa_sp3.py](../../artifacts/apa_sp3/lab_test_test_apa_sp3.py) |
| `tensor_cuda/tests/test_apa_sp3.py::test_g0_determinism_rail_rejects_bad_repeats[same_process]` | [lab_test_test_apa_sp3.py](../../artifacts/apa_sp3/lab_test_test_apa_sp3.py) |
| `tensor_cuda/tests/test_apa_sp3.py::test_g0_determinism_rail_rejects_bad_repeats[wrong_targets]` | [lab_test_test_apa_sp3.py](../../artifacts/apa_sp3/lab_test_test_apa_sp3.py) |
| `tensor_cuda/tests/test_apa_sp3.py::test_g0_fresh_repeats_accept_and_b_minus_a_is_prediction_only` | [lab_test_test_apa_sp3.py](../../artifacts/apa_sp3/lab_test_test_apa_sp3.py) |
| `tensor_cuda/tests/test_apa_sp3.py::test_protocol2_every_ppl_arm_uses_identical_feeding[1024-A]` | [lab_test_test_apa_sp3.py](../../artifacts/apa_sp3/lab_test_test_apa_sp3.py) |
| `tensor_cuda/tests/test_apa_sp3.py::test_protocol2_every_ppl_arm_uses_identical_feeding[1024-B]` | [lab_test_test_apa_sp3.py](../../artifacts/apa_sp3/lab_test_test_apa_sp3.py) |
| `tensor_cuda/tests/test_apa_sp3.py::test_protocol2_every_ppl_arm_uses_identical_feeding[1024-C]` | [lab_test_test_apa_sp3.py](../../artifacts/apa_sp3/lab_test_test_apa_sp3.py) |
| `tensor_cuda/tests/test_apa_sp3.py::test_protocol2_every_ppl_arm_uses_identical_feeding[1024-D]` | [lab_test_test_apa_sp3.py](../../artifacts/apa_sp3/lab_test_test_apa_sp3.py) |
| `tensor_cuda/tests/test_apa_sp3.py::test_protocol2_every_ppl_arm_uses_identical_feeding[1024-E]` | [lab_test_test_apa_sp3.py](../../artifacts/apa_sp3/lab_test_test_apa_sp3.py) |
| `tensor_cuda/tests/test_apa_sp3.py::test_protocol2_every_ppl_arm_uses_identical_feeding[8192-A]` | [lab_test_test_apa_sp3.py](../../artifacts/apa_sp3/lab_test_test_apa_sp3.py) |
| `tensor_cuda/tests/test_apa_sp3.py::test_protocol2_every_ppl_arm_uses_identical_feeding[8192-B]` | [lab_test_test_apa_sp3.py](../../artifacts/apa_sp3/lab_test_test_apa_sp3.py) |
| `tensor_cuda/tests/test_apa_sp3.py::test_protocol2_every_ppl_arm_uses_identical_feeding[8192-C]` | [lab_test_test_apa_sp3.py](../../artifacts/apa_sp3/lab_test_test_apa_sp3.py) |
| `tensor_cuda/tests/test_apa_sp3.py::test_protocol2_every_ppl_arm_uses_identical_feeding[8192-D]` | [lab_test_test_apa_sp3.py](../../artifacts/apa_sp3/lab_test_test_apa_sp3.py) |
| `tensor_cuda/tests/test_apa_sp3.py::test_protocol2_every_ppl_arm_uses_identical_feeding[8192-E]` | [lab_test_test_apa_sp3.py](../../artifacts/apa_sp3/lab_test_test_apa_sp3.py) |
| `tensor_cuda/tests/test_apa_sp3.py::test_protocol2_registered_complete_stream_and_bos` | [lab_test_test_apa_sp3.py](../../artifacts/apa_sp3/lab_test_test_apa_sp3.py) |
| `tensor_cuda/tests/test_apa_sp3.py::test_protocol2_semantic_stream_and_scoring_guards_red[dtype]` | [lab_test_test_apa_sp3.py](../../artifacts/apa_sp3/lab_test_test_apa_sp3.py) |
| `tensor_cuda/tests/test_apa_sp3.py::test_protocol2_semantic_stream_and_scoring_guards_red[rank]` | [lab_test_test_apa_sp3.py](../../artifacts/apa_sp3/lab_test_test_apa_sp3.py) |
| `tensor_cuda/tests/test_apa_sp3.py::test_protocol2_semantic_stream_and_scoring_guards_red[scoring]` | [lab_test_test_apa_sp3.py](../../artifacts/apa_sp3/lab_test_test_apa_sp3.py) |
| `tensor_cuda/tests/test_apa_sp3.py::test_protocol2_semantic_stream_and_scoring_guards_red[short]` | [lab_test_test_apa_sp3.py](../../artifacts/apa_sp3/lab_test_test_apa_sp3.py) |
| `tensor_cuda/tests/test_apa_sp3.py::test_protocol2_semantic_stream_and_scoring_guards_red[vocabulary]` | [lab_test_test_apa_sp3.py](../../artifacts/apa_sp3/lab_test_test_apa_sp3.py) |
| `tensor_cuda/tests/test_apa_sp3.py::test_protocol2_wrong_stream_sha_red[canonical_bytes]` | [lab_test_test_apa_sp3.py](../../artifacts/apa_sp3/lab_test_test_apa_sp3.py) |
| `tc_signal/tests/test_fix2_findings.py::test_n2_native_ck_census_refuses_without_ubsan_diagnostics` | [lab_test_test_fix2_findings.py](../../artifacts/p1t_fix2/lab_test_test_fix2_findings.py) |
| `tc_signal/tests/test_fix2_findings.py::test_n3_native_real_allocation_failure_sweep_never_terminates` | [lab_test_test_fix2_findings.py](../../artifacts/p1t_fix2/lab_test_test_fix2_findings.py) |
| `tc_signal/tests/test_fix3_findings.py::test_fix3_v302_native_byte_accounting_overflow_safe[accounting]` | [lab_test_test_fix3_findings.py](../../artifacts/p1t_fix3/lab_test_test_fix3_findings.py) |
| `tc_signal/tests/test_fix3_findings.py::test_fix3_v302_native_byte_accounting_overflow_safe[dtor]` | [lab_test_test_fix3_findings.py](../../artifacts/p1t_fix3/lab_test_test_fix3_findings.py) |
| `tc_signal/tests/test_fix6_findings.py::test_fix6_v601_release_started_after_synchronize_began_is_not_waited_for` | [lab_test_test_fix6_findings.py](../../artifacts/p1t_fix6/lab_test_test_fix6_findings.py) |
| `tc_signal/tests/test_fix6_findings.py::test_fix6_v603_drain_failure_survives_a_message_allocation_failure_host_trace[query]` | [lab_test_test_fix6_findings.py](../../artifacts/p1t_fix6/lab_test_test_fix6_findings.py) |
| `tc_signal/tests/test_fix6_findings.py::test_fix6_v603_drain_failure_survives_a_message_allocation_failure_host_trace[sync]` | [lab_test_test_fix6_findings.py](../../artifacts/p1t_fix6/lab_test_test_fix6_findings.py) |
| `tc_signal/tests/test_fix6_findings.py::test_fix6_v603_drain_failure_survives_a_message_allocation_failure_host_trace[device]` | [lab_test_test_fix6_findings.py](../../artifacts/p1t_fix6/lab_test_test_fix6_findings.py) |
| `tc_signal/tests/test_fix7_findings.py::test_fix7_v702_query_failure_after_a_successful_sync_names_cudaEventQuery[plain]` | [lab_test_test_fix7_findings.py](../../artifacts/p1t_fix7/lab_test_test_fix7_findings.py) |
| `tc_signal/tests/test_fix7_findings.py::test_fix7_v702_query_failure_after_a_successful_sync_names_cudaEventQuery[message_oom]` | [lab_test_test_fix7_findings.py](../../artifacts/p1t_fix7/lab_test_test_fix7_findings.py) |
| `tc_signal/tests/test_fix7_findings.py::test_fix7_v702_sync_failure_names_cudaStreamSynchronize[plain]` | [lab_test_test_fix7_findings.py](../../artifacts/p1t_fix7/lab_test_test_fix7_findings.py) |
| `tc_signal/tests/test_fix7_findings.py::test_fix7_v702_sync_failure_names_cudaStreamSynchronize[message_oom]` | [lab_test_test_fix7_findings.py](../../artifacts/p1t_fix7/lab_test_test_fix7_findings.py) |
| `tc_signal/tests/test_fix7_findings.py::test_fix7_v702_sync_and_query_failures_are_each_named_once[plain]` | [lab_test_test_fix7_findings.py](../../artifacts/p1t_fix7/lab_test_test_fix7_findings.py) |
| `tc_signal/tests/test_fix7_findings.py::test_fix7_v702_sync_and_query_failures_are_each_named_once[message_oom]` | [lab_test_test_fix7_findings.py](../../artifacts/p1t_fix7/lab_test_test_fix7_findings.py) |
| `tc_signal/tests/test_fix7_findings.py::test_fix7_v702_spill_failure_names_its_device[plain]` | [lab_test_test_fix7_findings.py](../../artifacts/p1t_fix7/lab_test_test_fix7_findings.py) |
| `tc_signal/tests/test_fix7_findings.py::test_fix7_v702_spill_failure_names_its_device[message_oom]` | [lab_test_test_fix7_findings.py](../../artifacts/p1t_fix7/lab_test_test_fix7_findings.py) |
| `tc_signal/tests/test_fix7_findings.py::test_fix7_v702_current_device_query_failure_names_cudaGetDevice_and_no_device[plain]` | [lab_test_test_fix7_findings.py](../../artifacts/p1t_fix7/lab_test_test_fix7_findings.py) |
| `tc_signal/tests/test_fix7_findings.py::test_fix7_v702_current_device_query_failure_names_cudaGetDevice_and_no_device[message_oom]` | [lab_test_test_fix7_findings.py](../../artifacts/p1t_fix7/lab_test_test_fix7_findings.py) |
| `tc_signal/tests/test_fix7_findings.py::test_fix7_sweep_j_guard_switch_failure_names_cudaSetDevice_not_the_sync[plain]` | [lab_test_test_fix7_findings.py](../../artifacts/p1t_fix7/lab_test_test_fix7_findings.py) |
| `tc_signal/tests/test_fix7_findings.py::test_fix7_sweep_j_guard_switch_failure_names_cudaSetDevice_not_the_sync[message_oom]` | [lab_test_test_fix7_findings.py](../../artifacts/p1t_fix7/lab_test_test_fix7_findings.py) |
| `tc_signal/tests/test_fix7_findings.py::test_fix7_sweep_j_guard_read_failure_names_cudaGetDevice_not_the_sync[plain]` | [lab_test_test_fix7_findings.py](../../artifacts/p1t_fix7/lab_test_test_fix7_findings.py) |
| `tc_signal/tests/test_fix7_findings.py::test_fix7_sweep_j_guard_read_failure_names_cudaGetDevice_not_the_sync[message_oom]` | [lab_test_test_fix7_findings.py](../../artifacts/p1t_fix7/lab_test_test_fix7_findings.py) |
| `tc_signal/tests/test_fix7_findings.py::test_fix7_sweep_j_bound_drain_names_one_consistent_first_failure` | [lab_test_test_fix7_findings.py](../../artifacts/p1t_fix7/lab_test_test_fix7_findings.py) |
| `tc_signal/tests/test_fix7_findings.py::test_fix7_sweep_j_fallback_sync_failure_and_record_failure_are_named` | [lab_test_test_fix7_findings.py](../../artifacts/p1t_fix7/lab_test_test_fix7_findings.py) |
| `tc_signal/tests/test_fix7_findings.py::test_fix7_sweep_j_record_guard_failure_names_cudaSetDevice_not_cudaEventRecord` | [lab_test_test_fix7_findings.py](../../artifacts/p1t_fix7/lab_test_test_fix7_findings.py) |
| `tc_signal/tests/test_fix7_findings.py::test_fix7_sweep_j_event_destroy_failure_is_named` | [lab_test_test_fix7_findings.py](../../artifacts/p1t_fix7/lab_test_test_fix7_findings.py) |
| `tc_signal/tests/test_fix7_findings.py::test_fix7_sweep_j_destroy_guard_failure_names_cudaSetDevice_not_cudaEventDestroy` | [lab_test_test_fix7_findings.py](../../artifacts/p1t_fix7/lab_test_test_fix7_findings.py) |
| `tc_signal/tests/test_fix7_findings.py::test_fix7_sweep_j_failures_beyond_the_report_capacity_are_counted_not_mislabelled` | [lab_test_test_fix7_findings.py](../../artifacts/p1t_fix7/lab_test_test_fix7_findings.py) |
| `tc_signal/tests/test_fix7_findings.py::test_fix7_sweep_j_a_pending_error_says_its_call_and_device_are_unknown` | [lab_test_test_fix7_findings.py](../../artifacts/p1t_fix7/lab_test_test_fix7_findings.py) |
| `tc_signal/tests/test_fix7_findings.py::test_fix7_sweep_j_event_creation_guard_failure_names_cudaSetDevice` | [lab_test_test_fix7_findings.py](../../artifacts/p1t_fix7/lab_test_test_fix7_findings.py) |
| `tc_signal/tests/test_fix8_findings.py::test_fix8_v801_failed_marker_call_is_reported_once_naming_call_purpose_device[create-plain]` | [lab_test_test_fix8_findings.py](../../artifacts/p1t_fix8/lab_test_test_fix8_findings.py) |
| `tc_signal/tests/test_fix8_findings.py::test_fix8_v801_failed_marker_call_is_reported_once_naming_call_purpose_device[record-plain]` | [lab_test_test_fix8_findings.py](../../artifacts/p1t_fix8/lab_test_test_fix8_findings.py) |
| `tc_signal/tests/test_fix8_findings.py::test_fix8_v801_failed_marker_call_is_reported_once_naming_call_purpose_device[query-plain]` | [lab_test_test_fix8_findings.py](../../artifacts/p1t_fix8/lab_test_test_fix8_findings.py) |
| `tc_signal/tests/test_fix8_findings.py::test_fix8_v801_failed_marker_call_is_reported_once_naming_call_purpose_device[destroy-plain]` | [lab_test_test_fix8_findings.py](../../artifacts/p1t_fix8/lab_test_test_fix8_findings.py) |
| `tc_signal/tests/test_fix8_findings.py::test_fix8_v801_failed_marker_call_is_reported_once_naming_call_purpose_device[create-oom]` | [lab_test_test_fix8_findings.py](../../artifacts/p1t_fix8/lab_test_test_fix8_findings.py) |
| `tc_signal/tests/test_fix8_findings.py::test_fix8_v801_failed_marker_call_is_reported_once_naming_call_purpose_device[record-oom]` | [lab_test_test_fix8_findings.py](../../artifacts/p1t_fix8/lab_test_test_fix8_findings.py) |
| `tc_signal/tests/test_fix8_findings.py::test_fix8_v801_failed_marker_call_is_reported_once_naming_call_purpose_device[query-oom]` | [lab_test_test_fix8_findings.py](../../artifacts/p1t_fix8/lab_test_test_fix8_findings.py) |
| `tc_signal/tests/test_fix8_findings.py::test_fix8_v801_failed_marker_call_is_reported_once_naming_call_purpose_device[destroy-oom]` | [lab_test_test_fix8_findings.py](../../artifacts/p1t_fix8/lab_test_test_fix8_findings.py) |
| `tc_signal/tests/test_fix8_findings.py::test_fix8_v801_finished_is_printed_only_after_proof` | [lab_test_test_fix8_findings.py](../../artifacts/p1t_fix8/lab_test_test_fix8_findings.py) |
| `tc_signal/tests/test_fix8_findings.py::test_fix8_v801_healthy_marker_writes_no_failure` | [lab_test_test_fix8_findings.py](../../artifacts/p1t_fix8/lab_test_test_fix8_findings.py) |
| `tc_signal/tests/test_fix8_findings.py::test_fix8_sweep_k_acquire_event_failure_survives_its_report_allocation_failure` | [lab_test_test_fix8_findings.py](../../artifacts/p1t_fix8/lab_test_test_fix8_findings.py) |
| `tc_signal/tests/test_fix8_findings.py::test_fix8_sweep_k_raise_helpers_consume_only_after_their_report_exists[launch]` | [lab_test_test_fix8_findings.py](../../artifacts/p1t_fix8/lab_test_test_fix8_findings.py) |
| `tc_signal/tests/test_fix8_findings.py::test_fix8_sweep_k_raise_helpers_consume_only_after_their_report_exists[cublas]` | [lab_test_test_fix8_findings.py](../../artifacts/p1t_fix8/lab_test_test_fix8_findings.py) |
| `tc_signal/tests/test_fix8_findings.py::test_fix8_sweep_k_raise_helpers_consume_only_after_their_report_exists[call]` | [lab_test_test_fix8_findings.py](../../artifacts/p1t_fix8/lab_test_test_fix8_findings.py) |
| `tc_signal/tests/test_fix8_findings.py::test_fix8_sweep_k_raise_helpers_consume_only_after_their_report_exists[cuda]` | [lab_test_test_fix8_findings.py](../../artifacts/p1t_fix8/lab_test_test_fix8_findings.py) |

## Unresolved IDs

- `tc_signal/tests/test_lstm.py::test_lstm_real_fixture[real-text_encoder__lstms.0__LSTM/short_07]` (tc_signal/tests/test_lstm.py:160-185). Reads external data, so rules 1, 2 and 5 do not apply. The pin belongs to a separate test. An absent manifest produces an empty parameter list and pytest skips the placeholder. The real IDs have no fixture-specific skip and do not error when the root is absent. Rules 3 and 4 therefore do not fit.
- `tc_signal/tests/test_lstm.py::test_lstm_real_fixture[real-text_encoder__lstms.0__LSTM/max_1]` (tc_signal/tests/test_lstm.py:160-185). Reads external data, so rules 1, 2 and 5 do not apply. The pin belongs to a separate test. An absent manifest produces an empty parameter list and pytest skips the placeholder. The real IDs have no fixture-specific skip and do not error when the root is absent. Rules 3 and 4 therefore do not fit.
- `tc_signal/tests/test_lstm.py::test_lstm_real_fixture[real-text_encoder__lstms.2__LSTM/short_07]` (tc_signal/tests/test_lstm.py:160-185). Reads external data, so rules 1, 2 and 5 do not apply. The pin belongs to a separate test. An absent manifest produces an empty parameter list and pytest skips the placeholder. The real IDs have no fixture-specific skip and do not error when the root is absent. Rules 3 and 4 therefore do not fit.
- `tc_signal/tests/test_lstm.py::test_lstm_real_fixture[real-text_encoder__lstms.2__LSTM/max_1]` (tc_signal/tests/test_lstm.py:160-185). Reads external data, so rules 1, 2 and 5 do not apply. The pin belongs to a separate test. An absent manifest produces an empty parameter list and pytest skips the placeholder. The real IDs have no fixture-specific skip and do not error when the root is absent. Rules 3 and 4 therefore do not fit.
- `tc_signal/tests/test_lstm.py::test_lstm_real_fixture[real-text_encoder__lstms.4__LSTM/short_07]` (tc_signal/tests/test_lstm.py:160-185). Reads external data, so rules 1, 2 and 5 do not apply. The pin belongs to a separate test. An absent manifest produces an empty parameter list and pytest skips the placeholder. The real IDs have no fixture-specific skip and do not error when the root is absent. Rules 3 and 4 therefore do not fit.
- `tc_signal/tests/test_lstm.py::test_lstm_real_fixture[real-text_encoder__lstms.4__LSTM/max_1]` (tc_signal/tests/test_lstm.py:160-185). Reads external data, so rules 1, 2 and 5 do not apply. The pin belongs to a separate test. An absent manifest produces an empty parameter list and pytest skips the placeholder. The real IDs have no fixture-specific skip and do not error when the root is absent. Rules 3 and 4 therefore do not fit.
- `tc_signal/tests/test_lstm.py::test_lstm_real_fixture[real-lstm__LSTM/short_07]` (tc_signal/tests/test_lstm.py:160-185). Reads external data, so rules 1, 2 and 5 do not apply. The pin belongs to a separate test. An absent manifest produces an empty parameter list and pytest skips the placeholder. The real IDs have no fixture-specific skip and do not error when the root is absent. Rules 3 and 4 therefore do not fit.
- `tc_signal/tests/test_lstm.py::test_lstm_real_fixture[real-lstm__LSTM/max_1]` (tc_signal/tests/test_lstm.py:160-185). Reads external data, so rules 1, 2 and 5 do not apply. The pin belongs to a separate test. An absent manifest produces an empty parameter list and pytest skips the placeholder. The real IDs have no fixture-specific skip and do not error when the root is absent. Rules 3 and 4 therefore do not fit.
- `tc_signal/tests/test_lstm.py::test_lstm_real_fixture[real-shared__LSTM/short_07]` (tc_signal/tests/test_lstm.py:160-185). Reads external data, so rules 1, 2 and 5 do not apply. The pin belongs to a separate test. An absent manifest produces an empty parameter list and pytest skips the placeholder. The real IDs have no fixture-specific skip and do not error when the root is absent. Rules 3 and 4 therefore do not fit.
- `tc_signal/tests/test_lstm.py::test_lstm_real_fixture[real-shared__LSTM/max_1]` (tc_signal/tests/test_lstm.py:160-185). Reads external data, so rules 1, 2 and 5 do not apply. The pin belongs to a separate test. An absent manifest produces an empty parameter list and pytest skips the placeholder. The real IDs have no fixture-specific skip and do not error when the root is absent. Rules 3 and 4 therefore do not fit.
- `tc_signal/tests/test_lstm.py::test_lstm_real_fixture[real-text_encoder__lstm__LSTM/short_07]` (tc_signal/tests/test_lstm.py:160-185). Reads external data, so rules 1, 2 and 5 do not apply. The pin belongs to a separate test. An absent manifest produces an empty parameter list and pytest skips the placeholder. The real IDs have no fixture-specific skip and do not error when the root is absent. Rules 3 and 4 therefore do not fit.
- `tc_signal/tests/test_lstm.py::test_lstm_real_fixture[real-text_encoder__lstm__LSTM/max_1]` (tc_signal/tests/test_lstm.py:160-185). Reads external data, so rules 1, 2 and 5 do not apply. The pin belongs to a separate test. An absent manifest produces an empty parameter list and pytest skips the placeholder. The real IDs have no fixture-specific skip and do not error when the root is absent. Rules 3 and 4 therefore do not fit.

## Every fresh ID

| ID | Rule | Class |
| --- | ---: | --- |
| `tensor_cuda/tests/test_apa_sp3.py::test_every_preexisting_source_and_kernel_body_pinned` | 2 | retire-to-lab |
| `tensor_cuda/tests/test_apa_sp3.py::test_compiled_d96_flag_device_and_scalar_guards[7-11]` | 2 | retire-to-lab |
| `tensor_cuda/tests/test_apa_sp3.py::test_compiled_d96_flag_device_and_scalar_guards[1-4097]` | 2 | retire-to-lab |
| `tensor_cuda/tests/test_apa_sp4g.py::test_registration_and_all_preexisting_source_bytes_pinned` | 2 | retire-to-lab |
| `tensor_cuda/tests/test_apa_sp4g.py::test_adapter_live_threshold_same_tensor_callsite_and_incremental_kq` | 2 | retire-to-lab |
| `tensor_cuda/tests/test_apa_sp4g_a2.py::test_a2_source_pins_pre_branch_norm_rope_v_and_scale` | 2 | retire-to-lab |
| `tensor_cuda/tests/test_apa_sp4g_a2.py::test_a2_registration_precedes_edits_and_a1_receipts_closures_preserved` | 2 | retire-to-lab |
| `tensor_cuda/tests/test_apa_p1f1_cpu.py::test_r9_non_packed_module_raises_clear_error_before_allocating` | 5 | rewrite |
| `tensor_cuda/tests/test_apa_p1f2_cpu.py::test_r6_compile_probe_fails_on_the_base_tree_and_compiles_after` | 5 | retire-to-lab |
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
| `tensor_cuda/tests/test_bwd_r1_core.py::test_core_broadcast_gradients[kokoro-add]` | 3 | already-ok (external pinned fixture) |
| `tensor_cuda/tests/test_bwd_r1_core.py::test_core_broadcast_gradients[kokoro-mul]` | 3 | already-ok (external pinned fixture) |
| `tensor_cuda/tests/test_bwd_r1_core.py::test_core_broadcast_gradients[kokoro-div]` | 3 | already-ok (external pinned fixture) |
| `tensor_cuda/tests/test_bwd_r1_core.py::test_core_leaky_additional_shapes[0p1]` | 3 | already-ok (external pinned fixture) |
| `tensor_cuda/tests/test_bwd_r1_core.py::test_core_leaky_additional_shapes[0p01]` | 3 | already-ok (external pinned fixture) |
| `tensor_cuda/tests/test_bwd_r1_core.py::test_core_leaky_additional_shapes[capture]` | 3 | already-ok (external pinned fixture) |
| `tensor_cuda/tests/test_bwd_r1_matmul.py::test_gpu_matmul_repeat_five[kokoro_largest]` | 3 | already-ok (external pinned fixture) |
| `tensor_cuda/tests/test_bwd_r1_matmul.py::test_gpu_matmul_repeat_five[kokoro_split_k]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_lstm.py::test_lstm_fixture_manifest` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_lstm.py::test_lstm_real_fixture[real-text_encoder__lstms.0__LSTM/short_07]` | 6 | unresolved |
| `tc_signal/tests/test_lstm.py::test_lstm_real_fixture[real-text_encoder__lstms.0__LSTM/max_1]` | 6 | unresolved |
| `tc_signal/tests/test_lstm.py::test_lstm_real_fixture[real-text_encoder__lstms.2__LSTM/short_07]` | 6 | unresolved |
| `tc_signal/tests/test_lstm.py::test_lstm_real_fixture[real-text_encoder__lstms.2__LSTM/max_1]` | 6 | unresolved |
| `tc_signal/tests/test_lstm.py::test_lstm_real_fixture[real-text_encoder__lstms.4__LSTM/short_07]` | 6 | unresolved |
| `tc_signal/tests/test_lstm.py::test_lstm_real_fixture[real-text_encoder__lstms.4__LSTM/max_1]` | 6 | unresolved |
| `tc_signal/tests/test_lstm.py::test_lstm_real_fixture[real-lstm__LSTM/short_07]` | 6 | unresolved |
| `tc_signal/tests/test_lstm.py::test_lstm_real_fixture[real-lstm__LSTM/max_1]` | 6 | unresolved |
| `tc_signal/tests/test_lstm.py::test_lstm_real_fixture[real-shared__LSTM/short_07]` | 6 | unresolved |
| `tc_signal/tests/test_lstm.py::test_lstm_real_fixture[real-shared__LSTM/max_1]` | 6 | unresolved |
| `tc_signal/tests/test_lstm.py::test_lstm_real_fixture[real-text_encoder__lstm__LSTM/short_07]` | 6 | unresolved |
| `tc_signal/tests/test_lstm.py::test_lstm_real_fixture[real-text_encoder__lstm__LSTM/max_1]` | 6 | unresolved |
| `tc_signal/tests/test_bwd_r2_fd.py::test_host_kokoro_fd[upsample_nearest1d]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r2_fd.py::test_host_kokoro_fd[reflection_pad1d]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r2_fd.py::test_host_kokoro_fd[instance_norm1d]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r2_fd.py::test_host_kokoro_fd[adain]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r2_fd.py::test_gpu_candidate_fd[upsample_nearest1d-small1]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r2_fd.py::test_gpu_candidate_fd[upsample_nearest1d-kokoro]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r2_fd.py::test_gpu_candidate_fd[reflection_pad1d-small1]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r2_fd.py::test_gpu_candidate_fd[reflection_pad1d-kokoro]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r2_fd.py::test_gpu_candidate_fd[instance_norm1d-small1]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r2_fd.py::test_gpu_candidate_fd[instance_norm1d-kokoro]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r2_fd.py::test_gpu_candidate_fd[adain-small1]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r2_fd.py::test_gpu_candidate_fd[adain-kokoro]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r2_numeric.py::test_gpu_voice_vjps[bp1-upsample_nearest1d-small1]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r2_numeric.py::test_gpu_voice_vjps[bp1-upsample_nearest1d-small2]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r2_numeric.py::test_gpu_voice_vjps[bp1-upsample_nearest1d-small3]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r2_numeric.py::test_gpu_voice_vjps[bp1-upsample_nearest1d-kokoro]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r2_numeric.py::test_gpu_voice_vjps[bp1-reflection_pad1d-small1]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r2_numeric.py::test_gpu_voice_vjps[bp1-reflection_pad1d-small2]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r2_numeric.py::test_gpu_voice_vjps[bp1-reflection_pad1d-small3]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r2_numeric.py::test_gpu_voice_vjps[bp1-reflection_pad1d-kokoro]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r2_numeric.py::test_gpu_voice_vjps[bp1-instance_norm1d-small1]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r2_numeric.py::test_gpu_voice_vjps[bp1-instance_norm1d-small2]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r2_numeric.py::test_gpu_voice_vjps[bp1-instance_norm1d-small3]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r2_numeric.py::test_gpu_voice_vjps[bp1-instance_norm1d-kokoro]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r2_numeric.py::test_gpu_voice_vjps[bp1-adain-small1]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r2_numeric.py::test_gpu_voice_vjps[bp1-adain-small2]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r2_numeric.py::test_gpu_voice_vjps[bp1-adain-small3]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r2_numeric.py::test_gpu_voice_vjps[bp1-adain-kokoro]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r2_numeric.py::test_gpu_voice_vjps[bp2-instance_norm1d-c128]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r2_numeric.py::test_gpu_voice_vjps[bp2-instance_norm1d-c256]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r2_numeric.py::test_gpu_voice_vjps[bp2-instance_norm1d-c512]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r2_numeric.py::test_gpu_voice_vjps[bp2-instance_norm1d-c514]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r2_numeric.py::test_gpu_voice_vjps[bp2-instance_norm1d-c1024]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r2_numeric.py::test_gpu_voice_vjps[bp2-instance_norm1d-c1090]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r2_numeric.py::test_gpu_voice_vjps[bp2-adain-c128]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r2_numeric.py::test_gpu_voice_vjps[bp2-adain-c256]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r2_numeric.py::test_gpu_voice_vjps[bp2-adain-c512]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r2_numeric.py::test_gpu_voice_vjps[bp2-adain-c514]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r2_numeric.py::test_gpu_voice_vjps[bp2-adain-c1024]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r2_numeric.py::test_gpu_voice_vjps[bp2-adain-c1090]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r2_repeat.py::test_gpu_grad_bytes[upsample_nearest1d]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r2_repeat.py::test_gpu_grad_bytes[reflection_pad1d]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r2_repeat.py::test_gpu_grad_bytes[instance_norm1d]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r2_repeat.py::test_gpu_grad_bytes[adain]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_fd.py::test_host_fd_key[bp1-conv1d_small3]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_fd.py::test_host_fd_key[bp1-conv_transpose1d_small3]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_fd.py::test_host_fd_key[bp2-conv1d_12]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_fd.py::test_host_fd_key[bp2-conv_transpose1d_01]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_fd.py::test_gpu_fd_candidate[bp1-conv1d_small3]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_fd.py::test_gpu_fd_candidate[bp1-conv_transpose1d_small3]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_fd.py::test_gpu_fd_candidate[bp2-conv1d_12]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_fd.py::test_gpu_fd_candidate[bp2-conv_transpose1d_01]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_numeric.py::test_gpu_bp1[conv1d_small1]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_numeric.py::test_gpu_bp1[conv1d_small2]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_numeric.py::test_gpu_bp1[conv1d_small3]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_numeric.py::test_gpu_bp1[conv1d_kokoro]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_numeric.py::test_gpu_bp1[conv_transpose1d_small1]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_numeric.py::test_gpu_bp1[conv_transpose1d_small2]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_numeric.py::test_gpu_bp1[conv_transpose1d_small3]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_numeric.py::test_gpu_bp1[conv_transpose1d_kokoro]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_numeric.py::test_gpu_bp1[tail_conv_transpose_real_small1]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_numeric.py::test_gpu_bp1[tail_conv_transpose_real_small2]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_numeric.py::test_gpu_bp1[tail_conv_transpose_real_small3]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_numeric.py::test_gpu_bp1[tail_conv_transpose_real_kokoro]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_numeric.py::test_gpu_bp1[tail_conv_transpose_imag_small1]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_numeric.py::test_gpu_bp1[tail_conv_transpose_imag_small2]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_numeric.py::test_gpu_bp1[tail_conv_transpose_imag_small3]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_numeric.py::test_gpu_bp1[tail_conv_transpose_imag_kokoro]` | 3 | already-ok (external pinned fixture) |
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
| `tc_signal/tests/test_bwd_r3_numeric.py::test_gpu_biasless[conv1d_small1]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_numeric.py::test_gpu_biasless[conv1d_small2]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_numeric.py::test_gpu_biasless[conv1d_small3]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_numeric.py::test_gpu_biasless[conv_transpose1d_small1]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_numeric.py::test_gpu_biasless[conv_transpose1d_small2]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_numeric.py::test_gpu_biasless[conv_transpose1d_small3]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_numeric.py::test_gpu_biasless[tail_conv_transpose_real_small1]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_numeric.py::test_gpu_biasless[tail_conv_transpose_real_small2]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_numeric.py::test_gpu_biasless[tail_conv_transpose_real_small3]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_numeric.py::test_gpu_biasless[tail_conv_transpose_imag_small1]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_numeric.py::test_gpu_biasless[tail_conv_transpose_imag_small2]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_numeric.py::test_gpu_biasless[tail_conv_transpose_imag_small3]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_runtime.py::test_gpu_repeat[bp2-conv_transpose1d_02]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_runtime.py::test_gpu_repeat[bp2-conv_transpose1d_01]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_runtime.py::test_gpu_repeat[bp1-tail_conv_transpose_real_kokoro]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_runtime.py::test_gpu_memory_and_runtime[xwb-bp1-conv1d_kokoro]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_runtime.py::test_gpu_memory_and_runtime[xwb-bp2-conv1d_06]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_runtime.py::test_gpu_memory_and_runtime[xwb-bp2-conv1d_12]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_runtime.py::test_gpu_memory_and_runtime[xwb-bp2-conv1d_23]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_runtime.py::test_gpu_memory_and_runtime[xwb-bp1-conv_transpose1d_kokoro]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_runtime.py::test_gpu_memory_and_runtime[xwb-bp2-conv_transpose1d_03]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_runtime.py::test_gpu_memory_and_runtime[xwb-bp2-conv_transpose1d_01]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_runtime.py::test_gpu_memory_and_runtime[xwb-bp1-tail_conv_transpose_real_kokoro]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_runtime.py::test_gpu_memory_and_runtime[x-bp1-conv1d_kokoro]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_runtime.py::test_gpu_memory_and_runtime[x-bp2-conv1d_06]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_runtime.py::test_gpu_memory_and_runtime[x-bp2-conv1d_12]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_runtime.py::test_gpu_memory_and_runtime[x-bp2-conv1d_23]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_runtime.py::test_gpu_memory_and_runtime[x-bp1-conv_transpose1d_kokoro]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_runtime.py::test_gpu_memory_and_runtime[x-bp2-conv_transpose1d_03]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_runtime.py::test_gpu_memory_and_runtime[x-bp2-conv_transpose1d_01]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_runtime.py::test_gpu_memory_and_runtime[x-bp1-tail_conv_transpose_real_kokoro]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_runtime.py::test_gpu_memory_and_runtime[w-bp1-conv1d_kokoro]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_runtime.py::test_gpu_memory_and_runtime[w-bp2-conv1d_06]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_runtime.py::test_gpu_memory_and_runtime[w-bp2-conv1d_12]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_runtime.py::test_gpu_memory_and_runtime[w-bp2-conv1d_23]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_runtime.py::test_gpu_memory_and_runtime[w-bp1-conv_transpose1d_kokoro]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_runtime.py::test_gpu_memory_and_runtime[w-bp2-conv_transpose1d_03]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_runtime.py::test_gpu_memory_and_runtime[w-bp2-conv_transpose1d_01]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r3_runtime.py::test_gpu_memory_and_runtime[w-bp1-tail_conv_transpose_real_kokoro]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r4b_public_conv_backward.py::test_gpu_public_bp1[conv1d_small1]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r4b_public_conv_backward.py::test_gpu_public_bp1[conv1d_small2]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r4b_public_conv_backward.py::test_gpu_public_bp1[conv1d_small3]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r4b_public_conv_backward.py::test_gpu_public_bp1[conv1d_kokoro]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r4b_public_conv_backward.py::test_gpu_public_bp1[conv_transpose1d_small1]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r4b_public_conv_backward.py::test_gpu_public_bp1[conv_transpose1d_small2]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r4b_public_conv_backward.py::test_gpu_public_bp1[conv_transpose1d_small3]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r4b_public_conv_backward.py::test_gpu_public_bp1[conv_transpose1d_kokoro]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r4b_public_conv_backward.py::test_gpu_public_bp1[tail_conv_transpose_real_small1]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r4b_public_conv_backward.py::test_gpu_public_bp1[tail_conv_transpose_real_small2]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r4b_public_conv_backward.py::test_gpu_public_bp1[tail_conv_transpose_real_small3]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r4b_public_conv_backward.py::test_gpu_public_bp1[tail_conv_transpose_real_kokoro]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r4b_public_conv_backward.py::test_gpu_public_bp1[tail_conv_transpose_imag_small1]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r4b_public_conv_backward.py::test_gpu_public_bp1[tail_conv_transpose_imag_small2]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r4b_public_conv_backward.py::test_gpu_public_bp1[tail_conv_transpose_imag_small3]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r4b_public_conv_backward.py::test_gpu_public_bp1[tail_conv_transpose_imag_kokoro]` | 3 | already-ok (external pinned fixture) |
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
| `tc_signal/tests/test_bwd_r4b_public_conv_backward.py::test_gpu_public_conv_post_geometry[small1]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r4b_public_conv_backward.py::test_gpu_public_conv_post_geometry[small2]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r4b_public_conv_backward.py::test_gpu_public_conv_post_geometry[small3]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r4b_public_conv_backward.py::test_gpu_public_conv_post_geometry[kokoro]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r4b_public_conv_backward.py::test_gpu_public_needs_subsets_and_repeat[conv1d_kokoro]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r4b_public_conv_backward.py::test_gpu_public_needs_subsets_and_repeat[conv_transpose1d_kokoro]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r4b_public_conv_backward.py::test_gpu_public_needs_subsets_and_repeat[tail_conv_transpose_real_kokoro]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r4b_public_conv_backward.py::test_host_fixture_geometry_census` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r4b_public_conv_backward.py::test_gpu_public_needs_two_missing_masks[conv1d_kokoro]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r4b_public_conv_backward.py::test_gpu_public_needs_two_missing_masks[conv_transpose1d_kokoro]` | 3 | already-ok (external pinned fixture) |
| `tc_signal/tests/test_bwd_r4b_public_conv_backward.py::test_gpu_public_needs_two_missing_masks[tail_conv_transpose_real_kokoro]` | 3 | already-ok (external pinned fixture) |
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
| `tc_signal/tests/test_fix2_findings.py::test_n2_native_ck_census_refuses_without_ubsan_diagnostics` | 2 | retire-to-lab |
| `tc_signal/tests/test_fix2_findings.py::test_n3_native_real_allocation_failure_sweep_never_terminates` | 2 | retire-to-lab |
| `tc_signal/tests/test_fix3_findings.py::test_fix3_v302_native_byte_accounting_overflow_safe[accounting]` | 2 | retire-to-lab |
| `tc_signal/tests/test_fix3_findings.py::test_fix3_v302_native_byte_accounting_overflow_safe[dtor]` | 2 | retire-to-lab |
| `tc_signal/tests/test_fix6_findings.py::test_fix6_v601_release_started_after_synchronize_began_is_not_waited_for` | 2 | retire-to-lab |
| `tc_signal/tests/test_fix6_findings.py::test_fix6_v603_drain_failure_survives_a_message_allocation_failure_host_trace[query]` | 2 | retire-to-lab |
| `tc_signal/tests/test_fix6_findings.py::test_fix6_v603_drain_failure_survives_a_message_allocation_failure_host_trace[sync]` | 2 | retire-to-lab |
| `tc_signal/tests/test_fix6_findings.py::test_fix6_v603_drain_failure_survives_a_message_allocation_failure_host_trace[device]` | 2 | retire-to-lab |
| `tc_signal/tests/test_fix7_findings.py::test_fix7_v702_query_failure_after_a_successful_sync_names_cudaEventQuery[plain]` | 2 | retire-to-lab |
| `tc_signal/tests/test_fix7_findings.py::test_fix7_v702_query_failure_after_a_successful_sync_names_cudaEventQuery[message_oom]` | 2 | retire-to-lab |
| `tc_signal/tests/test_fix7_findings.py::test_fix7_v702_sync_failure_names_cudaStreamSynchronize[plain]` | 2 | retire-to-lab |
| `tc_signal/tests/test_fix7_findings.py::test_fix7_v702_sync_failure_names_cudaStreamSynchronize[message_oom]` | 2 | retire-to-lab |
| `tc_signal/tests/test_fix7_findings.py::test_fix7_v702_sync_and_query_failures_are_each_named_once[plain]` | 2 | retire-to-lab |
| `tc_signal/tests/test_fix7_findings.py::test_fix7_v702_sync_and_query_failures_are_each_named_once[message_oom]` | 2 | retire-to-lab |
| `tc_signal/tests/test_fix7_findings.py::test_fix7_v702_spill_failure_names_its_device[plain]` | 2 | retire-to-lab |
| `tc_signal/tests/test_fix7_findings.py::test_fix7_v702_spill_failure_names_its_device[message_oom]` | 2 | retire-to-lab |
| `tc_signal/tests/test_fix7_findings.py::test_fix7_v702_current_device_query_failure_names_cudaGetDevice_and_no_device[plain]` | 2 | retire-to-lab |
| `tc_signal/tests/test_fix7_findings.py::test_fix7_v702_current_device_query_failure_names_cudaGetDevice_and_no_device[message_oom]` | 2 | retire-to-lab |
| `tc_signal/tests/test_fix7_findings.py::test_fix7_sweep_j_guard_switch_failure_names_cudaSetDevice_not_the_sync[plain]` | 2 | retire-to-lab |
| `tc_signal/tests/test_fix7_findings.py::test_fix7_sweep_j_guard_switch_failure_names_cudaSetDevice_not_the_sync[message_oom]` | 2 | retire-to-lab |
| `tc_signal/tests/test_fix7_findings.py::test_fix7_sweep_j_guard_read_failure_names_cudaGetDevice_not_the_sync[plain]` | 2 | retire-to-lab |
| `tc_signal/tests/test_fix7_findings.py::test_fix7_sweep_j_guard_read_failure_names_cudaGetDevice_not_the_sync[message_oom]` | 2 | retire-to-lab |
| `tc_signal/tests/test_fix7_findings.py::test_fix7_sweep_j_bound_drain_names_one_consistent_first_failure` | 2 | retire-to-lab |
| `tc_signal/tests/test_fix7_findings.py::test_fix7_sweep_j_fallback_sync_failure_and_record_failure_are_named` | 2 | retire-to-lab |
| `tc_signal/tests/test_fix7_findings.py::test_fix7_sweep_j_record_guard_failure_names_cudaSetDevice_not_cudaEventRecord` | 2 | retire-to-lab |
| `tc_signal/tests/test_fix7_findings.py::test_fix7_sweep_j_event_destroy_failure_is_named` | 2 | retire-to-lab |
| `tc_signal/tests/test_fix7_findings.py::test_fix7_sweep_j_destroy_guard_failure_names_cudaSetDevice_not_cudaEventDestroy` | 2 | retire-to-lab |
| `tc_signal/tests/test_fix7_findings.py::test_fix7_sweep_j_failures_beyond_the_report_capacity_are_counted_not_mislabelled` | 2 | retire-to-lab |
| `tc_signal/tests/test_fix7_findings.py::test_fix7_sweep_j_a_pending_error_says_its_call_and_device_are_unknown` | 2 | retire-to-lab |
| `tc_signal/tests/test_fix7_findings.py::test_fix7_sweep_j_event_creation_guard_failure_names_cudaSetDevice` | 2 | retire-to-lab |
| `tc_signal/tests/test_fix8_findings.py::test_fix8_v801_failed_marker_call_is_reported_once_naming_call_purpose_device[create-plain]` | 2 | retire-to-lab |
| `tc_signal/tests/test_fix8_findings.py::test_fix8_v801_failed_marker_call_is_reported_once_naming_call_purpose_device[record-plain]` | 2 | retire-to-lab |
| `tc_signal/tests/test_fix8_findings.py::test_fix8_v801_failed_marker_call_is_reported_once_naming_call_purpose_device[query-plain]` | 2 | retire-to-lab |
| `tc_signal/tests/test_fix8_findings.py::test_fix8_v801_failed_marker_call_is_reported_once_naming_call_purpose_device[destroy-plain]` | 2 | retire-to-lab |
| `tc_signal/tests/test_fix8_findings.py::test_fix8_v801_failed_marker_call_is_reported_once_naming_call_purpose_device[create-oom]` | 2 | retire-to-lab |
| `tc_signal/tests/test_fix8_findings.py::test_fix8_v801_failed_marker_call_is_reported_once_naming_call_purpose_device[record-oom]` | 2 | retire-to-lab |
| `tc_signal/tests/test_fix8_findings.py::test_fix8_v801_failed_marker_call_is_reported_once_naming_call_purpose_device[query-oom]` | 2 | retire-to-lab |
| `tc_signal/tests/test_fix8_findings.py::test_fix8_v801_failed_marker_call_is_reported_once_naming_call_purpose_device[destroy-oom]` | 2 | retire-to-lab |
| `tc_signal/tests/test_fix8_findings.py::test_fix8_v801_finished_is_printed_only_after_proof` | 2 | retire-to-lab |
| `tc_signal/tests/test_fix8_findings.py::test_fix8_v801_healthy_marker_writes_no_failure` | 2 | retire-to-lab |
| `tc_signal/tests/test_fix8_findings.py::test_fix8_sweep_k_acquire_event_failure_survives_its_report_allocation_failure` | 2 | retire-to-lab |
| `tc_signal/tests/test_fix8_findings.py::test_fix8_sweep_k_raise_helpers_consume_only_after_their_report_exists[launch]` | 2 | retire-to-lab |
| `tc_signal/tests/test_fix8_findings.py::test_fix8_sweep_k_raise_helpers_consume_only_after_their_report_exists[cublas]` | 2 | retire-to-lab |
| `tc_signal/tests/test_fix8_findings.py::test_fix8_sweep_k_raise_helpers_consume_only_after_their_report_exists[call]` | 2 | retire-to-lab |
| `tc_signal/tests/test_fix8_findings.py::test_fix8_sweep_k_raise_helpers_consume_only_after_their_report_exists[cuda]` | 2 | retire-to-lab |
| `tensor_cuda/tests/test_apa_sp3.py::test_protocol2_wrong_stream_sha_red[file_bytes]` | 1 | already-ok |

## Deviations

- Three repairs used. Two scratch emitters had quoting errors before production edits. The first after arm caught the missing file_bytes sibling from a mixed SP3 function. The lab preserves the sealed two-case function. The production body retains the original file_bytes ID and comparison under a one-case parameter list. The full CPU gate was rerun. [First comparison](G3_CPU_FIRST_COMPARE.json)
- The optional syscall trace failed with PTRACE_TRACEME: Operation not permitted. The registered audit hook ran in both parent and child. The provisional path filter mislabelled 11 runtime or private-scratch probes. The supplemental source-attribution probe also failed at interpreter startup. The final scope review preserves the raw audit and shows the CPython tempfile control. [G2 provenance](G2_SCOPE_REVIEW.json) · [Ledger](LEDGER_R3.md)
- Eight FIX8 parameter IDs required a spelling correction for stacked pytest marks. An initial optional spelling probe looked for the moved function in its production file and raised StopIteration. The correction is recorded separately from preregistration. [ID correction](INTENDED_ID_CORRECTIONS.json)
- The SP2 10,000-draw test now generates 128-key inputs using seed 19 and error bounds 0, .05, .5, 2 and 8. It uses the seven documented epsilon points. SPD1 generates its 48-plus-two geometry with unit-test labels. The lab bootstrap imports the retained origin helpers before executing the sealed test body.

## CHANGELOG

2026-11-30 · TV1R2 A2 · Applied the six-rule census, rewrote 26 test IDs against the current build or generated inputs, and moved 95 historical or external-code IDs into receipt-adjacent labs. Preserved pinned external fixture cases and recorded 12 unresolved LSTM IDs. Order 74cfec200 and amendments 2f5362987, 6cd758551. Implementation pending lead commit.

## Prior art

Bazel test sandboxing (2015) supplied the tracked-input boundary. PEP 578 (2019) supplied Python open events. DeMillo, Lipton and Sayward (1978) supplied single-defect mutations. Python AST support (2008) supplied decorated-source and parse identity checks. Project-Tensor APA-SP2, APA-SPD1 and ENG5-S (2026) supplied the grids and the pre-lease SHA receipt pattern. The ordered classifications come from A2. No prior art known to me for this exact rule set. External literature unverified. Lead search terms are Bazel test sandbox hermeticity, Python PEP 578 open audit, Hints on Test Data Selection 1978, and Python 2.6 ast.

## Files written

The manifest lists retained workspace edits, scripts, reports, build outputs and private scratch. [File manifest](FILES_WRITTEN_R3.tsv)
