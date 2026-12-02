# TV1 round 2 Amendment 1 — RED at W0 under L35

The current TensorCUDA backward suite has production regression IDs that require pinned external fixture data. The clearest witness is test_core_leaky_additional_shapes[capture], which computes the current engine's LeakyReLU gradient using a captured wave_decoder activation. A1.1 covers tests of external code. The captured input belongs to Project-Voice, while the implementation and reference run in TensorCUDA. The receipt-adjacent lab path, artifacts/bwd_r1/, lies outside A1.2. [Amendment](../../orders/TV1_R2_A1_RESUME.md) · [Test](../../tensor_cuda/tests/test_bwd_r1_core.py#L81) · [Loader](../../tensor_cuda/tests/bwd_r1_support/oracle.py#L161)

The BWD-R1 registration requires 23 fixture-dependent IDs to load their real authenticated operands before the CUDA skip. In a tracked-only export of the loader, the default-root probe exited 1 with the error below. The absent-root control exited 77, the probe's skip indicator, with “Kokoro fixture root absent” before operand preparation. R1 needs the actual capture and G2 forbids reaching its default path from the export. The order grants no tracked-fixture destination. [Fixture registration](../bwd_r1/REGISTRATION_R6.md#L6) · [Read audit](W0_G2_FIXTURE_PROBE.txt)

    PermissionError: G2 boundary: /mnt/ForgeRealm/Project-Voice/artifacts/bp1/fixtures/manifest.json

The census also identified the tc_signal LSTM fixture manifest test and 12 real-data cases. Their exact names come from the sealed source's pytest ID rule and the tracked lead receipt with the matching manifest pin. GPU collection remains pending. The source opens the Project-Voice manifest at collection on the GPU lane and uses its case and weights files in numeric comparisons. tc_signal's configurable BP1/BP2 fixture families and the native harness headers under a production build path also surfaced during the static search. Their complete per-ID census remains open. [LSTM collection and fixture reads](../../tc_signal/tests/test_lstm.py#L160) · [LSTM receipt](../p1t_fix1/lead/lead_T1toT6.json#L7911) · [Configurable fixture loader](../../tc_signal/tests/bwd_r3_support/cases.py#L56) · [Native compiler include path](../../tc_signal/tests/test_fix2_findings.py#L294)

## W0 partial census

The registered search returned 42 candidate files. All 11 inherited rewrite or retire source files are present at 7a21f68e. The 91 inherited IDs still on main have byte-identical source files since 0e1dea3. The 16 TX3 IDs remain absent. Round 1's CSV remains available in branch commit 331a5e9d7. [W0 table](TRIAGE_R2.csv) · [Registered search](W0_CANDIDATE_FILES.txt)

| Set | Already-ok | Rewrite | Retire-to-lab | Commit-input | Unresolved at stop | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Inherited, present | 49 | 25 | 17 | 0 | 0 | 91 |
| Inherited, absent | 16 | 0 | 0 | 0 | 0 | 16 |
| Fresh carried from the preceding attempt | 0 | 3 | 6 | 0 | 0 | 9 |
| Fresh external-data findings | 0 | 0 | 0 | 0 | 36 | 36 |
| Recorded rows | 65 | 28 | 23 | 0 | 36 | 152 |

### A1.1 external-code dispositions

| ID relative to tensor_cuda/tests | Prior class | Candidate lab file |
| --- | --- | --- |
| test_apa_sp4g.py::test_live_gemma_kq_cache_only_quantizes_new_rows | rewrite | artifacts/apa_sp4g/lab_test_test_apa_sp4g.py |
| test_apa_sp4g.py::test_adapter_live_threshold_same_tensor_callsite_and_incremental_kq | provisional retire-to-lab | artifacts/apa_sp4g/lab_test_test_apa_sp4g.py |
| test_apa_sp4g.py::test_registration_and_all_preexisting_source_bytes_pinned | provisional retire-to-lab | artifacts/apa_sp4g/lab_test_test_apa_sp4g.py |
| test_apa_sp4g_a2.py::test_a2_source_pins_pre_branch_norm_rope_v_and_scale | provisional retire-to-lab | artifacts/apa_sp4g/lab_test_test_apa_sp4g_a2.py |

All four have the resulting class retire-to-lab with file-and-line citations in the CSV. Three paths name the live Gemma adapter directly. The registration pin reaches external source files through the source verifier. A1.2 authorizes the compile-history destination artifacts/apa_p1f2/lab_test_test_apa_p1f2_cpu.py. No move occurred before the L35 stop. [W0 table](TRIAGE_R2.csv) · [Source verifier](../../scripts/apa_sp4g_common.py#L33) · [External paths in registration](../../scripts/apa_sp4g_register.py#L28)

### Every fresh ID recorded at the stop

- retire-to-lab · `tensor_cuda/tests/test_apa_sp3.py::test_every_preexisting_source_and_kernel_body_pinned`
- rewrite · `tensor_cuda/tests/test_apa_sp3.py::test_compiled_d96_flag_device_and_scalar_guards[7-11]`
- rewrite · `tensor_cuda/tests/test_apa_sp3.py::test_compiled_d96_flag_device_and_scalar_guards[1-4097]`
- retire-to-lab · `tensor_cuda/tests/test_apa_sp4g.py::test_registration_and_all_preexisting_source_bytes_pinned`
- retire-to-lab · `tensor_cuda/tests/test_apa_sp4g.py::test_adapter_live_threshold_same_tensor_callsite_and_incremental_kq`
- retire-to-lab · `tensor_cuda/tests/test_apa_sp4g_a2.py::test_a2_source_pins_pre_branch_norm_rope_v_and_scale`
- retire-to-lab · `tensor_cuda/tests/test_apa_sp4g_a2.py::test_a2_registration_precedes_edits_and_a1_receipts_closures_preserved`
- rewrite · `tensor_cuda/tests/test_apa_p1f1_cpu.py::test_r9_non_packed_module_raises_clear_error_before_allocating`
- retire-to-lab · `tensor_cuda/tests/test_apa_p1f2_cpu.py::test_r6_compile_probe_fails_on_the_base_tree_and_compiles_after`
- unresolved at stop · `tensor_cuda/tests/test_bwd_r1_core.py::test_core_gradients[kokoro-add]`
- unresolved at stop · `tensor_cuda/tests/test_bwd_r1_core.py::test_core_gradients[kokoro-cos]`
- unresolved at stop · `tensor_cuda/tests/test_bwd_r1_core.py::test_core_gradients[kokoro-div]`
- unresolved at stop · `tensor_cuda/tests/test_bwd_r1_core.py::test_core_gradients[kokoro-div_constant]`
- unresolved at stop · `tensor_cuda/tests/test_bwd_r1_core.py::test_core_gradients[kokoro-exp]`
- unresolved at stop · `tensor_cuda/tests/test_bwd_r1_core.py::test_core_gradients[kokoro-leaky]`
- unresolved at stop · `tensor_cuda/tests/test_bwd_r1_core.py::test_core_gradients[kokoro-matmul]`
- unresolved at stop · `tensor_cuda/tests/test_bwd_r1_core.py::test_core_gradients[kokoro-mean]`
- unresolved at stop · `tensor_cuda/tests/test_bwd_r1_core.py::test_core_gradients[kokoro-mul]`
- unresolved at stop · `tensor_cuda/tests/test_bwd_r1_core.py::test_core_gradients[kokoro-reciprocal]`
- unresolved at stop · `tensor_cuda/tests/test_bwd_r1_core.py::test_core_gradients[kokoro-sin]`
- unresolved at stop · `tensor_cuda/tests/test_bwd_r1_core.py::test_core_gradients[kokoro-snake]`
- unresolved at stop · `tensor_cuda/tests/test_bwd_r1_core.py::test_core_gradients[kokoro-sqrt]`
- unresolved at stop · `tensor_cuda/tests/test_bwd_r1_core.py::test_core_gradients[kokoro-square]`
- unresolved at stop · `tensor_cuda/tests/test_bwd_r1_core.py::test_core_gradients[kokoro-tanh]`
- unresolved at stop · `tensor_cuda/tests/test_bwd_r1_core.py::test_core_broadcast_gradients[kokoro-add]`
- unresolved at stop · `tensor_cuda/tests/test_bwd_r1_core.py::test_core_broadcast_gradients[kokoro-mul]`
- unresolved at stop · `tensor_cuda/tests/test_bwd_r1_core.py::test_core_broadcast_gradients[kokoro-div]`
- unresolved at stop · `tensor_cuda/tests/test_bwd_r1_core.py::test_core_leaky_additional_shapes[0p1]`
- unresolved at stop · `tensor_cuda/tests/test_bwd_r1_core.py::test_core_leaky_additional_shapes[0p01]`
- unresolved at stop · `tensor_cuda/tests/test_bwd_r1_core.py::test_core_leaky_additional_shapes[capture]`
- unresolved at stop · `tensor_cuda/tests/test_bwd_r1_matmul.py::test_gpu_matmul_repeat_five[kokoro_largest]`
- unresolved at stop · `tensor_cuda/tests/test_bwd_r1_matmul.py::test_gpu_matmul_repeat_five[kokoro_split_k]`
- unresolved at stop · `tc_signal/tests/test_lstm.py::test_lstm_fixture_manifest`
- unresolved at stop · `tc_signal/tests/test_lstm.py::test_lstm_real_fixture[real-text_encoder__lstms.0__LSTM/short_07]`
- unresolved at stop · `tc_signal/tests/test_lstm.py::test_lstm_real_fixture[real-text_encoder__lstms.0__LSTM/max_1]`
- unresolved at stop · `tc_signal/tests/test_lstm.py::test_lstm_real_fixture[real-text_encoder__lstms.2__LSTM/short_07]`
- unresolved at stop · `tc_signal/tests/test_lstm.py::test_lstm_real_fixture[real-text_encoder__lstms.2__LSTM/max_1]`
- unresolved at stop · `tc_signal/tests/test_lstm.py::test_lstm_real_fixture[real-text_encoder__lstms.4__LSTM/short_07]`
- unresolved at stop · `tc_signal/tests/test_lstm.py::test_lstm_real_fixture[real-text_encoder__lstms.4__LSTM/max_1]`
- unresolved at stop · `tc_signal/tests/test_lstm.py::test_lstm_real_fixture[real-lstm__LSTM/short_07]`
- unresolved at stop · `tc_signal/tests/test_lstm.py::test_lstm_real_fixture[real-lstm__LSTM/max_1]`
- unresolved at stop · `tc_signal/tests/test_lstm.py::test_lstm_real_fixture[real-shared__LSTM/short_07]`
- unresolved at stop · `tc_signal/tests/test_lstm.py::test_lstm_real_fixture[real-shared__LSTM/max_1]`
- unresolved at stop · `tc_signal/tests/test_lstm.py::test_lstm_real_fixture[real-text_encoder__lstm__LSTM/short_07]`
- unresolved at stop · `tc_signal/tests/test_lstm.py::test_lstm_real_fixture[real-text_encoder__lstm__LSTM/max_1]`

## Gates

| Gate | Status | Evidence |
| --- | --- | --- |
| G1 | FAIL | Gate unmet at L35. Zero rewrites, registered mutants, executed mutants or GPU lines. |
| G2 | FAIL | Focused read audit demonstrates the blocked fixture dependency. Full clean-export suite gate did not run. |
| G3 | FAIL | Gate unmet at L35. Zero baseline/after suite runs or staged GPU lines. |
| G4 | FAIL | Gate unmet at L35. Zero lab moves, AST comparisons or default-collection checks. |
| G5 | PASS | Scope check found only the authorized receipts and private scratch. No engine edit, build, GPU lease or execution, git write, delete or write by this seat to the shared GPU-wrapper log. |

Zero rewritten or moved IDs. Zero current-engine assertions measured. The findings concern the tests' input provenance and the registered remedy.

## CHANGELOG

2026-11-30 · TV1R2 A1 · Recorded the external adapter dispositions and stopped before test changes at L35 due to pinned Project-Voice fixture inputs in the current-engine regression suite. Order 74cfec200 and amendment 2f5362987.

## Deviations

The first read-only housekeeping calls lacked the command wrapper. No gates or engine ran in those calls. The first diagnostic rejected a system Python package path. The corrected probe allows interpreter-reported package roots. The first CSV update raised KeyError: 'd_recommendation' before writing. The corrected update leaves unresolved class fields explicitly empty. Used two of three repairs. A1.3 excuses the preceding seat's two log appends. The amended status invocation exited 0 and reported state: halted. [Ledger](LEDGER_R2.md)

## Prior art

Python PEP 578 (2019) supplies the open audit hook. Bazel test sandboxing (2015 public release) supplies the file access boundary. Git (2005) supplied the tracked subtree export. DeMillo, Lipton and Sayward (1978) supply the registered mutation method. This run added the focused present/absent fixture diagnostic. Literature unverified. Lead search terms are Python PEP 578 open audit event, Bazel test sandbox hermeticity, Git archive 2005, and DeMillo Lipton Sayward Hints on Test Data Selection 1978.

## Files written

- artifacts/tv1r2/TRIAGE_R2.csv
- artifacts/tv1r2/W0_G2_FIXTURE_PROBE.txt
- artifacts/tv1r2/LEDGER_R2.md
- artifacts/tv1r2/REPORT_R2.md
- The shim transcript is logs/tv1r2_r2.log.
- /tmp/tv1r2_scratch/w0_fixture_probe.py
- /tmp/tv1r2_scratch/w0_fixture_probe_v2.py
- /tmp/tv1r2_scratch/w0_fixture_default.log
- /tmp/tv1r2_scratch/w0_fixture_absent.log
- /tmp/tv1r2_scratch/w0_fixture_default_v2.log
- /tmp/tv1r2_scratch/w0_fixture_absent_v2.log
- /tmp/tv1r2_w0_probe/tensor_cuda/tests/bwd_r1_support/__init__.py
- /tmp/tv1r2_w0_probe/tensor_cuda/tests/bwd_r1_support/oracle.py
- /tmp/tv1r2_w0_probe/tensor_cuda/tests/bwd_r1_support/voice_fp64.py

All listed scratch is retained. Both round 1 reports remain available at their original paths.
