# TV1 round 2 — RED at W0

Stopped under L35 before test edits. The mandatory rewrite of `tensor_cuda/tests/test_apa_sp4g.py::test_live_gemma_kq_cache_only_quantizes_new_rows` can remove the old lab manifest read. Its assertions still require the live GraftRepository adapter. R1 requires preserving that property and G2 permits only the exported tree and Python and CUDA runtimes. [Order](../../orders/TV1_R2_REWRITE_AND_RETIRE.md)

## Stop evidence

- The inherited test prepends the GraftRepository path, imports `core.gemma4_tc`, replaces `g.tc` with stubs and patches `KVRing._k_get`. It asserts that a cold 2,048-row cache quantizes four 512-row chunks, one append quantizes only row 2,048, and a repeated call quantizes nothing. It exercises the adapter method `quantized_keys`. [Test source](../../tensor_cuda/tests/test_apa_sp4g.py#L244-L261)
- SP4G requires `/mnt/ForgeRealm/GraftRepository/core/gemma4_tc.py` and raises `WRONG_GEMMA_ADAPTER` for another path. Its registration records the adapter with SHA-256 `c9a8cc1d01c30bb2b20e9c2e477d4bedf21072d0b1b6b157f3ba75c78a271d8b`. A search of the sealed TensorCUDA source and package found no `KVRing` class or `quantized_keys` definition. [SP4G model](../../scripts/apa_sp4g_model.py#L77-L84) · [Registration](../apa_sp4g/registration.json#L99)
- The two tracked reference files have respective SHA-256 values `bde6e07ca6b1e09bff5ed968f68fdbf26da2ea8e0d574d16b627ada8a4eedaee` and `6cfa9585754fe81a6d20ee68e8a48be08f14ab80c22d9c554324f821aa5ddb9e`. Both call `self.kb.slice` directly. A test of either file would exercise the tracked reference implementation. Changing the inherited rewrite to a lab move changes its lead-ratified disposition. [Gemma reference](../../external/kimi-swarm/gemma4_tc.py#L208-L224) · [Kimi runner](../../external/kimi-swarm/core/gemma4_runner.py#L166-L182)
- A fresh static finding is a before/after compile probe that requires a historical source export. Its receipt-adjacent lab path would be under `artifacts/apa_p1f2/`, outside the registered `artifacts/apa_sp*/` lab write set. [Compile probe](../../tensor_cuda/tests/test_apa_p1f2_cpu.py#L455-L484) · [Probe receipts](../apa_p1f2/REPORT.md)

## W0 counts per class

| Set | already-ok | rewrite | retire-to-lab | commit-input | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| Inherited rows | 65 | 26 | 16 | 0 | 107 |
| Inherited rows present on main | 49 | 26 | 16 | 0 | 91 |
| Fresh static findings, provisional | 0 | 3 | 6 | 0 | 9 |
| Rows recorded, partial census | 65 | 29 | 22 | 0 | 116 |

The 16 absent IDs are the TX3-only cases. All 91 present inherited IDs are in test files byte-identical to `0e1dea3`. The inherited rewrite count retains the blocked Gemma ID. The initial registered search returned 42 files. The targeted static findings below cover paths inspected before the stop. W0 remains incomplete pending the full census and read audit. [TRIAGE_R2.csv](TRIAGE_R2.csv) · [W0_CANDIDATE_FILES.txt](W0_CANDIDATE_FILES.txt)

| Fresh ID, relative to `tensor_cuda/tests/` | Class |
| --- | --- |
| `test_apa_sp3.py::test_every_preexisting_source_and_kernel_body_pinned` | retire-to-lab |
| `test_apa_sp3.py::test_compiled_d96_flag_device_and_scalar_guards[7-11]` | rewrite |
| `test_apa_sp3.py::test_compiled_d96_flag_device_and_scalar_guards[1-4097]` | rewrite |
| `test_apa_sp4g.py::test_registration_and_all_preexisting_source_bytes_pinned` | retire-to-lab |
| `test_apa_sp4g.py::test_adapter_live_threshold_same_tensor_callsite_and_incremental_kq` | retire-to-lab |
| `test_apa_sp4g_a2.py::test_a2_source_pins_pre_branch_norm_rope_v_and_scale` | retire-to-lab |
| `test_apa_sp4g_a2.py::test_a2_registration_precedes_edits_and_a1_receipts_closures_preserved` | retire-to-lab |
| `test_apa_p1f1_cpu.py::test_r9_non_packed_module_raises_clear_error_before_allocating` | rewrite |
| `test_apa_p1f2_cpu.py::test_r6_compile_probe_fails_on_the_base_tree_and_compiles_after` | retire-to-lab |

## Gates

| Gate | Status | Evidence |
| --- | --- | --- |
| G1 | FAIL | Gate unmet at stop. Zero rewritten IDs, zero named or executed mutants, and zero staged GPU lines. |
| G2 | FAIL | R1 requires the live adapter and G2 excludes its path. Clean export and read audit never ran. |
| G3 | FAIL | Gate unmet at stop. Build B and CPU comparisons never ran. Zero staged GPU lines. |
| G4 | FAIL | Gate unmet at stop. Zero moved IDs. The CSV lists candidate lab paths. No AST or collection gate ran. |
| G5 | FAIL | Two instrument preflight calls appended to the shared `/tmp/forge-gpu-run.log` outside the order write set. Git shows zero tracked edits. No GPU use, git writes or deletions occurred. |

No current-engine property was measured. The blocker is a source-level finding about the implementation that the inherited test exercises.

## CHANGELOG

2026-11-30 · TV1R2 · Recorded sealed-baseline triage and stopped before test changes under L35 because the required live Gemma rewrite conflicts with the G2 export boundary. Order commit `74cfec200`.

## Deviations

The first `forge-gpu-run --version` call omitted `FORGE_GPU_DRY_RUN=1`. That call and the first retry used the wrapper default log and appended one row each to `/tmp/forge-gpu-run.log`. The final retry set dry-run mode and redirected the log to authorized scratch. The wrapper returned exit 64 with `forge-gpu-run: unrecognized arguments: --version` each time. Its argument-error handler returns before admission and the lease. A report-generation command failed in shell parsing before file creation and was rerun. See `$HOME/.local/bin/forge-gpu-run:281-295` and the timestamps in the ledger.

W0 references a W3 audit. The order defines the read-audit mechanics in G2. I treated that as the referenced audit and stopped before running it. [LEDGER.md](LEDGER.md)

## Prior art

Bazel's test sandboxing (public release 2015), DeMillo, Lipton and Sayward's mutation testing (1978), and Python's audit hooks (PEP 578, 2019) are the registered methods. The completed work used Git tree and blob comparison (Git, 2005) and source inspection. No new algorithm or optimization was implemented. Dates and literature are unverified — lead to check Git 2005 release, Bazel test sandbox hermeticity, DeMillo Lipton Sayward 1978 test data selection, and Python PEP 578.

## Files written and retained scratch

- `artifacts/tv1r2/TRIAGE_R2.csv`
- `artifacts/tv1r2/W0_CANDIDATE_FILES.txt`
- `artifacts/tv1r2/LEDGER.md`
- `artifacts/tv1r2/REPORT.md`
- `/tmp/tv1r2_scratch/forge-gpu-run-version.log`
- `/tmp/forge-gpu-run.log` (two appended rows in a pre-existing shared file)
- `logs/tv1r2_r1.log` (existing transcript appended by the shim)

Scratch directory `/tmp/tv1r2_scratch/` is retained. Every listed file remains in place.
