# APA-DS1PORT-REV2: confirm review of DS1's change after REV1 and of the merge onto production main

**Verdict: 0 blocking findings and 2 hardening findings (DS1PR2-F01 NIT, DS1PR2-F02 MINOR).** A6.2 and A6.3 are implemented as ruled. Diff A adds no defect. No call that passes no pitch behaves differently, apart from A6.3's intended removal of the no-rows overload, which only ever existed on DS1's branch. The merge keeps DS1's meaning: its hunks are byte-identical in content, five files are blob-equal, and every helper DS1 relies on is unchanged by main. The one exception, `apa_int4_fixed_partition_layout`, returns the same value for every S that DS1 accepts. Main's storage-free handler cannot change the result, refusal or side effect of any DS1 call. No production test calls any DS1 entry. One GPU witness line is staged; its dry run exited 78.

Ceiling: started 11:12, finished at about 11:30. No GPU use, no build, no git writes, no deletes outside /tmp.

## Q1. A6.2 and A6.3 as ruled

**A6.2 (stubs) is implemented as A6 states.**
- Where: `tensor_cuda/tensor_cuda/__init__.py:1918` and `:1921` in 6bc3efc72 (`:1924` and `:1927` in 49f53e558). The lines are `apa_eb3_pitched = _packed_stub("apa_eb3_pitched")` and `apa_eb4_pitched = _packed_stub(...)`.
- They sit inside the `if _spo2 is None:` block that starts at `:1915` in 49f53e558.
- `_packed_stub` raises through `_require_packed_build` (`:1653-1655`). The stubs are not added to `__all__`, as R9's comment at `:1912-1914` requires.
- Probe p1r2_nonpacked confirms the exact R9 message and that neither name is in `__all__`.
- The stub test required by A6.2 is the "existing equivalent" route, `scripts/apa_ds1port_stubs.py`. It is outside pytest collection; see F02.

**A6.3 (no-rows overload dropped) is implemented as A6 states.**
- The no-rows overload was at ad69c50db `bindings.cpp:3049`, with its branch at `packed_launcher.cuh:209` (`}else if(tq && logical>start){`). Both are gone.
- One overload remains: 6bc3efc72 `bindings.cpp:3049-3056`, which is 49f53e558 `:3064-3071`.
- `apa_spq1_pack_pitched` now takes `const NDArray& rows` (`packed_launcher.cuh:175-177`; declared at `ops.h:320`). Its checks run unconditionally in the old order (`:185-209`).
- Probe p1r2_packed: `packed_append_pitched_overloaded: false`, and the old positional form now raises `TypeError`.
- The adapted refusal probes keep their refusals. 6bc3efc72 `HOST_P.json` `a6_refusals` gives all six messages with `cuda_calls 0` and `unchanged True`. The `strict_pairs` rows `packed_append/*` match ad69c50db's `HOST_P.json` exactly (all `packed K requires rank4 CUDA fp32/bf16`, 0 CUDA calls).
- Not checked, because the author's report is excluded: whether storage identity is documented as the overlap rule. The rule itself is in the code at `packed_launcher.cuh:202-206`.
- Extra surface beyond the literal A6.3 text: a `tq` keyword and a `valid_rows=-1` default. See F01.

**Caller census of the dropped overload** (L90 roles; report only):

| file:line (worktree = 49f53e558 for these paths) | role | uses dropped no-rows form? |
|---|---|---|
| tensor_cuda/tensor_cuda/__init__.py:1801 (`ApaSpq1Workspace.append_pitched`) | product | no (passes `rows=`) |
| tensor_cuda/src/bindings.cpp:3064-3071 | product (the binding) | n/a (single rows overload) |
| tensor_cuda/include/tc/ops.h:320; src/apa_spo/packed_launcher.cuh:175,225,232 | product (C++ declaration, definition and guard names) | no; no other C++ caller |
| scripts/apa_ds1port_host.py:47, :113, :135 | harness | no (`rows=` in each) |
| scripts/apa_ds1port_harness/replay.py:195 | harness | no (`rows=append_rows`) |
| scripts/apa_ds1port_a4_check.py:47,53,62 | harness (wrapper; forwards `*args,**kw` from `append_pitched`) | no |
| scripts/apa_ds1port_harness/recovery.py:49,66,76 (71 is a message string) | harness (wrapper) | no |
| scripts/apa_ds1port_harness/CAPACITY.py:28,31,35 | harness (wrapper) | no |
| scripts/apa_ds1port_harness/DS1_GPU_RUNNER.py:320,323,327 | harness (wrapper) | no |
| scripts/apa_ds1port_bind.py:45 | harness (name resolution) | no |
| scripts/apa_ds1port_a3_check.py:49 | harness (reads `__doc__` line 0) | no call; its first line is now the single signature |
| tensor_cuda/tests, tc_signal/tests, tests | test | no hits (git grep rc=1) |
| /mnt/ForgeRealm/Project-Voice/engine, /mnt/ForgeRealm/GRAPA-Native-LLM, /mnt/ForgeRealm/GraftRepository | consumer | no hits (rg rc=1, including ignored and WorkTree/Fork paths; positive controls 16 / 26,183 / 4,284 files) |

The untracked copies under `tensor_cuda/build-ds1merge/source/` are byte-equal to the scripts above (cmp). Nothing calls the dropped overload. Production main 2ae7d04ff has no `packed_append_pitched` at all (0 hits).

## Q2. No new defect in Diff A

No new defect under the finding rule.
- **Rows path:** for every input the old rows overload accepted (`tq` was hard-coded `true` at ad69c50db `bindings.cpp:3050-3057`), the new code runs the same checks in the same order (`:179-224`). It makes the same copies (`:236-240`), the same `apa_spq1_prepare_pitched` call (`:238`), the same `pack_tq` launch and `cuda_check_last` (`:239-241`), and the same `mark_modified` (`:244-245`).
- **Removed `if(rows)` guards:** only the rows path reached them.
- **Calls that pass no pitch:**
  - The compact entries (`apa_eb3`, `apa_eb4`, `packed_prepare`, `packed_append`, `packed_run`), `packed_prepare_pitched` and `eb3/eb4_run_pitched` are untouched by Diff A.
  - `append_pitched` with `k_row_stride=None`, which becomes -1, takes the same rows path and gets `tq` true by default.
  - The only behaviour change is the intended one: the old no-rows form with no pitch (`packed_append_pitched(k,codes,sc,rot,norms,bnd,start,tq[,valid_rows=S])`) now raises pybind `TypeError`. At ad69c50db it packed caller-prepared rows when `valid_rows` equalled S, and otherwise refused.
- **Refusal-type changes:** a rows call that omits `valid_rows` now raises `RuntimeError` at `:218` instead of `TypeError`, and `tq=False` is refused at `:210`. Both refuse before any CUDA call (F01).

## Q3. The merge keeps DS1's meaning

- **Hunk identity:** Diff B's hunks are content-identical to DS1's own diff (`IDENTICAL`, p2). `ops.h`, `eb3.cuh`, `eb4.cuh`, `packed.cuh` and `packed_launcher.cuh` are blob-equal to 6bc3efc72. Only `bindings.cpp` (+15 lines) and `__init__.py` (+6 lines) are shifted.
- **bindings.cpp:**
  - Main's hunks (`2102-2104` `_masked_nonfinite_keys`, `2960-2971` `_storage_free_stats`) are in `PYBIND11_MODULE(_tensor_cuda)`.
  - DS1's hunks are in `PYBIND11_MODULE(_tensor_cuda_spo2)`, which starts at `:3009`, under `#ifdef TC_APA_PACKED` (`:3004`):
    - `_p1_test_run_pitched` `:3030`, in the hooks block `:3010-3049`;
    - `packed_prepare_pitched` `:3061`;
    - `packed_append_pitched` `:3064`;
    - `eb3_run_pitched` `:3134` (`#ifdef TC_APA_EB3` `:3122`);
    - `eb4_run_pitched` `:3158` (`#ifdef TC_APA_EB4` `:3145`).
  - The two modules register no shared names. The `Tensor::make`/`py::cast` conventions and the `tc::*_pitched` declarations (`ops.h`, blob-equal) are unchanged.
  - Probe p1r2_packed shows the merged module exports both main's entries and DS1's four entries with the intended signatures.
- **`__init__.py`:**
  - Main's hunks (`1316` docstring, `1393-1400` embedding) are far from DS1's (`1667-1681`, `1754-1819`, `1878-1887`, `1901-1910`, `1924`, `1927`).
  - DS1 relies on `apa_packed.{bind_exact_k, is_exact_k_source, check_exact_k}` (`apa_packed.py:208, 216, 222`; file unchanged base vs merged), `_spo2_load`/`_require_packed_build` (`:1640-1655`, untouched) and the `__all__` additions under `hasattr(_spo2,"eb3_run"/"eb4_run")` (`:1871`, `:1893`).
  - Probe: `apa_eb3_pitched`/`apa_eb4_pitched` are in `__all__` on the packed build and absent on the non-packed build.
- **kernels.cu:** the packed code is `#include`d into kernels.cu at `:9888-9889`, so main's new file-scope helpers share its translation unit.
  - No name main added collides with a name used in `apa_spo/`.
  - `cuda_check_last`, `check_cuda_status`, `CheckedDeviceGuard`, `same_device` and `dtype_size`, and `launcher.cuh`, are unchanged (p2 hashes).
  - Main did change `apa_int4_fixed_partition_layout` (`kernels.cu:2921-2926`, `ceil_div_nonneg` at `:151`), which DS1's EB3/EB4 paths call (`eb3.cuh:990`, `eb4.cuh:748`). For every S they accept (S ≥ 1, S + 2047 ≤ INT_MAX), `(S+pk-1)/pk == S/pk+(S%pk!=0)` with pk = 2048 (`kernels.cu:2533`). Probe p3: 12,153,945 values checked, 0 mismatches.
- **Storage lifecycle:** `note_storage_free_failure` (`kernels.cu:575-582`) runs from `Storage::~Storage` (`:590-625`, call at `:621`). On a failed `cudaFree`/`cudaFreeAsync` it counts the failure and calls `cudaGetLastError()`. DS1 calls reach it only through engine-owned CUDA Storages destroyed during the call:
  - `rot`/`norm` in `apa_spq1_pack_pitched`, destroyed at the end of the `if(N)` block after `cuda_check_last` (`packed_launcher.cuh:238-242`);
  - `rot`/`norm` in `apa_spq1_prepare_pitched`, only while unwinding from its check (`:137-138`);
  - the `arena`/`out` buffers of `apa_eb3_run`/`apa_eb4_run`, only while unwinding (`eb3.cuh:1002`, `eb4.cuh:762`; ticket buffers are raw `cudaMalloc` and do not touch the handler, `eb3.cuh:845-857`).

  On the normal path every DS1 launch is followed by its `cuda_check_last` before any DS1-local Storage is destroyed. The handler therefore cannot consume a DS1 launch status. On unwinding paths the DS1 call raises either way.
  - The only difference is main's intended ENG6 behaviour: the counter increments, and a failed free's error is no longer left in the last-error slot for a later call to report. That slot is per host thread.
  - Edge case, not a finding: if the pre-existing poison `cudaMemsetAsync` fails (`eb3.cuh:1004-1005`) and the arena free then also fails, the memset's leftover error is cleared rather than reported by a later call. The DS1 call still raises "apa_eb3: poison memset".
  - None of this meets the finding rule.
- **Residual:** DS1PORT-M1's GPU lines are production test shards, so DS1's pitched GPU path has not yet run on the merged build. Staged witness w1 covers it.

## Q4. Production test coverage census (49f53e558)

| DS1 entry | calling test (file:line) |
|---|---|
| `apa_eb3_pitched` / `_spo2.eb3_run_pitched` / `tc::apa_eb3_run_pitched` | none |
| `apa_eb4_pitched` / `_spo2.eb4_run_pitched` / `tc::apa_eb4_run_pitched` | none |
| `_spo2.packed_prepare_pitched` / `tc::apa_spq1_prepare_pitched` | none |
| `_spo2.packed_append_pitched` / `ApaSpq1Workspace.append_pitched` / `tc::apa_spq1_pack_pitched` | none |
| `_p1_test_run_pitched` (hooks build) | none |
| `_apa_ds1_integer`, `_apa_ds1_pitch`, `_pitched_workspace` | none |
| non-packed stubs `apa_eb3_pitched`, `apa_eb4_pitched` | none (R9 loop `tensor_cuda/tests/test_apa_p1f1_cpu.py:303` lists only ApaSpq1Workspace, apa_eb2b, apa_eb3, apa_eb4, apa_eb2b_quantize) |
| compact `apa_eb3`/`apa_eb4` (changed: now forward with `pitched=false`, `eb3.cuh:1149-1153`, `eb4.cuh:856-860`) | test_apa_p1_exact_tie.py:71 (`apa_eb4`); test_apa_p1f1_cpu.py:120-130, 251-252 (namespace fakes); test_apa_p1_tickets.py:149 and test_apa_p1_early_counter.py:142 (workspace); test_apa_p1f3_cpu.py:142-143 (source text) |

That the compact forwards are exercised is my reading of the file names and workspace lines listed; I did not run those tests. Missing tests are hardening (F02).

## Findings (matches artifacts/ds1portrev2/findings.json)

| ID | Sev | Where | Ruling | Argument | Witness | Suggested fix |
|---|---|---|---|---|---|---|
| DS1PR2-F01 | NIT (hardening) | bindings.cpp:3064-3071 (6bc3efc72:3049-3056); packed_launcher.cuh:210, :218 | A6.3; A6 forbids product edits beyond A6.2/A6.3 | The surviving overload gained a `tq` keyword (default true; `tq=False` is always refused at :210) and `valid_rows=-1` (always refused at :218), so the adapted probes (host.py:102 'missing', :129/:136 'raw_append_wrong_format') keep their messages. Omitting `valid_rows` now gives RuntimeError instead of TypeError. No wrong result or out-of-bounds access, and no input production serves is refused (main has no such entry). | p1r2_packed.out signature; w1 | List both as intended changes in INTENDED_CHANGES/CHANGELOG, or drop `tq` (pass true) and keep the format probe on the dtype route (host.py:128). Prior art: none known to me. |
| DS1PR2-F02 | MINOR (hardening) | test_apa_p1f1_cpu.py:303; no production test names a DS1 entry | Q4; A6.2 "existing equivalent" | The stub check and refusal probes live in scripts/ (apa_ds1port_stubs.py, apa_ds1port_host.py), outside pytest. The R9 loop omits the two new stubs, and no GPU test covers pitched vs compact on the merged tree. | p2_static.out (`git grep rc=1`) | Add both stubs to the R9 loop; port host.py:53/:92 refusals and a compact-vs-pitched GPU identity test (like w1) into tensor_cuda/tests. Prior art: none known to me. |

## Probes (CUDA_VISIBLE_DEVICES empty; outputs in artifacts/ds1portrev2/probes/)

**p1, binding surface.** Command, per arm (nonpacked, packed):

`CUDA_VISIBLE_DEVICES= TMPDIR=/tmp/ds1portrev2_scratch PYTHONPATH=/tmp/ds1portrev2_scratch/pkg_<arm>:<wt>/tensor_cuda/build-ds1merge/products/<arm> python3 artifacts/ds1portrev2/probes/p1_bindings_cpu.py <arm>`

The package is 49f53e558 `tensor_cuda/tensor_cuda` copied into scratch. Module sha256: packed 4766cc2e…6d21, nonpacked feefab74…c127. Exit 0 for both (p1r2_*). Verbatim excerpts:
- nonpacked:
  - `"apa_eb3_pitched(None,S=1,valid_rows=1)": {"message": "tensor_cuda: apa_eb3_pitched is packed APA API; this tensor_cuda module was built without TC_APA_PACKED", "type": "RuntimeError"}`
  - the same message for `apa_eb4_pitched`
  - `"apa_eb3_pitched": {"in_all": false, "present": true}`
- packed:
  - `"packed_append_pitched_doc": ["packed_append_pitched(k: _tensor_cuda.Tensor, codes: _tensor_cuda.Tensor, sc: _tensor_cuda.Tensor, rotation: _tensor_cuda.Tensor, bnd: _tensor_cuda.Tensor, start: int, *, rows: _tensor_cuda.Tensor, S: int, k_row_stride: int, valid_rows: int = -1, prefill: _tensor_cuda.Tensor = None, v: _tensor_cuda.Tensor = None, v_rows: _tensor_cuda.Tensor = None, tq: bool = True) -> None"]`
  - `"packed_append_pitched_overloaded": false`
  - `"no_rows_form(k,codes,sc,rot,norms,bnd,64,True)": {"message": "packed_append_pitched(): incompatible function arguments. The following argument types are supported:", "type": "TypeError"}`
  - `"rows_form_cpu(valid_rows omitted)": {"message": "packed K requires rank4 CUDA fp32/bf16", "type": "RuntimeError"}`
  - `"main_entries": {"_masked_nonfinite_keys": true, "_storage_free_stats": true}`
  - `"storage_free_stats": {"failures": 0, "last_error": null}`
  - `"revisions_unchanged": true`
  - `"apa_eb3_pitched": {"in_all": true, "present": true}`

**p2, static git reads:** `bash artifacts/ds1portrev2/probes/p2_static.sh`, exit 0. Verbatim excerpts:
- `IDENTICAL`
- `tensor_cuda/src/bindings.cpp DIFFER` / `tensor_cuda/tensor_cuda/__init__.py DIFFER` (the other five files `EQUAL`)
- `4917185ca == 49f53e558 (tensor_cuda tests tc_signal)`
- `^inline void apa_int4_fixed_partition_layout base=fe9290f6537f29ae merged=6cfcaa5e2ab5d06f CHANGED`
- `git grep rc=1 (1 = no match)`

**p3, partition-layout arithmetic:** `python3 -B artifacts/ds1portrev2/probes/p3_partition_layout.py`, exit 0, output `checked=12153945 mismatches=0 range=[1,2147481600]`.

**w1 self-test (no lease):**
- `python3 -B -P artifacts/ds1portrev2/gpu/w1_merged_pitched.py /tmp/ds1portrev2_scratch/w1_selftest` exited 1 with `refused: forge-gpu-lease-check --require-held rc=3`. It refused before importing the engine.
- The re-run into the existing folder exited 1 with `FileExistsError: [Errno 17] File exists: '/tmp/ds1portrev2_scratch/w1_selftest'`.

## Staged GPU line (artifacts/ds1portrev2/GPU_LINES.json)

- **Command:** `forge-gpu-run --min 480 --max 540 --label ds1portrev2-w1 -- timeout 500s python3 -B -P artifacts/ds1portrev2/gpu/w1_merged_pitched.py artifacts/ds1portrev2/gpu/w1`, run from the worktree root. Script sha256 2857aec7…c0f5.
- **Imports:** build-ds1merge packed module sha256 4766cc2e…6d21, plus the worktree package (sha256-pinned). Any other module is refused.
- **Guards:** it checks `forge-gpu-lease-check --require-held` before importing the engine, and refuses an existing output folder.
- **What it measures:** pitched vs compact codes/scales, then `apa_eb3`/`apa_eb4` against their pitched forms bitwise (carry partition and row) at (1,4,2,65,70) and (2,8,2,600,640), with KVH=2 and a 3e4 tail beyond S. It also checks the three A6.3 refusals on real CUDA operands, and that `_storage_free_stats` is unchanged.
- **Pass rule:** exit 0 and verdict PASS.
- **Dry run:** `FORGE_GPU_DRY_RUN=1 FORGE_GPU_RUN_LOG=/tmp/ds1portrev2_scratch/forge.log` gave exit **78**. Log, verbatim: `forge-gpu-run: DRY RUN {"label": "ds1portrev2-w1", "state": "halted", "window_end": "2026-12-08T05:00:00+00:00", "budget": 540.0, "min": 480.0, "max": 540.0, "margin": 30, "self_leasing": false, "argv": [...], "would_start": true}`
- 480 ≤ 480 ≤ 540 − 30.

## Instruments (artifacts/ds1portrev2/INSTRUMENTS.log)

- git 2.43.0; Python 3.12.3; pytest 9.0.2; numpy 2.4.2; ripgrep 14.1.1.
- forge-gpu-run at `$HOME/.local/bin`, sha256 d3e4bada…4653. It has no version flag and was used as a dry run only.
- No GPU, no compute-sanitizer, no build.

## Deviations

- **L56:** the first p1 run exited 1 (`ImportError: cannot import name 'quantization'`) because my scratch package copy left out the `quantization/` subpackage. I fixed the copy and re-ran into fresh paths `p1r2_*`; the failed receipts `p1_*.err` are kept.
- **Scratch left in /tmp:** `/tmp/ds1portrev2_scratch/` (source archives, package copies, `w1_selftest/`, `forge.log`).

## Prior art

- The suggested fixes are plain API narrowing and ordinary regression tests; no prior art known to me.
- The p3 probe checks remainder-form ceiling division (Warren, Hacker's Delight, 2nd ed., 2012, as main's code cites) against add-then-divide. Taken: the identity. Ours: the range sweep.

## Changed files (all new, in the writable target)

- /mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1merge/artifacts/ds1portrev2/findings.json
- /mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1merge/artifacts/ds1portrev2/GPU_LINES.json
- /mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1merge/artifacts/ds1portrev2/INSTRUMENTS.log
- /mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1merge/artifacts/ds1portrev2/gpu/ (w1_merged_pitched.py, w1.command, w1_dryrun.log, w1_dryrun.exit)
- /mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1merge/artifacts/ds1portrev2/probes/ (p1_bindings_cpu.py, p1_*, p1r2_*, p2_static.sh/.out/.exit, p3_partition_layout.py/.out/.exit, w1_selftest*.out/.exit)

`*.json` is git-ignored, so the lead force-adds it after screening. Home paths in the receipts are written as `$HOME`.