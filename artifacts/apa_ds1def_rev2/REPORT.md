<!-- APA-DS1DEF-REV2 confirm review (opus55-high Agent seat, order 9b868c7bb), final message filed verbatim by the lead. -->

# APA-DS1DEF-REV2: confirm review of the F1 fix diff (f5a31c2b3 to a3b0a3ac0)

**Verdict: every REV1 finding is fixed as the lead ruled. The fix diff adds no BLOCKING, MAJOR or MINOR defect. There are three NITs and one question.**

The new session test passes 96 of 96 in a plain production run, with no skips. All 13 of REV1's mutants are killed, as are the "requires a packed EB3 build" mutant and the four out-of-memory mutants I added. `kernels.cu` and `core.h` are byte-identical to main. The legacy `apa_eb3_run` budget, and R2.1's source structure, are unchanged.

All line numbers are at `a3b0a3ac0`, and the F1 export matches that commit byte for byte (Probe 0). Abbreviations: `S` = `tensor_cuda/tensor_cuda/apa_decode_session.py`, `T` = `tensor_cuda/tests/test_apa_ds1def_host.py`, `PL` = `tensor_cuda/src/apa_spo/packed_launcher.cuh`, `E3` = `tensor_cuda/src/apa_spo/eb3.cuh`.

## Findings

**BLOCKING:** none. **MAJOR:** none. **MINOR:** none.

**NIT-A: after NIT-1, the product's generation counter has only a harness reader.**
- The check is gone, but `S:102` still stores `generation` in `_state`, and `S:135` and `S:153` read it only to add 1.
- The only consumer is the harness GPU line `scripts/apa_ds1def_harness/session_gpu.py:191` (`assert cache._state[1] == state[1] + 1`).
- No product path reads it. Either remove it and drop that harness assertion, or accept it as an observability field.

**NIT-B: some clauses and orderings still have no witness in the production test.** I ran extra mutants (Probe 3). All of these survive with 96 passed:
- **X9:** moving the new scale refusal after "requires a packed EB3 build". The registered `refusal_order.construction` puts scale at index 5, before the packed-build refusal at index 6. The code matches that order (`S:65-72`), but `T` does not pin it, because the `unpacked` case passes a valid scale.
- **X4:** dropping the `heads % kv_heads` clause (`S:56`). The `gqa` case (`T:82`, heads 3 and kv_heads 2) fails both clauses at once. A case like heads=5, kv_heads=2 would isolate it.
- **X6:** tightening the alignment check from `% 8` to `% 16` (`S:169`). The test only checks a refused query, never an accepted 8-but-not-16-aligned one.
- **X5:** dropping the `tensor is not source` identity check (`S:112`). It is not reachable through the public API.

The ruling did not require any of these: it named M1 to M13 plus one mutant per unwitnessed refusal message. Each has a native backstop. The rule is "report, do not fix", so the lead decides.

**NIT-C: lean code.** These comments explain why, or describe what a section does, which the lean-code rule does not allow:
- `T:376` ("ENG3 stays first in the preload order, including for the device-query fixture.");
- the second half of `T:333-334` ("...for validators that require a nonempty CUDA layout");
- `PL:101` ("same checked drain, trim and single retry for session scratch"), which describes the section, although it is framed as a citation.

## Questions (no producing path for a wrong result)

**Q-1: the rotation prefetch now covers only head 0 when the visible length is below the packed capacity.**
- **Where:** `E3:1049-1051`. With `S < capacity`, where `capacity` is `codes.shape[2]` (`E3:1030`), `contiguous_heads=1`, so `pf.abytes` = `S*64` and `pf.bbytes` = `S*4`.
- **What it means:**
  - The budget admitted `B*KVH*S*64` bytes (`E3:1040-1041`), but the prefetch covers only head 0's rows: 1/(B·KVH) of the visible codes and norms.
  - Before F1, the whole packed buffer was prefetched when it fit.
  - At q17 with capacity 32768 and S = 2048 (KVH = 8), that is 128 KiB of codes instead of 1 MiB.
- **What it is not:**
  - It is memory-safe, since the range stays inside head 0's allocation.
  - It does not change any result bits, because `l2_prefetch` (`E3:217-218`) has no effect on results.
  - The lead's consumer-capacity cells passed (upper95 at most 1.166).
- **Why the V prefetch is not affected:** it already handles pitches (`c_row_bytes`, `E3:1053`).
- **Question:** is head-0-only prefetch the intended F1.8 behaviour, or should the code and norm prefetch walk every head's pitched rows, as V's does?

## Answers to the order's questions

**1. REV1 MAJOR-1: fixed.**
- **Production run:** in a scratch copy of the F1 export, `pytest tests/test_apa_ds1def_host.py` with only `PYTHONPATH` set (no `LD_PRELOAD`, no `_ds1def_host`, no harness on `sys.path`) gives **96 passed in 31.17s** (Probe 1). `-rs` shows no skips, and `T` has no `skip`, `xfail` or `importorskip` (grep, empty).
- **How it counts calls:** the module fixture (`T:19-33`) compiles production `tests/support/cudart_count.c`. That file is identical to main (Probe 0). The fixture also compiles a test-local device-query shim.
- **Subprocess isolation:** `run_case` (`T:36-45`) sets its own preload inside a subprocess, with the counter first.
- **No harness reference:** grep finds no `scripts`, `_ds1def`, `cuda_trace` or harness reference in `T`.
- **Dependency:** a C compiler (`cc`) is needed, the same as the ENG3 tests.

**2. REV1 MINOR-2: fixed.** I ran my own one-line mutants against a scratch copy (Probe 2). All 14 are killed:

| Mutant | What it changes | Killing test |
|---|---|---|
| M1 | drops the grid-size range clause | `test_constructor[range-grid]` |
| M2 | drops the `batch * heads` clause | `[range-query]` |
| M3 | drops the visible-capacity clause | `[range-visible]` |
| M4 | min changed to max | `[capacity]` |
| M5 | drops the append capacity check | `test_session[over-capacity]` |
| M6 | drops `_check_binding` in append | `[append-stale]` |
| M7 | drops the overlap refusal | `[overlap]` |
| M8 | drops the alignment refusal | `[alignment]` |
| M9 | swaps K and V in decode | `[decode-args]` |
| M10 | publishes without advancing | `[publish]` |
| M11 | drops the pickle guard | `[pickle]` |
| M12 | GQA bound 8 changed to 9 | `test_constructor[gqa-nine]` |
| M13 | drops the owner check before decode | `test_session[owner]` |
| U1 | drops "requires a packed EB3 build" | `test_constructor[unpacked]` |

- **Refusals REV1 named:** each now has an exact-message, zero-call witness: overlap, 8-byte alignment, pickle, the GQA bound, the packed-build refusal, the three range clauses, append capacity, and append binding.
- **Selector-skipped environment checks:** `test_existing_env_checks` (`T:243-249` and `:316-321`) pins `APA_FXTC1_VARIANT` and `APA_P1_EARLY_COUNTER` with exact messages and 0 calls. It covers `eb3_run`, `eb3_run_pitched`, `apa_eb3` and `apa_eb3_pitched`, which are all the default-build callers of `apa_eb3_run`. The other caller, `bindings.cpp:3023`, exists only in the hooks build.
- **Legacy check on base:** the same legacy witnesses pass on the **B** export: 57 passed (Probe 4).
- **Remaining gaps:** see NIT-B.

**3. REV1 MINOR-3: fixed.**
- **The control:** `test_counter_positive_control` (`T:400-408`) asserts that `count() - before >= 1` across `tc.tensor([1.0], device="cuda")`, which fails in the real runtime under the counter.
- **A second positive count:** `test_constructor[wrong-current-device]` (`T:113-116`) asserts exactly `calls=1` through `_spo2._session_require_device`.
- **Coverage:** `_spo2` and `_C` live in the same `.so` (only `_tensor_cuda.cpython-312-...so` is in the export), so both controls cover the module under test.

**4. NIT-1 and NIT-2: fixed.**
- **NIT-1:** the comparison and its message are removed (`S:108-114`), and the message is also removed from the registered order (`scripts/apa_ds1def_register.py:296-297`). The counter is left with only a harness reader (NIT-A).
- **NIT-2:** the property is `visible_capacity` (`S:87-89`), and the constructor's `capacity` is unchanged.
  - Readers updated: `S:141`, `session_gpu.py:165` and `T:130`.
  - grep finds no remaining `.capacity` reader on a session object (`replay.py:163` is an unrelated `CAPACITY` module).

**5. Q-a, per ruling 1: yes.** On `cudaErrorMemoryAllocation` (`PL:103`), the session allocator:
1. clears the error with `cudaGetLastError()` (`PL:104`);
2. drains with `check_cuda_status(cudaStreamSynchronize(0),"ApaDecodeSession (cudaMallocAsync OOM retry)","cudaStreamSynchronize (drain)")`, which raises if the drain fails (`PL:105`);
3. calls `empty_cache()` (`PL:106`);
4. retries exactly once (`PL:107`), then runs a checked final status (`PL:109`).

How it compares with `Storage::Storage`:
- **Same steps:** `kernels.cu:240-262` runs the same four steps in the same order, with the same primitives.
- **Different but allowed:**
  - the label;
  - the final message form, which is "the existing message form" under R1.1;
  - session scratch does not call `init_default_pool()`, which is unchanged from before F1.
- **Cache allocations:** K, V, codes, scales and tables now go through the `Storage` constructor itself (`PL:97` with `scratch=false`), so they get exactly Storage's sequence.
- **Untouched:** `kernels.cu` and `core.h` have an empty `git diff --stat` and equal main (Probe 0).
- **Structural test:** `T:57-73` kills the two registered mutants (drop the retry, drop the drain check), plus a swapped trim and drain, and a dropped error clear (Probe 2: C1 to C4).

**6. Q-b: yes, by reading.** No GPU witness was run; the two-device case is unscored, as ruled.
- **Deleter:** every session `Storage` gets the deleter `apa_session_release` (`PL:69-89`, attached at `:97`).
- **Pooled storage:** it reads the current device, switches to `storage->device.index` if different, frees through `~Storage` (`cudaFreeAsync(ptr,0)` on that device's legacy stream), then restores the caller's device.
- **Failed restore:** it is recorded by `note_core_unraisable`, and the error slot is consumed.
- **Failed get or set before the free:** the pointer is deliberately leaked and counted (`note_storage_free_failure`). This is safe at interpreter teardown, when the runtime is unloading.
- **No throws:**
  - the deleter is `noexcept`;
  - every helper it calls is `noexcept`;
  - `~Storage` is implicitly `noexcept`.
- **After an exception:**
  - if `shared_ptr` construction throws, the deleter still runs;
  - if the drain or final check throws in the scratch path, the free runs with a null or freshly allocated pointer, which is handled.
- **Labels match the allocating device:**
  - arena and `out` are allocated after `TicketDeviceGuard` and `require_device` (`E3:991-1008`);
  - prepare scratch is allocated inside `CheckedDeviceGuard` (`PL:203-206`);
  - cache allocations come after `require_device` (`PL:114-116`).
- **Non-pooled storage** is freed by `~Storage`'s `cudaFree` on the current device, exactly as Storage frees everywhere else in the engine.

**7. Q-c: yes.**
- **Session budget:** from visible rows, `B*KVH*S*{64, 4}` (`E3:1040-1041`); `v_bytes` was already S-based.
- **Legacy budget:** byte-equivalent. The legacy branch still uses `codes.numel()` and `sc.numel()*4`, and `pf.abytes`/`pf.bbytes` are unchanged; the only edit is dropping a redundant `(int64_t)` cast on `B`, which is already int64.
- **R2.1 is intact (Probe 5).** On B, the prior product and F1:
  - the first `std::vector<NDArray> apa_eb3_run(` is at the same offset (44503, two occurrences);
  - the first code line is the same (`apa_spo_require_attention_extents(...)`);
  - all 31 throw lines match, in order;
  - `if(timeline && G!=2 && G!=4)` is present;
  - there is one `NDArray arena(`;
  - all 14 launches match, in order.
- The only body change is the budget block, which `diff` shows.
- **Separate speed question:** Q-1.

**8. Q-d: yes.**
- **Required keyword:** `scale` is keyword-only (`S:44`); omitting it gives `TypeError ... missing 1 required keyword-only argument: 'scale'`.
- **The check:** `struct.pack("!f", scale)` must equal `3db504f3` (`S:14`, `S:65-70`). Pack errors become a refusal.
- **Placement:** after the device-string check and before the packed-build check and the first CUDA call. That matches the registered order, and 0 calls are counted under the counter (`T:90-95`).
- **Accepted (Probe 6):** `1/sqrt(128)`, `128**-0.5`, `np.float32`, `np.float64` and `Decimal(repr(...))`. These reach the device query and fail there only because no GPU is visible.
- **Refused** with `ApaDecodeSession: scale must be float32(1/sqrt(128))`:
  - the next float32 up, and float64 offsets of +3e-9 and +4e-9;
  - negative values, NaN, -NaN and inf;
  - the integers 0 and 1, and `True`;
  - `1e300` and `10**400`;
  - a string, `None`, a `Fraction`, a complex number, a numpy array and a list.
- **Moving the check after the device call** is killed (Probe 2, X2b, `test_constructor[scale-neighbor]`).

**9. New defects: none at BLOCKING, MAJOR or MINOR.**
- **New private bindings:** `_session_allocate` and `_session_upload_table` (`bindings.cpp:3144-3150`) check the device first and keep the prefix (Probe 7).
- **Table upload:** it copies `numel*dtype_size` from a contiguous CPU float32 source, the same as the old `NDArray::to` (`kernels.cu:1031-1038`).
- **Remaining items:** NIT-A to NIT-C and Q-1.

## Operand census (Probe 8: `git grep` at both commits)

| Changed native function | Callers at `a3b0a3ac0` |
|---|---|
| `apa_eb3_run` (definition `E3:920`) | `E3:1163` (15-argument overload), `E3:1168` (`apa_eb3_run_pitched`), `E3:1180` (`apa_session_decode`, `session=true`), `bindings.cpp:3023` (hooks-build `_p1_test_run`), `bindings.cpp:3130` |
| `apa_session_empty` (`PL:91`) | `E3:1007`, `E3:1008`, `PL:116` (`scratch=false`), `PL:206` |
| `apa_session_allocate` (`PL:114`) | `PL:120`, `bindings.cpp:3145` → `S:79-83` |
| `apa_session_upload_table` (`PL:119`) | `bindings.cpp:3150` → `S:28` |
| `apa_session_release` (`PL:69`) | `PL:97` only |
| `apa_session_require_device` | `E3:991`, `PL:115`, `PL:308`, `bindings.cpp:3143` → `S:73` |

## Probes

All probes ran on CPU only with `CUDA_VISIBLE_DEVICES=` empty. Scratch is `/tmp/ds1def_rev2_s/`, and `P/tensor_cuda` there is a copy of the F1 export's `tests`, `tensor_cuda` and `src`. Every command ran under `timeout`.

- **Probe 0 (sources):** sha256 of `git show a3b0a3ac0:<f>` against the export copy, for `apa_decode_session.py`, `ops.h`, `bindings.cpp`, `eb3.cuh`, `packed_launcher.cuh`, the test, `kernels.cu`, `core.h`, `cudart_count.c` and `__init__.py`. Result: **all MATCH**. `kernels.cu`, `core.h` and `cudart_count.c` also equal main `6010c96e`.
- **Probe 1 (plain production run):**
  - command: `cd P/tensor_cuda && CUDA_VISIBLE_DEVICES= PYTHONPATH=$D python3 -B -m pytest -q -p no:cacheprovider --basetemp=... -rs tests/test_apa_ds1def_host.py`
  - result: `96 passed in 31.17s`, no skips. `env | grep LD_PRELOAD|PYTHONPATH` before the run was empty.
- **Probe 2 (mutants, `probes/mut.py`, each run with `-x`; sources restored and `cmp`-verified as `RESTORED-IDENTICAL`):**
  - **Killed:** M1 to M13 and U1, all as in the table under question 2.
  - **Killed (scale):**
    - X1, dropping the scale check: `[scale-neighbor]`;
    - X2b, moving it after the device call: `[scale-neighbor]`;
    - X3, packing as `!d`: `[unpacked]`.
  - **Killed (other):** X7, checking overlap on k only: `[overlap]`; X8, decoding `visible-1` rows: `[publish]`.
  - **Killed (allocator), all by `test_session_allocator_oom_retry`:** C1 drop retry, C2 drop drain check, C3 swap trim and drain, C4 drop error clear.
  - **Survived** (NIT-B), each `96 passed`: X4 divisibility, X5 identity, X6 `%16`, X9 scale after unpacked.
  - X2 was an equivalent mutant of mine, a no-op, and is superseded by X2b.
- **Probe 3:** the NIT-B mutant rows above.
- **Probe 4 (legacy witnesses on base):** `PYTHONPATH=B/export/tensor_cuda pytest -k "existing or positive_control"` gives `57 passed, 39 deselected in 18.86s`.
- **Probe 5 (`probes/r21.py`):** B, prev and P all show offset 44503, count 2, the same first code line, `timeline G: True`, `arena: 1`, 31 throws and 14 launches; throws and launches are equal prev-to-P and B-to-P. `diff` of the function body between prev and P shows only the budget lines 120 and 126.
- **Probe 6 (`probes/scale.py`, F1 export):**
  ```
  [1/sqrt(128)] RuntimeError: ApaDecodeSession: cudaGetDevice failed: cudaErrorNoDevice: ...
  [np.float32] / [np.float64] / [Decimal exact repr]: same (accepted)
  [next f32 up] / [float64 +3e-9] / [negative] / [nan] / [inf] / [int 0] / [True] / [10**400] / [str] / [None] / [complex] / [list]: ValueError: ApaDecodeSession: scale must be float32(1/sqrt(128))
  [missing scale] ApaDecodeSession.__init__() missing 1 required keyword-only argument: 'scale'
  ```
- **Probe 7 (`probes/priv.py`):**
  ```
  [allocate ok] RuntimeError: ApaDecodeSession: cudaGetDevice failed: cudaErrorNoDevice ...
  [allocate neg index] RuntimeError: ApaDecodeSession: cudaGetDevice failed: ...
  [upload cpu f32] RuntimeError: ApaDecodeSession: cudaGetDevice failed: ...
  [upload bf16] ValueError: ApaDecodeSession: table source must be CPU float32
  ```
  B export: `B has ApaDecodeSession: False B _session_allocate: False`.
- **Probe 8 (census):** `git grep -n "apa_session_\|_session_\|apa_eb3_run" <commit> -- tensor_cuda/src tensor_cuda/tensor_cuda tensor_cuda/include` at both commits; results are in the table above.

## Prior art

I propose no new algorithm. Probe 2 is ordinary mutation testing (DeMillo, Lipton and Sayward, 1978). Call counting uses ENG3's production LD_PRELOAD counter unchanged. The F1 code-site citations I checked look plausible: Mowry, Lam and Gupta 1992 for software prefetching; Meszaros 2007 for test stubs; CUDA 11.2 (2020) for `cudaMallocAsync`. They are unverified here; the lead should check them.

## Files read

Worktree root: `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1def`.
- **House rules and order:** `/mnt/Shared/HOUSE_RULES.md`, `orders/APA_DS1DEF_REV2_REVIEW.md`.
- **Prior review and rulings:** `artifacts/apa_ds1def_rev1/REPORT.md`, `orders/APA_DS1DEF_F1_FIXES.md`, `orders/APA_DS1DEF_F1_RULING1.md`, and `orders/APA_DS1DEF_I1_R2_LEGACY_SOURCE.md` (the R2.1 section).
- **The fix diff** `git diff f5a31c2b3 a3b0a3ac0 -- tensor_cuda/ ':!tensor_cuda/build-*'`, all six files.
- **At `a3b0a3ac0`:**
  - `apa_decode_session.py` and `test_apa_ds1def_host.py` in full; the prior test, in part;
  - `eb3.cuh` (lines 189-230 and 915-1075);
  - `packed_launcher.cuh` (lines 1-20, 55-125, 195-215 and 295-360);
  - `kernels.cu` (lines 160-300, 320-350, 560-640 and 1025-1040);
  - `core.h` (grep);
  - `bindings.cpp` (lines 3005-3030 and 3141-3150);
  - `tests/support/cudart_count.c` (head).
- **Harness, via grep only:** `scripts/apa_ds1def_register.py` (lines 285-305), `scripts/apa_ds1def_mutants.py`, `scripts/apa_ds1def_harness/session_gpu.py`, `replay.py`, `apa_ab1_arms.py`, `append_rows.py` and `recovery.py`.
- **Receipts:** `artifacts/apa_ds1def_impl/f1/r2/STAGED_MANIFEST.json`, `refusal_order.construction` only, plus a directory listing of `f1/r2/`.
- **Not read:** every seat `REPORT.md` and `LEDGER.md` under `artifacts/apa_ds1def_impl/`, every APA-DS1DEF CHANGELOG entry, and `logs/`.

**Hygiene:** I edited no files outside `/tmp/ds1def_rev2_s/`, made no git writes, deleted nothing, used no GPU and spawned no subagents. Scratch is left in place under `/tmp/ds1def_rev2_s/`: `P/`, `probes/`, the `bt*` pytest base temps, and copies of `eb3_*.cuh`, `pl_P.cuh`, `kernels.cu`, `core.h` and `test_*.py`.
