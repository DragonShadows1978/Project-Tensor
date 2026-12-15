# ENG8A-F2 seat report (Claude Opus 5.5 Agent seat): report (Claude Opus 5.5, high effort)

Filed verbatim by the lead from the seat's final message (order orders/ENG8A_F2_REV2_FIXES.md (4633339b0)).

## ENG8A-F2 seat report (Claude Opus 5.5 Agent seat, order 4633339b0)

**Verdict: my part of the round passes. The GPU gates are staged and have not run on a device.**
- **Reproduction:** every reproducible finding reproduced on Build F before any edit. REV2-F02 and REV2-F05 are missing evidence and needed none, as the order says.
- **CPU gates:** all fixed in Build G (`00dd2070…`). GG0, GG1, GG2, GG3, GG6 and GG7 pass.
- **Mutants:** all four CPU mutants (mG1 to mG4) are KILLED, each with its marker in the killing row.
- **GPU:** GG4 and the GPU mutant mG5 are staged in 6 lines. Every dry run exits 78.
- **Not yet run on a device:** the new R-G2 row, and the R-F5, R-F1 and R-F2 rows re-run on G.

### Gates
- **GG0: PASS.** Reproduced on F before any edit (`GG0_REPRODUCE_F.json`). Receipts are below.
- **GG1: PASS.** 53 new rows, all passing on G. On F, 18 of them fail. Rows are below.
- **GG2: PASS.** 5 rows, all passing on G. On F, 5 fail, and 2 of those end the child process.
- **GG3: PASS.** 59 differences, all of them listed new IDs. 0 existing IDs changed.
- **GG4: STAGED.** Lines `gg4_G` and `gpu_G_01` to `gpu_G_04`.
- **GG5:** the CPU mutants mG1 to mG4 are KILLED. mG5 is STAGED (`mut_mG5`).
- **GG6: PASS.** `CLEANUP_CENSUS.json` covers all 8 paths the review names. It has 45 rows with file:line, and lists the search terms and the files read.
- **GG7: PASS.** I wrote only inside the writable set. No GPU use, no git writes, nothing deleted.

### Diff summary per ruling
The diffs are `source.diff` (f1df887e…) and `test_change.diff` (b5cfb2dc…). 4 tracked files changed, +300/−11. The test files have 0 removed lines.

- **R-G1, `functional.py` (+20/−8):**
  - The type gate now also refuses `np.timedelta64`, with the existing message "causal_pv: <arg> must be an int (got timedelta64)".
  - Right after the type checks, the three integer arguments are converted with `operator.index`. All later comparisons and arithmetic use the converted ints: the range checks, the geometry check, `_causal_hi`, and `hi - window` (the old `int()` call is gone).
  - The new `_int_text(v)` gives the decimal text when |v| < 10**40. Otherwise it gives "a positive|negative integer of N bits".
  - Every integer-formatting message of `causal_pv` uses `_int_text`: range, rank, rank floor, window and geometry. For values of 40 digits or fewer, the messages are unchanged.
  - `_causal_hi` is unchanged, because it now receives the converted ints.
- **R-G2, `test_eng8a_gpu.py` (+26):** new row `test_gg4_rg2_masked_pv_weights_grad`.
  - It calls `F._masked_pv` directly with leaf weights and value, a `-inf` mask over 4 rows and 8 keys, and non-finite keys 2 and 6.
  - That gives 3 distinct visibility patterns (confirmed by the host-side check in HOST_PROOF).
  - It compares the output, `weights.grad` and `value.grad` bitwise against `composed_rows`. Operands are dyadic.
  - The existing SDPA row is unchanged.
- **R-G3:** census only. No `tensor_cuda/src` file needs a fix.
- **R-G4, `bp_op_timing.h` (+30/−3):**
  - `check()` now builds the report, consumes the error slot (`cudaGetLastError`), then throws. The message is unchanged.
  - `~Scope` compares `std::uncaught_exceptions()` with the count taken at construction:
    - if an exception is active, it calls the new `drop(index) noexcept`;
    - otherwise it calls `end(index)` as before.
  - `drop`:
    - destroys the scope's own two events and consumes each failure;
    - pops the stack and erases the row;
    - also pops and erases any stale row a failed `end()` left above it, without destroying that row's events.

### Module sha256s
| Build | module sha256 | source map |
|---|---|---|
| F (reference, read-only) | e34fea05f1e6c00a7d3bd8f282f90154e954a34d35b7365b3083e155c0e60208 | a588df3a0da20374924b5557fc14839ba2490b27d433d5fe833292386238160b |
| G | 00dd20701507fd8999158e7f453e78a25e8864dccd2de82f02f879330dd50fd0 | 3ac6c607f1ffb0f11c043b723b587041dc8c4996bae10700b3a7c1e6bf931235 |
| mG4 | 404ee4fa223cbcba575944d4b84379eb7e9140365f4ebc4848e070a1c5907da3 | patched header a4cc8199… |
| mG1, mG2, mG3, mG5 | G's module (00dd2070…) plus a patched `functional.py` (68fcf290…, 197846d9…, 866e7daa…, 6f6d9a16…) | — |

- G's source map differs from F's in exactly 2 files: `functional.py` (33d3db08…) and `bp_op_timing.h` (6b0e509d…).
- G's suite tree differs from F's `TREE_F` in exactly those 2 files plus the two test files.

### GG0 reproduction receipts (Build F, before any edit; `GG0_REPRODUCE_F.json`)
- **REV2-F01:**
  - Called directly, `_causal_hi` gives the wrong `hi` at 36 of 66 GF3 points for each of uint8, uint16, uint32 and uint64. Example: `first=-2**63`, chunk 4, keys 6 gives `[6]*8` against the reference `[0]*8`.
  - Through `tc.causal_pv` with `chunk_rows=np.uint8(4)` and `first_query=0`: `hi=[6,6,6,6,6,6,6,6]` against the reference `[1,2,3,4,1,2,3,4]`.
- **REV2-F03:** `first_query=10**5000` and `window=10**5000` both raise ValueError "Exceeds the limit (4300 digits) for integer string conversion; use sys.set_int_max_str_digits() to increase the limit", with 0 calls.
- **REV2-F04:**
  - `first_query` or `window` with unit D: TypeError "int() argument must be a string, a bytes-like object or a real number, not 'datetime.timedelta'".
  - With unit ns: accepted. The call reaches the scan and matmul (7 CUDA calls) and ends in "matmul: cuBLAS GEMM returned CUBLAS_STATUS_NOT_INITIALIZED (1)".
  - `chunk_rows` with either unit: UFuncTypeError "ufunc 'remainder' cannot use operands with types dtype('int64') and dtype('<m8[D]')" (or `[ns]`).
- **bp::Scope residual:**
  - Unwind row: the child exits −6 with "terminate called after throwing an instance of 'std::runtime_error' what(): invalid argument".
  - Normal exit through a Scope, `bp_end` and `bp_begin`: RuntimeError "invalid argument" with slot 1.
- **After the fix (`GG0_AFTER_G.json`), every signal is gone:**
  - `hi` through `causal_pv` equals the reference.
  - The huge values give OverflowError "causal_pv: first_query must fit a signed 64-bit integer (got a positive integer of 16610 bits)", and the same for `window`.
  - Both timedelta units give TypeError "causal_pv: <arg> must be an int (got timedelta64)" for all three arguments, with 0 calls.
  - bp unwind: ValueError propagates, slot 0, and the replay and vjp rows are dropped.
  - bp normal exits: the same message, with slot 0.

### Census table (`CLEANUP_CENSUS.json`; 45 rows: 25 consume on failure, 12 cannot leave the slot set, 8 need the fix)
| Site | Kind | Classification | Action |
|---|---|---|---|
| kernels.cu:216-225 | `empty_cache` trim | consumes on failure | — |
| kernels.cu:255-266 | Storage OOM cleanup and retry | consumes (drain via `check_cuda_status`) | — |
| kernels.cu:446-454 | `CheckedDeviceGuard::restore` | consumes (`throw_after_consuming`) | — |
| kernels.cu:5901-5914 | embedding index-record reset before refusal | consumes | — |
| packed_launcher.cuh:103-109 | session OOM cleanup and retry | consumes | — |
| eb3.cuh:155-162 | `early_counter_finish` ticket reset (hooks build only) | consumes | — |
| eb3.cuh:1155, eb4.cuh:851 | its call sites (hooks build only) | consumes | — |
| kernels.cu:200-213, 241-246, 5893-5896 (fresh read) | pool setup, `set_alloc_pooling`, first-use record reset | consumes | — |
| kernels.cu:6662-6669 (fresh read) | `ApaDfStageTimer` constructor | consumes (no destructor on a failed constructor) | leak residual, not a slot issue |
| packed_launcher.cuh:93-111; eb3.cuh:140-148 (fresh read) | deleter registration and allocation; `early_counter_check` | consumes | — |
| bindings.cpp:1667-1668, 1745, 1758-1785, 1802, 1822 | exit-report `cudaGetErrorName`/`String` lookups | cannot leave the slot set | — |
| bindings.cpp:423-456, 742, 952-955 | export context and capsule callbacks | cannot leave the slot set (only `~Storage`, which consumes) | — |
| bp_op_timing.h:89-114 | `~Scope`, `drop` | needs the fix | FIXED (R-G4) |
| bp_op_timing.h:31-46, 66-88 | `check`, `sample`, `begin`, `end` | needs the fix | FIXED (R-G4) |
| bp_op_timing.h:47-58 | `wall_begin`, `wall_end` | needs the fix | changed through the shared `check()` (Deviation 1) |
| 26 carried F1 rows | — | unchanged after re-reading | — |

**How completeness was established:**
- I read all 8 named paths.
- I searched `tensor_cuda/src` and `tensor_cuda/include`, and opened every hit. The search terms:
  - destructors `~X()`;
  - `catch (`;
  - `cudaFree` / `cudaFreeAsync`;
  - `cudaEventDestroy`;
  - stream and graph destroys (0 hits);
  - `cudaMemPoolTrimTo`;
  - `empty_cache()`;
  - `cudaSetDevice(`;
  - custom deleters `unique_ptr<…,` / `shared_ptr<…>(…,`;
  - host free calls (0 hits);
  - resets and drains: `cudaMemset…0xFF|reset`, `cudaStreamSynchronize(0)`;
  - `cudaGetError(Name|String)`.
- The files and line ranges read are listed in the JSON.

### GG1 and GG2 rows (`GG_CPU_ROWS.json`; G, then F)
**GG1 type and conversion rows**
- `test_gg1_integer_dtype_hi[<dtype>-<arg>]`: 30 rows (10 integer types × 3 arguments).
  - The types are int8, int16, int32, int64, longlong, uint8, uint16, uint32, uint64 and ulonglong: every concrete subclass of `np.signedinteger` and `np.unsignedinteger` except `timedelta64`.
  - Each row covers the GF3 points the type can represent, for chunk in {1, 4} and keys in {1, 6}. For `window` it also covers window values {0, 1, 3, max}. Each point checks the hidden pattern (`hi` and `lo`) against the Python-int reference.
  - Result: G 30/30 pass. F fails 5: `chunk_rows` with uint8, uint16, uint32, uint64 and ulonglong.

**GG1 refusals**
- `test_gg1_refusal[<arg>-<case>]`: 21 rows. On G every row raises with 0 CUDA calls and no run of more than 40 digits in the message:
  - `bool`, `float`, `str` and `timedelta64` (D and ns) for each argument: TypeError "causal_pv: <arg> must be an int (got bool|float|str|timedelta64)".
  - `first_query` or `window` at ±10**5000: OverflowError "causal_pv: <arg> must fit a signed 64-bit integer (got a positive|negative integer of 16610 bits)".
  - `chunk_rows` at ±10**5000: ValueError "causal_pv: causal PV row geometry: chunk_rows must be a positive divisor of weights' row count 8 (got a … integer of 16610 bits)".
- On F, 12 of these rows fail:
  - every huge value: digit-limit ValueError;
  - timedelta D for `first_query`/`window`: unnamed int() TypeError;
  - timedelta ns for `first_query`/`window`: 7 calls, then matmul RuntimeError;
  - timedelta for `chunk_rows`: UFuncTypeError.
- `test_gg1_message_digit_boundary`:
  - `[digits40]`: 10**40−1 is formatted in full (40 nines). It passes on both builds.
  - `[digits41]`: 10**40 gives "a positive integer of 133 bits". G passes; F fails.

**GG2 rows** (each on G: the exact exception below, slot 0, then a clean upload plus `a + a`)

| Row | G | F |
|---|---|---|
| gg2_unwind | ValueError "eng8af2 replay refusal" propagates; 4 injected failures consumed; replay and vjp rows dropped; `bp_configure(False)` succeeds | child exit −6 |
| gg2_nested_normal_exit | RuntimeError "invalid argument"; slot 0 | child exit −6 (stack mismatch thrown during the unwind) |
| gg2_scope_normal | RuntimeError "invalid argument"; slot 0 | same message, slot 1 |
| gg2_end | RuntimeError "invalid argument"; slot 0 | same message, slot 1 |
| gg2_begin | RuntimeError "invalid argument"; slot 0 | same message, slot 1 |

### GG3 per-ID result and intended changes
- **Run:** lane `CUDA_VISIBLE_DEVICES=99`, the same exclusion as GF5, in its own scope.
- **Build F (recorded cpu99_F):** 6250 IDs, 3100 passed / 2451 failed / 699 skipped.
- **Build G:** 6309 IDs, 3158 passed / 2451 failed / 700 skipped.
- Both builds have the same collection error (`test_selector_accuracy.py`). Tests wrote nothing into the tree.
- **Verdict: PASS.** 59 differences, all of them listed new IDs (58 passed, 1 skipped). `existing_ids_changed` is empty (`GG3_CPU_COMPARE.json`).
- **Intended changes** (`INTENDED_CHANGES.json`, written 13:10:58 UTC, before the after-run): exactly 59 new IDs.
  - `test_eng8a_stand_in.py::test_gg1_integer_dtype_hi[{int16,int32,int64,int8,longlong,uint16,uint32,uint64,uint8,ulonglong}-{chunk_rows,first_query,window}]` (30)
  - `test_eng8a_stand_in.py::test_gg1_refusal[{chunk_rows,first_query,window}-{bool,float,huge_neg,huge_pos,str,timedelta_D,timedelta_ns}]` (21)
  - `test_eng8a_stand_in.py::test_gg1_message_digit_boundary[{digits40,digits41}]` (2)
  - `test_eng8a_stand_in.py::test_gg2_bp_scope[{gg2_begin,gg2_end,gg2_nested_normal_exit,gg2_scope_normal,gg2_unwind}]` (5)
  - `test_eng8a_gpu.py::test_gg4_rg2_masked_pv_weights_grad` (1)

### Mutant table (`MUTANTS.json` written 13:19:22 UTC, before any mutant ran; `MUTANT_RESULTS.json`)
| Mutant | Result |
|---|---|
| mG1 | KILLED: `test_gg1_integer_dtype_hi[uint8-chunk_rows]` fails (`[[False],[False]] != [[True],[True]]` at `first=-2**63`); marker present |
| mG2 | KILLED: `test_gg1_refusal[first_query-timedelta_D]` gives the unnamed TypeError "'numpy.timedelta64' object cannot be interpreted as an integer"; marker present |
| mG3 | KILLED: `test_gg1_refusal[first_query-huge_pos]` gives the digit-limit ValueError; marker present |
| mG4 | KILLED: `test_gg2_bp_scope[gg2_unwind]` child exits −6 with "terminate called after throwing…"; marker present |
| mG5 | STAGED (`mut_mG5`): killing row `test_gg4_rg2_masked_pv_weights_grad` |

### Staged GPU lines (`GPU_LINES.json`)
- **How to run:** `python3 -B -P scripts/eng8af2_gpu_line.py run <line>` from the worktree root.
- **After all lines:** `scripts/eng8af2_gpu_verdict.py`.

| Line | Command (after `forge-gpu-run --min <s> --max 540 --label eng8af2-<line> --`) | --min | Dry-run exit |
|---|---|---|---|
| gg4_G | `timeout 300s python3 -B -P scripts/eng8af2_gpu_step.py gg4_G`: 32 rows (R-G2 row, GF4's 14 rows, GA4/GA5's 17 rows); finite-V records compared bitwise with F's T22 records | 180 | 78 |
| mut_mG5 | `timeout 300s … mut_mG5` | 120 | 78 |
| gpu_G_01 … gpu_G_04 | `timeout 500s … gpu_G_0N`: suite parts, budget 360 s; compared gpu_F (T22) against gpu_G | 480 | 78 each |

- **Dry runs:** every dry run shows budget 540 ≥ min, and none left a governor or lease record.
- **Host proof** (`HOST_PROOF.json`): 33 step rows, every entry precondition holds, and each stops at its first cuBLAS/cuBLASLt call. The R-G2 row's mask has 3 distinct patterns on the host. Helpers and the verdict driver give the expected verdicts on constructed passing and failing sets.
- **Lease side** (`LEASE_SIDE.json`): `gg4_G`, `mut_mG5` and `gpu_G_01` run under bwrap with no NVIDIA device nodes. All exit 0 with RESULT.json.
- **Write-once paths:** `artifacts/eng8a_f2/gpu/<line>/`, `artifacts/eng8a_f2/suite/gpu_G/part_<n>/` and `/tmp/eng8af2_pt/gpu_*`.

### CHANGELOG entry
```
## 2026-12-15 — ENG8A-F2 (orders/ENG8A_F2_REV2_FIXES.md), commit:
- tc.causal_pv argument contract (R-G1; ENG8AREV2-F01, F03, F04): chunk_rows, first_query and window must be a Python int
  (not bool) or a NumPy integer scalar other than np.timedelta64, else TypeError "causal_pv: <arg> must be an int (got <type>)".
  Each is converted with operator.index right after the type checks; every later comparison and all arithmetic
  (range, geometry, _causal_hi, hi - window) use the converted ints, so an unsigned NumPy chunk_rows no longer wraps the
  clamp bound. No causal_pv message formats an integer of more than 40 digits: such a value is written as "a positive|
  negative integer of N bits" (new private functional._int_text), so every refusal names causal_pv and the argument.
- Tests: a GPU row calls functional._masked_pv directly with leaf weights, a -inf mask and 3 visibility patterns, and
  compares weights.grad and value.grad bitwise with the per-row composed reference (R-G2; ENG8AREV2-F02). Visible
  non-finite keys stay in reference and result (the semantics). The SDPA row stays: its q.grad is dWeights' observable image.
- Cleanup census completed (R-G3; ENG8AREV2-F05): artifacts/eng8a_f2/CLEANUP_CENSUS.json, 45 rows, search terms listed;
  no tensor_cuda/src change needed.
- include/tc/bp_op_timing.h (R-G4; F1 census residual): bp::check builds its report, consumes the CUDA error slot, then
  throws (message unchanged); this covers bp::begin, bp::end and sample, and through the shared check() also wall_begin
  and wall_end. bp::Scope's destructor never throws while an exception is active (std::uncaught_exceptions() above its
  count at construction): it destroys the scope's events, consuming each failed call, and drops the row (and any stale
  row a failed end() left above it). On a normal exit end() raises as before. Acknowledged limitation: a failed end() on a
  normal exit still leaves its index on the timer stack, as before (bp_configure then reports unclosed scopes).
- Tests: stand-in rows for every NumPy integer type x argument, the type and huge-value refusals with 0 CUDA calls, the
  40-digit boundary, and bp::Scope unwind / nested / normal-exit / bp_begin / bp_end, with a test-only row-support library
  (cudaMemGetInfo and cudaMemPoolGetAttribute host stubs) compiled by the new rows.
```

### Deviations
1. **`wall_begin` and `wall_end`** also take R-A2's form, because they share `check()` with `begin`/`end`. R-G4 names only `begin`, `end` and the Scope. I chose one mechanism over a second checker. Their messages are unchanged.
2. **A failed `end()` on a normal exit** still leaves its index on the stack, as in F. `bp_configure` then raises "BP timer has unclosed scopes" (seen on F and G in GG0). This is not re-opened, under R-G6. `drop()` pops such stale entries above an unwinding scope without destroying their events. That risks a leak rather than destroying an event twice.
3. **The stand-in does not execute the mask's slice kernel.** So under the stand-in, `_pv_hiding` saw 1 pattern for the R-G2 row. The host proof now checks the uploaded mask on the host (3 patterns) as that row's precondition. This was a design change to my own script, not an exception repair.
4. **Additions beyond the minimum:**
   - the GA4/GA5 rows in `gg4_G`, to compare finite-V records bitwise with F (R-G5 evidence);
   - the GG2 row `gg2_nested_normal_exit`;
   - the two 40-digit boundary rows.
5. **`_causal_hi` is unchanged.** Called directly with a NumPy unsigned chunk size, it still wraps (36 of 66 points per type in `GG0_AFTER_G.json`). That is deliberate: `causal_pv` passes it converted ints, and mG1 depends on it.
6. **L56(a) slip:** the first `eng8af2_tree.py pkg` call was given the wrong source root. It wrote nothing, and I re-ran it.
7. **Census timing:** I read the census paths before the edits, but wrote the JSON (08:08) after Build G. No `src` row needed a fix.
8. **Lease side:** the run created the empty folders `artifacts/eng8a_f2/gpu` and `artifacts/eng8a_f2/suite/gpu_G` before its tmpfs mounts, as F1's did.
9. **Lean-code pass:** not done on existing comments. My new comments are only the prior-art tags at each code site.

### Files written
All paths are under `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/`.
- **Product:** `tensor_cuda/tensor_cuda/functional.py`, `tensor_cuda/include/tc/bp_op_timing.h`
- **Tests:** `tensor_cuda/tests/test_eng8a_stand_in.py` (+224), `tensor_cuda/tests/test_eng8a_gpu.py` (+26)
- **Scripts:** `scripts/eng8af2_{gg0,build,tree,suite,compare,mutants,cpu_rows,gpu_step,gpu_line,gpu_verdict,host_proof,lease_side}.py`
- **Receipts** in `artifacts/eng8a_f2/`:
  - `LEDGER.txt`, `preflight_L01.txt`, `L58_CENSUS.txt`
  - `GG0_REPRODUCE_F.json`, `GG0_AFTER_G.json`, `CLEANUP_CENSUS.json`
  - `INTENDED_CHANGES.json`, `GG3_CPU_COMPARE.json`, `GG_CPU_ROWS.json`, `cpu_rows/{F,G}/`
  - `suite/` (`TREE_G.json`, `cpu99_G/`, empty `gpu_G/`)
  - `MUTANTS.json`, `MUTANT_RESULTS.json`, `mutants/build/`
  - `GPU_LINES.json`, `gpu_dry/` (6 files), empty `gpu/`, `HOST_PROOF.json`, `LEASE_SIDE.json`
  - `OPERAND_CENSUS.txt`, `COPIED_SCRIPTS.json`, `source.diff`, `test_change.diff`
  - `build/` (`BUILD_G.json`, `PKG_G.json`, `build_receipts*`)
- **Build:** `tensor_cuda/build-eng8a/G/` (65 MB)
- **Logs:** `logs/eng8af2_{build_G,build_mG4,suite_cpu99_G,lease_side}.log`
- **Scratch, left in place:** `/tmp/eng8af2_src_G` (22 MB), `/tmp/eng8af2_tree_G` (656 MB), `/tmp/eng8af2_mut` (160 MB), `/tmp/eng8af2_pt` (201 MB), `/tmp/eng8af2_tmp`. The staged lines need `/tmp/eng8af2_mut/mG5` and `/tmp/eng8af2_tree_G`.

### Prior art
- **R-G1:**
  - Python's `operator.index` protocol (PEP 357, 2006): exact integer conversion.
  - CPython's integer string conversion limit (CVE-2020-10735; `sys.set_int_max_str_digits`, Python 3.11/3.10.7, 2022): the reason no value is formatted beyond a fixed digit count.
  - Describing a value by sign and bit length is ordinary practice. I know no specific prior art for it. Unverified, lead to check: "bit_length error message large integer".
- **R-G4:**
  - C++17 `std::uncaught_exceptions` (N4259, Herb Sutter, 2014): telling a destructor whether it runs during an unwind.
  - The CUDA Runtime error model (`cudaGetLastError` returns and resets the slot), with P1T-FIX8's report-then-consume-then-raise.
  - Dropping the open profiler row during an unwind is mine. No prior art known to me beyond scope-guard practice (Alexandrescu and Marginean, 2000; unverified, lead to check).
- **R-G2:** reverse-mode autodiff through select/where; the dyadic-exact operands are F1's design, reused here.
- **Instruments:**
  - LD_PRELOAD interposition, from this repo's stand-ins (`AUX_BP` is mine).
  - LFI library fault injection (Marinescu and Candea, 2009; unverified, lead to check).
  - bubblewrap.
- **Mutation testing:** DeMillo, Lipton and Sayward, 1978.
- **Nothing else new.**
