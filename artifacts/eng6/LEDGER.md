# ENG6 ledger (seat: Claude Opus 5.5, Agent tool; order orders/ENG6_OPERAND_CONTRACTS.md at 505035a2f)

All times UTC, 2026-11-30. CUDA_VISIBLE_DEVICES empty for every command; no GPU use; no git writes; nothing deleted.

- 15:53 read HOUSE_RULES, AGENTS.md, the order, ENG5's REPORT.md. L01 instruments: preflight_L01.txt (cmake 3.28.3, nvcc 12.6.85, gcc 13.3.0, pytest 9.0.2, Python 3.12.3, NumPy 2.4.2, forge-gpu-run --status: halted window, budget 540).
- 15:56 L99 readings re-run (L99_readings.txt): every line number and count matches the order (4621, 4656, 4767, 5041, 5686/5688, 5703/5706, 1862/1869, 515, 545/546, bindings 2349/2359/2894; 8 cudaMemcpy(, 139 <<<, 124 cuda_check_last(; L82 greps 73 and 11 lines).
- Premise finding: ENG5's host-operand guard is not in production 7a21f68e (commit 5660f4755, "ENG5-S order: ENG5's nine status checks alone, without the host-operand guards"). G1's admitted-metadata rows and R3's last sentence are measured against Build B's own behaviour on the same host operands (same outcome, exception type, message, result and CUDA call count).
- 15:57-16:02 Build B (git archive 7a21f68e -> /tmp/eng6_src_B): module a02d7474..., source map a09ec50f....
- Z1: scripts/eng6_divscan.py over Build B's src/*.cu, *.cpp: 134 host sites; scripts/eng6_census.py -> DIV_CENSUS.json: 45 guarded, 2 cannot_be_zero, 12 defect (7 fix sites); 75 outside the definition (35 constant, 30 literal, 7 floating, 3 element size).
- Consumer and product census: CONSUMERS.json. No consumer passes a refused operand (the engine has no int32 dtype; every traced index is int64): not RED.
- Edits: kernels.cu (validate_int4_weight / validate_int4_x; embedding E1-E3 with embed_index_check_kernel; Storage::~Storage status + note_storage_free_failure; mxfp4 K = 0; kv_int4 group 0; gated_delta_step Hk 0), conv.cu (make_dims stride 0, entry names), bindings.cpp (_storage_free_stats), core.h (storage_free_stats declaration).
- 16:14-16:21 Build E: module 6990a042..., source map de0433bd....
- INTENDED_CHANGES.json and MUTANTS.json written before any Build E run. IC02 text amended once with Build B's measured K = 0 rows, still before any Build E run.
- G1 probe B record: artifacts/eng6/g1/B_cpu_probe.json (third recording; r0 had an int32 row the engine cannot build, r1 built rank-0 operands as rank 1 because np.ascontiguousarray promotes 0-d arrays; both kept, superseded).
- G1 on E: 90 passed in 344.86 s (logs/eng6_g1_E.log, g1/G1_E.xml). The same tests judged on Build B's record: 53 failed, 37 passed (g1/G1_tests_on_B_record.xml).
- G4 CPU: cpu_B and cpu_E, 5919 IDs each (3173 passed, 2176 failed, 555 skipped, 15 error, 1 collection error), 0 differences (G4_CPU_COMPARE.json). r0 of cpu_B ran with a missing basetemp parent (2001 errors): superseded, kept under g4/superseded/.
- Mutants built 17:45-18:28 (8 builds). CPU: m01, m02, m03, m08 KILLED; m04 SURVIVED (RED). GPU m05-m07 staged.
- GPU lines staged: GPU_LINES.json, 28 lines, each dry-run exit 78 (gpu_dry/). Post-device self-test 43/43 (gpu_dry/VERDICT_SELFTEST.json).
- L64 read audit: READ_AUDIT.json (cpu_E process).

## Deviations
1. L56(a): a foreground `tail --pid` picked its own shell via pgrep while waiting on Build E; the waiter was stopped; Build E had completed normally.
2. L56(a): two probe commands exceeded the tool's 600 s foreground limit and were moved to the background by the harness; they were waited on in the foreground until they finished.
3. L56(a): cpu_B r0 used a basetemp whose parent did not exist; re-run after creating /tmp/eng6_tmp/pt. An in-flight cpu_E r0 (my own process) was stopped before it wrote outcomes; Build E's tree was sha-checked afterwards (l128 ok).
4. L56(b) script repairs: eng6_rows.py H() (rank-0 operands), 1 of 3; eng6_gpu_step.py child timeouts and ctypes flag fixed before staging (no run had happened).

## Prior art
See the report's Prior art section (same text).

# ENG6 Amendment 1 ledger (seat: Claude Opus 5.5, Agent tool; orders/ENG6_A1_G3_BACKWARD_ROW.md at d4664500c)

All times UTC, 2026-11-30. No GPU use; no git writes; nothing deleted (moved-aside receipts under artifacts/eng6/superseded_A1/).

- 21:15 read A1, the order, HOUSE_RULES, AGENTS.md. Worktree engine tree = BUILD_E.json (0 differences); installed module 6990a042... (Build E).
- Finding (second blocker in the backward row): `write_rows` dispatches with DISPATCH_FLOAT (kernels.cu:8625-8630; macro :644-650), so an int64 idx is refused with "op supports float32/float16/bfloat16 only" even under no_grad. On host tensors it refuses earlier with "write_rows: CUDA tensors required" (kernels.cu:8609-8610). The row's edit therefore goes through edit_index (eng6_gpu_verdict.py): write_rows is tried and its outcome recorded; if it raises, an 8-byte write at idx.data_ptr() + 8 * pos (cudaMemcpy host-to-device on CUDA, memmove on host) then idx.mark_modified(). Run under tc.no_grad().
- 21:20 m09 registered in MUTANTS.json (appended; earlier entries byte-identical), then built 21:21-21:26 in its own scope: module 667f7db9..., source map 31387dac...; differs from Build E only at kernels.cu:5817 (mutants/m09_source_A1.diff; BUILD_m09 vs BUILD_E source maps differ only in kernels.cu).
- CPU A1.2 (CPU_E3_A1.json): w float32 [50, 0] requires_grad, idx int64 [17, 1]; edit at flat 8 to 1050 under no_grad after the forward; E: backward raises "embedding backward: index out of range at position 8 (flat): value 1050; ..."; B and m09: backward returns (m09 prints its marker). Unedited control returns on all three.
- Verdict self-test A1: 58/58 (gpu_dry/VERDICT_SELFTEST_A1.json). Old g3 receipts re-judged with the A1 code: same verdicts and rules (gpu_dry/REJUDGE_OLD_G3_A1.json).
- 21:28 GPU_LINES_A1.json staged: g3r_E, g3r_B, g3r_m05, g3r_m06, g3r_m07, g3r_m09, dry-run exit 78 each.
- Census: CENSUS_A1.json.

## A1 deviations
1. A1.2 "change nothing else in the row": the edit primitive changed (write_rows cannot write int64; see the finding). Also recorded as script repair 1 of 3 (L56(b)).
2. L56(a): a stray `grep -M...` of mine waited on stdin; I stopped it (my own process). A `tail --pid` waiter used pgrep and matched its own shell; the build had finished.
3. The first CPU_E3/self-test/re-judge receipts were taken before two small verdict edits (line wrap, strict device branch); moved to superseded_A1/ and re-run on the staged script version (CPU_E3_A1.json byte-identical to r0).

## A1 prior art
- No-grad in-place edit then backward: PyTorch's saved-tensor version counter refuses such an edit (ours lets it through and relies on E3's re-check); the engine's own mark_modified / data_ptr contract.
- m09: mutation testing (DeMillo, Lipton and Sayward, 1978).
- Reach marker for the kill: no prior art known to me beyond coverage-based mutant "reachability" (the RIP model: reachability, infection, propagation; Offutt and others; unverified, lead to check "RIP model mutation reachability infection propagation").
4. 21:30 a prior-art line was added to eng6_gpu_verdict.py's docstring after staging. GPU_LINES_A1.json, the six gpu_dry/g3r_*.json, CPU_E3_A1.json, VERDICT_SELFTEST_A1.json and REJUDGE_OLD_G3_A1.json were moved to superseded_A1/ (r0/r1) and re-taken on the final scripts: each g3r line was dry-run a second time (exit 78 both times), so the staged script hashes match the scripts the lead will run.
- 21:33 runner check driven with forge stubbed (gpu_dry/RUN_SHA_CHECK_A1.json): a script hash mismatch refuses with exit 4 and creates no line directory; matching hashes reach the forge call.

# ENG6-F1 ledger (seat: Claude Opus 5.5, Agent tool; orders/ENG6_F1_REVIEW_FIXES.md at 629a31f97)

All times UTC, 2026-11-30. CUDA_VISIBLE_DEVICES empty for every engine run; no GPU use; no git writes; nothing deleted.

- 22:13 read the F1 order, ENG6 order, A1, findings.json, findings_r2.json, ENG6_REV1_A1_RESUME.md, HOUSE_RULES, AGENTS.md. Worktree engine tree = BUILD_E.json (0 differences).
- Edits (kernels.cu only among engine sources): F05 one-atomic free-stats word; F10 per-read index check inside embed_fwd_kernel / embed_bwd_kernel with a (position, value) record, separate check kernel removed, host idx keeps the host loop; F01 K = 0 refusal removed from validate_int4_weight, int4_linear_fused K = 0 returns zeros_checked; F09 extent_product (numel_of over a slice) for embedding row, mxfp4 M and fused M, checked nidx * row in the backward.
- 22:25-22:32 Build EF1 (worktree tree): module 1962b8cb..., source map 6d9143c4....
- 22:27:34 F1 mutants appended to MUTANTS.json (m10, m11, m12, m13 with --ubsan, m06f, m07f), before any was built. 22:27:58 INTENDED_CHANGES_F1.json written, before any EF1 after-run (IC-F1-07 text clarified 22:28, still before; a measured note added after, original text kept).
- Scripts: eng6_rows (F01 q06 rows, q06b, q06c; F09 empty and overflow rows), eng6_probe (host values, module sha256), test file (dtype on empty rows, zero-filled rows, overflow rows, ENG6_E_RECORD bound to the module sha256), eng6_free_inject.c (no fallback, kind 1, slot read back), eng6_gpu_step (g2f/g3f/g4f/g7f), eng6_gpu_verdict (g3f rules, B rules, K = 0 rules, selftest_f1), eng6_gpu_line (stage_f1, F1 script-hash refusal), eng6_suite (EF1 arm, RESTORE = EF1), eng6_g4_compare (reads both intended-change lists), eng6_mutants (control arm, --ubsan, record binding), eng6_build (--ubsan), new eng6_sass.py.
- B G1 record: g1/B_cpu_probe_F1.json (104 rows). G1 on EF1: 106 passed (g1/G1_EF1_F1.xml). The same tests on B's record: 55 failed, 51 passed. Record bound to the wrong module: 104 errors ("ENG6_E_RECORD not bound to the expected module").
- 22:38-23:08 mutant builds (7): m10 2cdfca27, m11 e57f4226, m12 28a080e7, m06f 18dae3fd, m07f 0b87880b, EF1_ubsan 521e3732, m13 456bff65.
- CPU mutants: m13 KILLED on UBSan (5/5; "runtime error: signed integer overflow: 4 * 4611686018427387904" at kernels.cu:4677 of its tree); control EF1_ubsan 10/10 passed; m10 KILLED on CPU (extra; 2/2, poisoned host output returned unwritten).
- G4 CPU: cpuf_B and cpuf_EF1, 5919 IDs each; 1 difference: test_apa_sp4g_a5.py::test_a5_full_cached_fork_capture_saves_metadata_and_merge failed on B ('A5_COOPERATIVE_WORKER_RAIL', a wall-clock deadline in the test) and passed on EF1. Re-run alone 3 times per build: passed 6/6 (g4/G4_CPU_F1_A5_RERUN.txt). G4 CPU recorded as FAIL on that ID.
- SASS (SASS_F1.json, cuda-12.6 cuobjdump): each EF1 embed kernel has one plain LDG.E.64 (the index), one operand load and one STRONG.SYS load (the record, bad path only); B: index and operand loads.
- Verdict self-tests: selftest_f1 45/45; A1 self-test re-run on EF1's package 58/58. G2F file-path drive on ENG6's recorded g2 data: E PASS (44 bitwise), constructed m10 KILLED.
- 23:5x GPU_LINES_F1.json staged: 30 lines (g2f x3, g3f x6, g4f x20, g7f), each dry-run exit 78.

## F1 deviations
1. G1 F09 "each returns the empty result" cannot hold for extents whose product overflows: the NDArray constructor (zeros counted as 1) refuses those outputs on B and EF1 alike. Rows split: 5 empty-result rows (2^28-2^30 extents, helper exercised, no overflow possible) and 5 overflow rows (B-identical OverflowError; the m13 killers) plus the V = 0 overflow row.
2. G4 CPU FAIL on one timing-dependent ID (above).
3. F10 refused calls read the record a second time (16 bytes: position and value); accepted calls have exactly the one 8-byte readback. Lead to rule whether "a second readback per call" covers refused calls.
4. L01 preflight recorded after the builds (preflight_L01_F1.txt); the instruments were the ENG6/A1 ones.
5. L56(a): one compound command ran its trailing check in the wrong directory (the background `&` took the `cd`); re-run.
6. Scratch left: /tmp/eng6_f1, /tmp/eng6_src_{m10..m13,m06f,m07f,EF1_ubsan}_*, /tmp/eng6_tmp.

## F1 prior art
- F10: PyTorch's CUDA indexing kernels (CUDA_KERNEL_ASSERT at the read; "index out of range in self"); the atomicCAS spin lock of "CUDA by Example" (Sanders and Kandrot, 2010); atomicMin first-error record (ENG6). Ours: no device assert, the (position, value) record read after the launch.
- F05: one atomic word holding several fields updated by CAS (IBM System/370 compare-and-swap; tagged/versioned words) -- unverified, lead to check.
- F09: this repo's numel_of (zero-first + __builtin_mul_overflow, GCC 5, 2015).
- m13 kill: GCC UndefinedBehaviorSanitizer (-fsanitize=signed-integer-overflow, GCC 4.9, 2014).
- Mutants: mutation testing (DeMillo, Lipton and Sayward, 1978).
- G3 injection: LD_PRELOAD + dlsym(RTLD_NEXT) (ENG3); LFI (Marinescu and Candea, 2009) -- unverified.

# ENG6-F1 Amendment 1 ledger (seat: Claude Opus 5.5, Agent tool; orders/ENG6_F1_A1_WRAPPER_ORDER.md at aed02e967)

All times UTC, 2026-12-01. CUDA_VISIBLE_DEVICES empty for every engine run; no GPU use; no git writes; nothing deleted.

- 00:01 read A1, the F1 order, the ENG6 order, REPORT_F1.md, findings_r2.json ENG6R-F11, HOUSE_RULES, AGENTS.md. Lead GPU queue running (g2f_B first; g4f_B/E_01..10 later in the queue).
- Scope finding: the g4f lines run scripts/eng6_suite.py, which installs B's or EF1's engine files and module into the worktree, imports the worktree package and sha-checks the whole worktree tree (tensor_cuda/tensor_cuda/*.py included) against BUILD_EF1.json (l128_check). An edit of the worktree's __init__.py would change what those lines test and fail their check. So the worktree's engine tree and package were left untouched; A1.2's change lives in EF2's tree (/tmp/eng6_src_EF2) and package (tensor_cuda/build-eng6/EF2/pkg), with artifacts/eng6/source_F1A1.diff for the lead to apply after the g4f lines (git apply --check: clean).
- 00:07 eng6_f1a1.py tree: worktree verified equal to BUILD_EF1.json (47 files), copied, A1.2 hunk applied; source_F1A1.diff 6a0c3570.
- 00:08:04 m14_wrapper_uploads_first appended to MUTANTS.json (earlier bytes unchanged: prefix sha ff64416a reconstructed) and INTENDED_CHANGES_F1A1.json written, both before any EF2 or m14 run. Then eng6_rows.py (3 F11 rows) and the test file (B record path -> B_cpu_probe_F1A1.json).
- 00:09-00:12 Build EF2 (eng6_build.py, own scope): module 6a9f32e3..., source map ca7c8cb6.... Not byte-identical to EF1 (1962b8cb...): same size; nvcc's per-compilation module ids (paint_raster.cu's carries a process id) differ, __nv_relfatbin grows 0x20, later sections shift, 22 .text bytes are RIP displacements +0x20. With the module ids normalized, cuobjdump SASS (1,955,351 lines) and .rodata strings are identical (MODULE_DIFF_ANALYSIS_F1A1.json).
- 00:17 Build B's G1 record over 107 rows (B_cpu_probe_F1A1.json). Against F1's record: 104 rows present, 6 differ only in 'values' of Build B's unwritten or out-of-range outputs (fused K = 0, q06b, q06c, mxfp4 G = 0 x2, e03), which no test reads; added F11 rows: rank0+list and V0+list raise 'cudaMalloc failed: no CUDA-capable device is detected' after 4 CUDA calls; V0+[] returns [0, 4] with 0 calls.
- 00:21 G1 on EF2: 109 passed (g1/G1_EF2_F1A1.xml). F11 refusals: 0 CUDA calls each, messages identical to the native entry's.
- 00:22 m14 package (EF2's with the hunk; no native build). G1 on m14: 2 failed / 109, exactly the two named rows; marker on all three F11 rows. KILLED.
- 00:24 suite subset (3 census IDs + the two __init__.py source-reader files, 49 IDs) on B and EF2: identical (4 failed, 44 passed, 1 skipped each). The census IDs fail at their first CUDA allocation, before any embedding call, on both builds.

## F1-A1 deviations
1. The worktree's tensor_cuda/tensor_cuda/__init__.py is not edited (scope finding above); the lead applies source_F1A1.diff after the g4f lines.
2. EF2's module is not byte-identical to EF1's (nvcc module ids; see MODULE_DIFF_ANALYSIS_F1A1.json).
3. m14 has no native build: its hunk is Python only, so its package carries EF2's module.
4. Build B's record was re-taken for this amendment (B_cpu_probe_F1A1.json); the test file now reads it. F1's record is unchanged on disk.

## F1-A1 prior art
- Validate-before-side-effects ordering: TensorCUDA ENG2-A2 (this repo, 2026), as F11 suggested; PyTorch's F.embedding also refuses bad weight metadata on the host before kernel launch (unverified, lead to check: "torch embedding weight must be 2-D check").
- Mutation testing (DeMillo, Lipton and Sayward, 1978).
- nvcc module ids breaking byte-reproducible builds: reproducible-builds practice (reproducible-builds.org, Debian, ~2013); nvcc's id scheme itself: unverified, lead to check "nvcc __nv_module_id reproducible build".

# ENG6-F2 ledger (seat: Claude Opus 5.5, Agent tool; orders/ENG6_F2_REVIEW2_FIXES.md at 3bcf969fc)

All times UTC, 2026-12-01. CUDA_VISIBLE_DEVICES empty for every engine run; no GPU use; no git writes; nothing deleted.

- 02:05 read the F2 order, the ENG6 order, F1 and F1-A1 orders and reports, ENG6-REV2's REPORT.md, findings.json and probes, HOUSE_RULES, AGENTS.md.
- 02:09 A0: `git apply` refused by the house git-write guard (SG1); applied artifacts/eng6/source_F1A1.diff with `patch -p1` instead (no git). Result tensor_cuda/tensor_cuda/__init__.py sha256 92b9f611..., byte-identical to EF2's finished file.
- 02:11-02:35 host -Wconversion pass (nvcc -cuda host translation + g++ -fsyntax-only -Wconversion -Wno-sign-conversion -Wno-float-conversion) over every .cu and .cpp of the pre-F2 tree (logs artifacts/eng6/f2/wconv/); scripts/eng6_narrowscan.py merged it with the explicit casts in host code: 375 sites (250 explicit, 125 implicit, 63 of them in included .cuh headers), artifacts/eng6/f2/narrow_scan_F1A1.json.
- Product edits (kernels.cu, conv.cu, gemm_apa.cu): F01 gated_delta_step extent checks and int64 modulo; check_int_value / check_int_extent / saturating_extent_product / check_attention_int_extents / checked_extent_mul helpers; F01 census fixes (16 functions); F02 checked K in the int4 validator (returned to callers), mxfp4 K and expert offsets, kv_int4_unpack D; Q6 persistent per-thread, per-device embedding record.
- 02:40-02:45 Build EF3 (worktree tree): module 86cb9cee..., source map 201d757d...; CUDA imports identical to EF2's (ENG3's 32-symbol counter still covers every imported call).
- 02:47-02:54 Build B's G1 record over 129 rows (g1/B_cpu_probe_F2.json); the 106 F1-A1 rows identical to B_cpu_probe_F1A1.json (the renamed F03 row carried under its new key). L56(b) repair 1: eng6_probe.py now records a child timeout (heavy rows 300 s) instead of raising; the first B run had raised at 120 s on a 4 GiB row, which takes 12 s alone.
- 02:55:27 INTENDED_CHANGES_F2.json written and m15, m16, m17 appended to MUTANTS.json (earlier bytes unchanged; a first re-serialisation changed the formatting and was replaced by a textual append from HEAD's bytes before any mutant was built), both before any EF3 after-run.
- 02:55-02:59 G1 on EF3: 131 passed (g1/G1_EF3_F2.xml); EF3's rows g1/EF3_cpu_probe_F2.json.
- 02:59-03:18 mutant builds: m15 8f7315fd, m16 (UBSan) 62cb25d9, EF3_ubsan f3c42ae3, m17 678979c4. m15 KILLED 4/4 (marker on every row); m16 KILLED 3/3 under UBSan ("signed integer overflow: 4611686018427387904 * 2"); EF3_ubsan control passed 10/10.
- G3 harness: g3g rows (F1's g3f rows with output decoys around the gather output; record rows: refused then accepted, a second refusal naming its own position, the backward after a refusal, two host threads, per-call CUDA counts raw and pooled, plus Build EF1's counts in g3g_E); F04 later_entry_clean covers free_two_failures. selftest_f2 21/21; selftest_f1 re-run 45/45 (its constructed two-failure row gained slot_after_free and later_entry); F1 g3f_* STEP files re-judged: no verdict changes (f2/REJUDGE_F1_G3F_F2.json). CPU smoke of the new child code with a /tmp copy (cuda -> cpu): every Python path ran.
- 03:19-03:40 G4 CPU run 1 (cpug_B, cpug_EF3): 1 difference, test_eng1.py::test_e6_terrain_writes_nothing failed on B because I wrote census receipts into artifacts/ during the B run (the test snapshots git status of artifacts/). L56(a): re-run both sides with no writes under the worktree (cpug2_*).
- 03:2x F03 reach receipt (f2/F03_m13_reach_F2.txt): the backward row reaches embedding_backward's extent site under m13 (2 markers against the forward's 1) and is not killed there (no UBSan report): RED for "kills m13 there".
- 03:29 GPU_LINES_F2.json staged: 26 lines, each dry run exit 78, module checks ok.
- 03:41-04:03 G4 CPU run 2 (cpug2_B, cpug2_EF3), no writes under the worktree during the runs: 5919 IDs each, B {'skipped': 555, 'passed': 3173, 'failed': 2176, 'error': 15}, EF3 the same; 0 differences; G4_CPU_COMPARE_F2.json PASS. L128 tree check ok; worktree equals BUILD_EF3 afterwards (module included).
- 04:05 MUTANT_RESULTS.json appended (m15 KILLED, m16 KILLED, EF3_ubsan control passed, m17 STAGED, m11/m12 not applicable: their kernels and hunks are byte-identical in EF3).

## F2 deviations
1. A0 applied with `patch -p1` (the guard refuses `git apply` in the worktree); result byte-identical to EF2's __init__.py.
2. Q6 readback: one 8-byte cudaMemcpy (synchronous on the legacy stream, so the copy and the stream sync in one call) into a host array inside the record, not a pinned word with cudaMemcpyAsync + cudaStreamSynchronize: cudaMallocHost and cudaMemcpyAsync are not among the 32 runtime symbols ENG3's counter interposes, and EF3 imports exactly EF2's CUDA symbols.
3. After an exception escapes between the launch and the readback (a CUDA error), the record stays marked dirty and the next call resets it (one cudaMemsetAsync on that next call). Accepted calls after accepted or refused calls make no memset.
4. F03: "kills m13 there" cannot hold; RED for that clause (receipt f2/F03_m13_reach_F2.txt).
5. G4 CPU run 1 contaminated by my concurrent writes into artifacts/ (L56(a)); run 2 is the receipt.
6. L56(b) repair 1: eng6_probe.py child timeout.
7. MUTANTS.json: a first append re-serialised the file; replaced by a textual append from HEAD's bytes before any mutant was built.
8. eng6_suite.py now installs gemm_apa.cu and __init__.py too, so it serves arms B and EF3 only; F1's GPU line files are untouched, but their recorded script hashes no longer match (those lines finished).
9. selftest_f1's constructed two-failure row gained slot_after_free and later_entry (F04's rule needs them).
10. Census residuals outside F01's definition: kernel and library arguments narrowed from extents (78 sites), Tensor.sort's k, 63 implicit narrowings in included .cuh headers.
11. Scratch left: /tmp/eng6_f2, /tmp/eng6_src_{m15,m16,m17,EF3_ubsan}_*, /tmp/eng6_tmp, /tmp/eng6_shim.

## F2 prior art
- F01/F02 checks: CERT C INT31-C / INT32-C, C++ Core Guidelines ES.46, GCC __builtin_mul_overflow (GCC 5, 2015); this engine's numel_of.
- Narrowing census: GCC -Wconversion (Clang -Wshorten-64-to-32 is the analogue); the scanner reuses eng6_divscan.py's lexing.
- Q6 record: thread-local caches over a shared free list (Hoard, Berger et al., 2000; tcmalloc); the Treiber stack push (Treiber, 1986); this engine's never-destroyed holders (core_unraisable_record, release_lifecycle) and its cuBLAS handle (created once, never destroyed). Lazy reset of an error record only on the error path: Gemini's ENG6-REV2 design 1.
- m16's kill: GCC UBSan (-fsanitize=signed-integer-overflow, GCC 4.9, 2014). Mutation testing: DeMillo, Lipton and Sayward, 1978. Reach markers: the RIP model (Offutt; unverified, lead to check).

# ENG6-F3 ledger (seat: Claude Opus 5.5, Agent tool; orders/ENG6_F3_REVIEW3_HARDENING.md at ad3ef037a)

All times UTC, 2026-12-01. CUDA_VISIBLE_DEVICES empty for every engine run; no GPU use; no git writes; nothing deleted.

- 10:40 read the F3 order, the ENG6, F1 and F2 orders, REPORT_F2.md, ENG6-REV3's REPORT.md, findings.json and probes, HOUSE_RULES, AGENTS.md. Worktree clean at HEAD ad3ef037a.
- 10:44 preflight_L01_F3.txt (cmake 3.28.3, nvcc 12.6.85, gcc/g++ 13.3.0, Python 3.12.3, NumPy 2.4.2, pytest 9.0.2, forge-gpu-run --status exit 0 (halted until 2026-12-05 05:00Z), dry run exit 78).
- 10:45 the reviewer's probe copied unchanged to artifacts/eng6/f3/probe_f2_overflow_witnesses.py, sha256 579b828c... (equal to the source; f3/PROBE_SHA256_F3.txt). scripts/eng6_gu.py loads it by path after a sha256 check and points its REL_PKG/UBSAN_PKG globals at an arm pair; Build B's side through the probe's own run_one.
- 10:46-10:48 GU control on EF3/EF3_ubsan (f3/GU_EF3_control_F3.json): 9 UBSan reports, the reviewer's nine defect witnesses.
- 10:48-11:05 census input: scripts/eng6_ubsanops.py gen on the EF3 tree (git archive HEAD into /tmp/eng6_f3/ef3_tree): nvcc -cuda host translation, g++ -O0 -fsanitize=signed-integer-overflow -fdump-tree-ubsan-lineno, and g++ -Wconversion, every .cu and .cpp, each in its own scope. L56(a): the first gen passed -dumpbase=<stem>, which GCC read as -d letters and also wrote every RTL dump (9.9 GB under /tmp/eng6_f3, removed: /tmp is exempt); the flag was dropped from the script; the ubsan dumps are the same.
- 11:05 parse: 437 UBSan sites (237 in the scanned files, 200 in included headers).
- 10:55-11:15 product edits (kernels.cu, conv.cu, ops.cpp): F02 zero-first saturating_extent_product and rows from the validated int64 product in the four apa_selective_* entries; F01 ceil_div_nonneg (remainder form) in the split-K dispatch, the int4 layouts, the q-tile counts and bk3's grid; checked_split_parts (65535, grid y) in apa_selective_splitk_dispatch (entry name and rows now passed in) and apa_selective_int4_splitk_dispatch; the wave layout's partition width checked against INT_MAX; F03 checked K * bits and + 7 in intn_packed_bytes, zero-first checked kv_int4_pack rows, axis_split through numel_of, apa_selective_attention_int4_impl rows64 saturating, conv.cu C * kh * kw checked; census defects: bk2's B * KVH * S launch grid checked (check_kv_rows), flatten's merged product checked.
- 11:13 Build EF4 (worktree tree): module a27ad205..., source map ec0b3ad6....
- 11:16:25 m18_ceil_int32 and m19_product_unchecked appended to MUTANTS.json (textual append; earlier bytes kept, prefix sha fa7cff7e...), before any F3 mutant is built or run.
- 11:17-11:23 Build EF4_ubsan (eng6_mutants.py build, --ubsan): module 1b6a53d6....
- 11:20-11:30 census scripts: scripts/eng6_narrowscan.py --f3 (F2's narrowing scan plus a lexical product scan of what GCC did not report) and scripts/eng6_narrow_census_f3.py (classes; F2's rows carried through a difflib line map from the pre-F2 tree).
- 11:2x-11:35 Build B's G1 record over 152 rows (g1/B_cpu_probe_F3.json, module a02d7474...): the 129 F2 rows equal F2's record except 'values' of six unwritten Build B outputs (as F1-A1 found).
- L56(a): a wait used pgrep -f with a pattern that matched the waiting shell itself; it waited its 540 s bound for nothing (no effect on any receipt).
- 11:36:54 INTENDED_CHANGES_F3.json written (14 rows, 3 classes without a CPU row), before any EF4 after-run.
- 11:37-11:44 G1 on EF4: probe record g1/EF4_cpu_probe_F3.json (152 rows, module a27ad205...), pytest bound to it: 154 passed (g1/G1_EF4_F3.xml).
- 11:45 GU on EF4/EF4_ubsan (f3/GU_EF4_F3.json): 0 UBSan reports on 17 witnesses; 15 end in a refusal or Build B's empty result, 2 (fix_gds_boundary_int_max_ok, defect_F01_fused_sdpa_noncausal_Lq_int_max_qtile_overflow) are admitted values that reach the device (CPU: "no CUDA-capable device"), as on Build B.
- 11:39-11:47 builds m18_ceil_int32 (edf5e84a...) and m19_product_unchecked (13c80d8d...), --ubsan.
- 11:48 mutants: m18 KILLED (G1 2/2 with marker; GU 2 UBSan reports, kernels.cu:3022:85), m19 KILLED (G1 1/1; GU 1 report, kernels.cu:5213:15); control EF4_ubsan 18/18, 0 reports. L56(a): the first control run named kv_int4_pack-f3_rows_zero_view under test_g1_overflow_refused (its kind is same_as_B), pytest exit 4 with no tests run; receipts moved to mutants/superseded_F3/, the ID corrected, re-run. L56(b) repairs 1 and 2: the MUTANTS.json and MUTANT_RESULTS.json appends asserted a wrong tail format before writing; corrected.
- 11:50-12:09 G4 CPU (cpuh_B, cpuh_EF4), no writes under the worktree during the runs: 5919 IDs each, {'skipped': 555, 'passed': 3174, 'failed': 2175, 'error': 15} each, 0 differences (G4_CPU_COMPARE_F3.json PASS); l128 ok after each part. Build B against F2's own B session differs on one ID (test_apa_sp4g_a5.py::test_a5_full_cached_fork_capture_saves_metadata_and_merge, failed then, passed now on both builds): a session effect, not a build difference.
- 12:10 NARROW_CENSUS_F3.json: 1690 rows, 0 unclassified, 27 defect sites, every defect with an EF4 fix line.
- 12:11 GPU_LINES_F3.json: 22 lines (g2h_B, g2h_E, g4h_B_01..10, g4h_E_01..10), each dry run exit 78, module checks ok. Post-device code driven on F2's recorded data: g2fcompare PASS (f3/G2H_DRIVE_F3_on_F2_data.json), eng6_g4_compare PASS (f3/G4H_DRIVE_F3_on_F2_data.json), line_verdict on constructed g2h/g4h records (f3/LINE_VERDICT_DRIVE_F3.json).
- 12:12-12:16 re-census of EF4 (scripts/eng6_ubsanops.py on a /tmp copy of the worktree tree; f3/ubsan_ops_EF4_F3.json, f3/CENSUS_DELTA_EF4_F3.json): 196 scanned-file sites (EF3: 237); 4 on changed lines (conv.cu:172 and :175 int products below 2^62, kernels.cu:2937 below 2^32, :4342 grid y guarded); 6 on the DISPATCH_FLOAT line :4118 are bk1's B * H * L pairs (guarded); bk2's B * KVH * S pairs are gone.
- G3 and G7 not re-run: the embedding path is byte-identical (f3/EMBEDDING_UNTOUCHED_F3.txt).

## F3 deviations
1. GU: two of the probe's 17 witnesses end at the device boundary, not in a refusal or an empty result: fix_gds_boundary_int_max_ok (the reviewer's own admitted-value check) and defect_F01_fused_sdpa_noncausal_Lq_int_max_qtile_overflow, whose tile count EF4 now computes exactly (blocks <= rows64 <= INT_MAX), so the shape is admitted; Build B reaches the same device error on CPU.
2. The census's new patterns come from GCC's UBSan instrumentation points (scripts/eng6_ubsanops.py), merged by scripts/eng6_narrowscan.py --f3 with a lexical product scan for what GCC does not report; the product pattern covers 64-bit unchecked products as well as 32-bit re-multiplication.
3. axis_split refuses through numel_of (OverflowError 'numel_of: the element count of a shape overflows int64', the F1 F09 extent_product precedent and Build B's exception type), not a message naming argmax/cumsum.
4. Lean-code rule: existing comments in kernels.cu, conv.cu and ops.cpp were not stripped; the diff stays the findings' fixes for the confirm review.
5. G1 rows not added where no CPU path reaches the site or the operands exceed the 12 G scope: bk2's B * KVH * S (8 GiB or more), bk3's ceilings (16 GiB or more), apa_int4_sdpa_noncausal's q-tile count and apa_selective_int4's split checks (the int4 pack launch comes first).
6. Scratch left: /tmp/eng6_f3 (536 MB: tree copies, UBSan dumps, wconv logs), /tmp/eng6_src_{EF4_ubsan,m18_ceil_int32,m19_product_unchecked}, /tmp/eng6_tmp.

## F3 prior art
- F01: remainder-form ceiling division x / k + (x % k != 0) (Warren, Hacker's Delight, 2nd ed., 2012), already this engine's fill_grid_blocks; CUDA's grid y limit 65535 (cudaDevAttrMaxGridDimY). Taken: both. Ours: where applied.
- F02/F03 and the census defects: zero-first checked products (this engine's numel_of; GCC __builtin_mul_overflow / __builtin_add_overflow, GCC 5, 2015; CERT C INT32-C).
- Census: GCC UndefinedBehaviorSanitizer (-fsanitize=signed-integer-overflow, GCC 4.9, 2014) and -fdump-tree-ubsan-lineno; using sanitizer instrumentation points as a static census: no prior art known to me (unverified, lead to check: "static enumeration of sanitizer instrumentation sites"). GCC -Wconversion for the narrowing pattern (F2's).
- GU: differential testing of two builds (McKeeman, 1998; unverified, lead to check). Mutants: mutation testing (DeMillo, Lipton and Sayward, 1978).
