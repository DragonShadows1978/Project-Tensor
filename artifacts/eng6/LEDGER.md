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
