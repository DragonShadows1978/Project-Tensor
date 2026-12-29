# ENG10 implementation ledger

## 2026-12-26 UTC · registration

Immutable plan at orders/ENG10_ENGINE_ROUND.md (f9938442b), SHA-256 5c0e6618baa80f07ca95e0826d71db7e5a671dc695bd843687ccdaff30abdc83. Only the order differs from base 0e3fecfe0. Start 01:12 UTC, eight hour limit. CPU seat, CUDA_VISIBLE_DEVICES=99. The local house rules mirror, production AGENTS, S0-B O1/O2 and S0-A §2.2(b) read. Mechanism survey matches the production copy (2539d1b0222f140b1634f061a8f22277e4f59440a3aca3f0d6609c99a525b0a8). No scope mismatch. GPU gates belong to the lead.

Initial read-only status --porcelain -uall --ignored before edits
    !! logs/docs_streamline_rev1_r1.log
    !! logs/docs_streamline_rev2_r1.log
    !! logs/eng10_r1.log
Third path is the active seat log, already present on entry. Preserve all three. G10 records literal and seat-write checks separately. Scratch root /tmp/eng10_run on /. Observed memory.max 15032385536, no scope change.

Source reasoning. EB3 variant 6 uses bulk_copy, 0/4/5/7/8 bulk_swap, 1/2/3 SPQ6. EB4 uses bulk_stats. The two mixed/EB bindings are compiled only with TC_APA_P1_TEST_HOOKS. Plan matching extra hooks B/E builds to exercise those without changing the production build. README at base names 2K/8K/32K for the 16/8 session. G9 retains the ordered 4096/32768 cells, B=1 H=16 KVH=8 D=128, one query row. G4 withdrawn. G0 precedes product edits.

Prior art. Project-Tensor APA-PF2-F1 (2026) supplies the exact stored-norm sentinel and APA-P1-F1 (2026) the nonzero denominator rule. Use the sentinel at EB loads. BWD-R4 (2026) and ENG9-C (2026) supply the per-Storage version counter and saved-slot check. Extend the existing append write accounting. PyTorch saved tensor versions (2019), IEEE 754 (2019), mutation testing (1978), Git archive and pickaxe (2005), FIPS 180-4 SHA-256 (2015), pytest tmp_path and NumPy savez (2026 local installations), ENG9-M1 per-ID comparison (2026), ENG9-B GPU staging (2026). Reuse mechanisms and put ENG10-specific inputs, comparisons and traces around them. External references unverified — lead to check "PyTorch autograd saved tensor version", "IEEE 754 NaN unordered", "mutation testing 1978", "git pickaxe archive", "FIPS 180-4 SHA-256". No novelty claim.

## G0 · source and preflight

01:18 UTC. G0 PASS, 75 base citations checked by /tmp/eng10_run/eng10_census.py. L01.json contains tool versions and no-op outcomes. A_CENSUS.json, B_CENSUS.json and D_CENSUS.json carry the producing paths, six distinct test names, missing second BP2 reference and arm-P junit messages. L58_CENSUS.txt and L124_CENSUS.txt use grep with the L74 exclusions. L58.json includes the prior suite's excluded hits and its support readers. No banned harness read by the seat. The command line for each build is timeout 3550 nice -n 19 python3 -B -P scripts/eng10_build.py ARM. Independent driver written for ENG10, no ENG9-B file copied. S is the unchanged tc_signal suite dependency. B/E are default, BH/EH enable P1 test bindings, M is one runtime-selectable mutant build. All source comes from git archive of the base plus the listed changes, with no Git writes. The full suite archives use the source overlay and test drivers. Opaque archive extraction is only for running the registered suites.

## B, G5 baseline and trace

B PASS, BUILD_B.json. Full git archive SHA-256 b9cc6d1871c2e44f1d7c54fea0c5eaf630c9137e1fe480f5c5537e9be2fb4fb7, no untracked dependencies. G5_B.json records all six failures with pytest argv. Unexpected additional failure, variant-A pin at byte 107888 is 5c71662bdf88f1bb0d2f1c4ae2f08744edddae04469b6854e4942eee94af3619, expected e7adc1e3442732b2fa221513ad75e2bdf665f62703f74b8b9c7410e0fb090a95. Full archive disproves the missing-file-only premise. This is the same source pin as BP4.
L56 trace repair 1. /tmp/eng10_run/eng10_trace.py:69 AssertionError on its extra precondition that the BP4 thread-local selector also existed in BP3 baseline. That file predates g1/g2. The intact thread-local pin targets current ops.cpp, so verify there. The two actual closure slices exist in both baselines.

## Source changes and registration

D_PIN_TRACE.json shows no unpromoted change. First offset and prefix drift at 93810effb (a28e28ef8), ownership changes start at 1f0e52713, delimiter removed by 4f27cd422, closures changed by 5644b5df9 and 3d22ee1fe. Compare two distinct archived images. BP4 baseline matches the pinned BP3 post-image, BP3 baseline matches the BP2 post-image. Keep the current thread-local and BP4 marker checks. No real NPZ content assertions in the dry tests, only hash calls needed for schema construction. Generate both NPZs from the tiny tracked CPU oracle. No new receipt marker. D_READERS.txt shows the definitions only under the allowed grep scope. The BP4 registration pins its own test file, so the registered historical checkout remains necessary for that existing campaign receipt.
Product implementation per A/B census. Keep zero-write returns, billed only on actual writes. No new propagation path. ENG1 E6 uses relative paths, size and SHA-256 for the ordered root (excluding eng1) and specific target. No clock field. Keep its six original child IDs inside the mandated E6 parent. No standalone terrain collection. EXPECTED_CHANGES.json sealed before E build. L124 applies to files with hits in the permitted grep. Prior art at sites as above. No new selection heuristic.

## G1 and worktree checks

G1 PASS, verified builds and imports with scripts/eng10_cpu.py builds. B and E each have 8 named bindings in scope, BH and EH add both P1 entries. M uses -DENG10_MUTANTS=1 and the three temporary transformed headers in BUILD_M.json. S is the same unchanged dependency for both arms. Files and hashes in G1.json.
L56 CPU receipt repair 1. First worktree pytest run passed 7 in 118.46 s. scripts/eng10_cpu.py:116 raised KeyError: 'target' after pytest. The E6 record nests target under before and after. Read before.target and rerun the entire worktree gate with fresh scratch. No test changed.

## Worktree and mC2

scripts/eng10_cpu.py worktree, then mC2. G5_WORKTREE PASS 7, D_GIT_EQUALITY PASS (53,391 files at this run, 5 child passes and 1 child skip with the GPU hidden). mC2.json KILLED, same-size rewrite, expected assertion with markers twice. G6 uses scripts/eng10_suite.py run ARM core then signal, reports every ID and explicit module skips and collection errors. test_selector_accuracy.py is a script with no pytest IDs, takes int(sys.argv[1]) at import, also a collection error in ENG9-M1. Keep its outcome in both comparisons. G7 uses complete file groups informed by the prior junit durations. The standalone terrain module is excluded, no extra source probes of harness files.

## G6 suite completeness

L56 suite repair 1. First B core worker reported 3,455 selected, 0 missing and 0 duplicate, then ValueError: suite incomplete /tmp/eng10_run/log_B_core_xcz4kszq/suite.log. Incorrect driver precondition of one pytest outcome per file. Six standalone modules have zero test functions (test_apa_tiled, test_export_rows, test_int4_symmetric, test_rope_apply, test_splice_rows, test_write_rows). Keep every file, explicitly require its collection report and every selected ID, compare empty-file lists too. Original suite/B_core.json retained and superseded by suite/B_core_r2.json. Registration unchanged.

## Suite native package layout

First B signal suite ran 52 outcomes. Two subprocess paths reported ModuleNotFoundError: No module named '_tensor_cuda'. A module found via the top-level fallback is invisible to children constructing isolated project package paths. The ENG9-M1 suite places compiled modules inside its archive packages. Adopt that layout in independent suite copies of each full tar with only the two known native build outputs and verified E overlays. Keep the G5 archives free of binaries. suite/B_signal.json retained, rerun as B_signal_r2. No expected outcome changes.

## B comparison baseline and lead staging

B_signal_r2: 45 passed and 7 skipped. B_core_r2: 3,455 selected, 0 missing, 0 duplicate, 2,032 failed with CUDA masked, 1,213 passed, 212 skipped and one inherited script collection error. The comparison is per ID and preserves these outcomes. No expected changes altered.
Lead drivers added: eng10_gpu_rows, eng10_gpu_step, eng10_gpu_line, eng10_gpu_verdict, eng10_host_proof. Thirty lines: default G2 B/E/M (unset), hook G2 BH/EH, G3 B/E/M (unset), seven runtime mutants, nine G7 file partitions per arm, two G9 cells. Source and module checks before lease. Each step and device subprocess checks the real held lease before GPU imports. L79 uses the actual held-lease checker in a read-only bubblewrap namespace without NVIDIA device files. Record that boundary and supplement it with genuine host-tensor operand preparation. No substitute runtime. G2 one-key witnesses at 260 and 269, raw signs opposing on reader heads 0/1, heads 2/3 in unaffected KV group. Count B witnesses by site, invalidate if absent. G3 includes the empty append and prefill-only controls, and separate explicit saved input slots for uint8, float32 and BF16. G9 four interleaved B1/B2/E observations each, 25 warmups and nine batches of 100 session decode calls per observation, descriptive only.
L56 interactive host probe. A preliminary CPU identity-checkpoint probe tried backward(seed), unavailable in this Python binding (TypeError). Retried backward() with the implicit unit seed. Both replay and the revision refusal work for all three dtypes. The quadratic checkpoint's forward arithmetic requires a CUDA tensor, as recorded in the host proof. The device gate uses backward().

Prior art. ENG9-B lease checks and staging (2026), ENG9-M1 time-based partitioning (2026), GW3/GW8 dry and held-lease checks (2026). Adaptations: seal exact commands, paired module receipts, one-key and append witnesses. NumPy unsigned views (2006) and TensorCUDA BF16 widening (2026) for per-element comparisons, IEEE 754 (2019) exponent fields. Python perf_counter_ns (2018) and synchronized repeated batches, Linux procfs and BSD getrusage (1986) for observations. Use the order's quiet gate and high-water records. External leads unverified — lead to check "NumPy view dtype", "Python perf_counter_ns", "Linux procfs loadavg", "getrusage ru_maxrss".

## G5 and E export

scripts/eng10_build.py E --export produced the full b9cc6d18 base archive with exactly 20 verified overlays. Includes eng10_verdict_fixtures.py, the L191 in-memory prior-art method (ENG9-B 2026 and mutation testing 1978), and the other ten drivers. scripts/eng10_cpu.py export and g5 PASS. Both G5 runs passed all 7 targeted IDs. No .git or real reference NPZ in E. Full suite native copy prepared separately via eng10_suite.py prepare E.

## G6 initial core RED and repair 1

At 02:46 UTC suite/E_core.json, 2,027 failed, 1,220 passed, 212 skipped, one collection error. G6_INITIAL_CORE.json captures the single extra pass-to-fail delta and original receipt hashes. test_bwd_r1_review.py:127-130 checks for the operation name in the attach_vjp contract. Removing the whole packed_append clause lost that required affirmative mention. Correct only bindings.cpp:2806 by moving that clause out of the undetected-writes list into the affirmative on that line. No other text, assertion, expectation or test file changed in this repair. RECHECK.json describes the new receipt namespace. Rebuild E, M, EH, re-export E, repeat G1, G5, mC2 and G6 against the same B. Keep every initial result at its original path. The selective recheck driver changes are receipt-path plumbing only. The CLI commands are the original drivers and arguments. No GPU work by the seat.

## Recheck G1

scripts/eng10_build.py E, M and EH at -j4, sequential fresh archive builds. recheck/DOC_HOST.json PASS on the previously red test. scripts/eng10_cpu.py builds PASS, recheck/G1.json. recheck/BUILD_DIFF.json locates the only source difference in all three rebuilds at bindings.cpp:2806 and checks that the mutation records remained identical. B, BH and S unchanged. On the configured SM89 target, CUDA 12.6 cuda_bf16.hpp:582-589 widens BF16 by placing the original word in the upper 16 bits. Check the low half before comparing uint16 words.

## Final CPU comparison

Re-exported E as archive_E_r2 from the pinned git archive and 20 product/test/driver paths. Rechecked worktree and export 7/7 (scripts/eng10_cpu.py worktree, mC2, export, g5). recheck/G5.json PASS. Same no-write verdict under the git and snapshot probes across 53,413 files. Inner 5 passed and 1 device skip, recheck/D_GIT_EQUALITY.json. mC2 KILLED at the named assertion with two stderr markers. G6 prepared the independent suite_E_r2 layout, ran E core and signal and compared to B. G6.json PASS with eight registered changes and zero unexpected, no reruns. B/E have respectively 1,258/1,266 pass, 2,032/2,026 fail, both 219 skip and 1 collection error. CPU mask 99. G6_CLEAN_EXPORT.json PASS for 253 changed-file outcomes including all eight intended IDs passed. Use scripts/eng10_gpu_line.py stage, then dry all and scripts/eng10_host_proof.py names, proof, lease and scripts/eng10_verdict_fixtures.py for CPU staging.

## GPU staging receipts

03:32 UTC. scripts/eng10_gpu_line.py stage sealed 30 lines at 6d388561637412da65a14d8b6f7688cd3924f015312a6a1e780b0df03ea823a6. dry all returned 78 on all 30 sealed commands, budget 540, would_start true, no lease record. The GPU remains reserved for the lead. scripts/eng10_host_proof.py names, lease and proof PASS for their stated host boundaries. In bubblewrap all 30 exact inner commands exited 3 at the genuine held-lease check before importing engine code. No stand-in used. The separate CPU operand proof used 453 default cases per B/E/unselected M, 220 per BH/EH, 12 append cases per B/E/unselected M and both G9 sizes. The G7 proof checks files, partitions, modules and L58 coverage only. L125 guards at scripts/eng10_gpu_step.py:1-3, eng10_gpu_rows.py:1-3 and eng10_suite.py:2-4. scripts/eng10_verdict_fixtures.py reports 168/168 L191 fixture decisions matched. No device result inferred from these checks. /tmp/eng10_run/eng10_stage_evidence.py reconciled the receipts to G2/G3/G4/G7/G8/G9 and MUTANTS.json, DRY_RUNS.json and LEAD_RUN_ADDED.json. No conditional mE5.

## Final scope

After the R-A2 repair, the full core and signal comparisons use 110 B files and 111 E files. G7 has 158 and 159, including all 48 CPU exclusions. Clarification to the provisional G0 L124 note: the sealed timing list is exactly the permitted grep's paths. Restricted files covered by the L58 exclusions are in G7. No CPU timing difference needed an L124 retry. D_READERS_AFTER.txt covers the allowed tests and scripts. Only definitions plus the new ENG10 E6 control remain. No new campaign skip.
The G10 check compares actual git porcelain, with both normal and -uall ignored-file listings. All eight tracked edits and twelve new product/test driver paths match E's overlay. Only artifacts/eng10/ is added outside those paths. Literal exception: logs/eng10_r1.log was present in the first status and predates the seat. This file is not among the two allowed ignored logs. It is out of scope to move, hide or delete it. Record the literal G10 failure and the independently verified zero excess path delta. INDEX.json maps active receipts, WRITE_LIST.txt records every observed path, SCRATCH.txt lists the retained /tmp/eng10_run children. No git writes, no deletes or moves. No changes to the order, docs, fixtures, goldens or CHANGELOG.
