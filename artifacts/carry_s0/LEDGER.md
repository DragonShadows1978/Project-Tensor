# CARRY-S0 implementation ledger

2026-12-26. PX1-SP-CARRY. CPU survey and draft only. The immutable plan is orders/CARRY_S0_DESIGN.md at ec2fa4cfb2d6bd1f9684c0d896855133c78aa418. Its parent is 0e3fecfe06e9e2a770e618205f5653c16f19ee16. Start record per order is SHIM-RUN. No A/B is registered here.

## Intake and measurements chosen before capture computation

- Commands 1–15. Mirror read, mechanism §14 matches the two inclusive scans. No change to tracked engine sources in the inspected diff. The only order delta is the dispatch. Python 3.12.3, NumPy 2.4.2, ripgrep 16.0.0. CPU environment and shell exit codes are recorded in COMMANDS.jsonl and DESIGN.md. Command numbers denote shell batches. Heredoc bodies are omitted from the command index. No-hit file discovery and safety filters may return 1 inside a successful batch.
- The native SP2 and packed tables require an explicit epsilon. Use 0.01, the PF2 primary (scripts/apa_p1pf2_gpu.py:50 and apa_p1pf2_q1.py:10-15). Use the packed table, D128 TQ4, query/K upcasts and ordered r2. The BF16 session's 8.1f and tensor-core dots are a different profile. Dense raw delta and dense epsilon are independent as well. This survey compares carry alone on the public packed arithmetic.
- SPQ3 both 8K sets, MX4CAP G2u 32K, plus G4u_S32768 L00 (unmanifested pair, separate) and complete G4u_S24576 (supplement). Inventory before scoring. Compare valid token prefixes. No stitching. Per-position rows preserve each GQA member and the KV union. First 2048 visible lengths are a separate self-check. Main statistics include every causal position with at least 2049 visible keys, including positions with no changes.
- Prior art. Project-Tensor SP1/1.1, SP2, PF2, SPQ3 and PX1-R1 (2026) supply CPU arithmetic, epsilon, captures and witness. BLASST (2025, 2512.12087) supplies the running-max criterion, Flash-Decoding (2023) the split, Thinking Machines Lab (2025) the invariance question. TurboQuant (2025, 2504.19874) supplies the quantizer. NumPy (2020) and IEEE 754 (2008) supply array operations and rounding conventions. NIST FIPS 180-4 (2015) supplies SHA-256 for provenance. External leads are unverified, lead to check by these terms. No prior art known to me for this particular census and pairing. See DESIGN.md for full attributions.

## Inventory

- Command 17. OPERANDS.json recorded 270 arrays and manifests including non-operands by hash. All manifest comparisons attempted matched. 50 Q/K arrays plus five token arrays passed finite, nonzero and nonconstant checks. Peak 432940 KiB. All five token prefix comparisons matched. On 4B the partial 32K and complete 24K layer 0 are bitwise identical through 24K. The first 8K of both differ from SPQ3 at 2578600 K entries (Q identical). Keep these as separate measurements, including the partial label.

## CPU method before scoring

- Commands 18–20. G1u and G3u each match 12/12 SPQ3 Q/K file hashes. G1 matches 1/12 and its own compare failed. These 8K alternatives and tiny MX4CAP smoke/diagnostic runs are outside the long-input population. The existing PF2 G2 result holds four full-row packed count totals on the SPQ3 SHA pairs. Compare them independently after scoring.
- Prior art. Fused multiply-add and shuffle order from Project-Tensor SP1.1 (2026), segmented carry from SP1.1, inclusive row scan from SP1, GQA union from SPQ4 (2026). Taken from numerical analysis (2002) and adaptive predicates (1997) the error envelope and exact replay near a decision. Unverified, lead to check "accuracy and stability of numerical algorithms 2002 gamma_n dot product" and "adaptive precision floating point arithmetic robust predicates 1997". This survey uses a conservative envelope for both maxima and threshold candidates and reruns all such scores on every uncertain row in package order. No prior art known to me for this particular combination. Cross-check against fully ordered scores on fixed boundary rows and small full sweeps. No claims about device measurements.

## Initial reference results

- Commands 21–22. CPU code and direct comparison on the first 2051 positions of one KV group each in SPQ3 q17 L11 and q4 L00. Both full masks and counts matched (12625956 visible pairs across the two cells). First q4 difference in that group at position 2048, key 2048. PX1 reproduced. REFERENCE_CHECK.json is the CPU check, no GPU executed. Per-position receipt uses nearest-rank p95, empirical inverse CDF (1996 quantile type 1, NumPy 2020). Separate columns for every query head, the KV union and position. No prior art known to me for the exact receipt layout.

## Score start

- Commands 23–25. Added the reference action for repeatability before full scoring. Earlier script and first reference check moved to superseded/initial_model.py and superseded/first_reference_check.json. Final model SHA-256 7a2dc3a6a4e64525d19b4563902a3d54400075af30845fc814a3e692be9f1e0e. Both small sweeps still match.
- Command 26. SPQ3 1.7B L11 passed the early and boundary checks, and the historical PF2 G2 digest, scale, delta and row total (29039617). 98081/98304 changed query-head rows after 2048. No device execution.

- Command 28. Remaining five 1.7B SPQ3 layers completed. Zero changed early rows. L22 also matched the independent PF2 total (14907887). All six 1.7B layers changed on over 99% of later individual query rows.

## Consumer and test search

- Commands 29–31. Generic grep preview in 29 produced "sed: couldn't write 54 items to stdout: Broken pipe" after head. The unshortened live rerun in 30 and full SP pass in both commands found zero live SP files. GRAPA had 52 matches under artifact engine bindings, including worktree copies. Source covered through file names first, then per-file exclusion filters. Command 31 ended with an rg subcommand rc 2, "No such file or directory (os error 2)" for scripts/apa_p1f1_cpu.py, scripts/apa_p1f2_cpu.py and scripts/apa_p1f3_cpu.py. Those tests are test_apa_p1f{1,2,3}_cpu.py under tensor_cuda/tests and had already been screened and read there. Recheck only the existing paths separately.

- Commands 32–34. Reran individual source filters. SPQ3 4B completed. Across both SPQ3 models all 12 reference checks passed and no early query mask changed. PF2 G2's Q/K hashes, scale, delta and all four row totals agreed, including 50788868 and 18640341 at 4B layers 14 and 28. Those are historical aggregate checks only.

- Commands 35–36. MX4CAP G2u 1.7B 32768, all six layers complete. Peak 547680 KiB, per-layer reference checks passed. The last layer's post-boundary sums are 5195829546 partition vs 27545825 row. These are selection counts and make no latency claim.

- Commands 37–38. G2u pooled post-boundary mean symmetric difference 6101.997 keys per query head, p95 17021. G4u_S32768 L00 alone completed, 979666/983040 affected query rows. Peak 576344 KiB. No additional 32K layers present for Qwen3-4B in this capture root.

## Full CPU receipt

- Commands 39–42. MX4CAP complete 24K supplement (6 layers) completed. Report assembled as CPU_MODEL.json (213038221 bytes, SHA-256 d64a2d380f2787df4af6ea65935694d0e1ebad521994918c3b49051d173becbd). All 25 cells passed the early check on 1245184 query rows (409600 KV unions) with 0 changes. All 7868 audited full-score rows agreed, 27195596 visible pairs. Four historical aggregate controls passed. Max layer RSS 576344 KiB. Lowest pre-layer MemAvailable 35142324 KiB. The 8K, 24K and 32K spans overlap, so there is no population generalization or independent sample count across them.

## Cross-check method

- Commands 43–44. A lookup of artifacts/apa_p1d/CALLER_CENSUS.json returned rg 2, "No such file or directory (os error 2)". Actual names are CALLER_DISPOSITIONS.json in P1D and CALLER_CENSUS.json in P1PF2. No effect on the live consumer grep.
- Stream every saved position row. Recompute counts by histogram and compare a rank of ceil(0.95 n) to the model's inverse CDF. Check GQA membership, set bounds, visible extent, contiguous position IDs, grouping, input pins, scratch counts and historical pins. Prior art as for the CPU result, including Project-Tensor SP1/SPQ4 (2026), the quantile type 1 inverse CDF (1996) and SHA-256 (2015). No prior art known to me for this particular read-back program. This is an author check.

## Readback

- Command 45. VALIDATION.json checked all 3,391,488 late KV unions and 10,027,008 member rows against scratch, grouped them again and reproduced the receipt. Peak 418568 KiB. All comparisons of common L00 count rows with identical Q/K matched. SPQ3 4B versus each longer 4B run gave 49152 differing KV count rows at common late positions when K differed. No interchangeability assumed.
- Commands 46–51. Traced the decision sites, dispatch, internal variants, controls and margins. Rechecked baseline semantic boundaries, source of the two threshold formulas, house changelog requirement and receipt shape. Cross-check design uses the house AB-1 harness with a different target adapter. The existing EB3 gate cannot measure public packed carry.

- Command 52. Alias and hook search. All three live passes returned rg 1 (no hits). Voice and Graft returned 1 for the complete extended pass. Extended GRAPA search including WorkTree and artifacts returned timeout 124 at 120s. Retried as fixed strings, same screen, new output paths.

- Commands 53–58. Broad fixed-string rerun finished within 1200s. Voice 25 false positives, GRAPA 52 binding copies and 4 false positives, Graft core zero. Per-file filter showed no exclusions in these hits. The unrelated matches were words including spot, with no SP entry. Verified dense example table digest 5b6f8bfb405b40c03da21ad8d50eb40c11b85ed9559ee717d2a105c90c0e618d against the canonical .sha256 file. Located 10 distinct live SP mask expressions. Separate diagnostic and value precision logic are outside the modeled mask.

- Commands 59–62. Supplementary live extension check returned rg 1 at all roots. Found 30 candidate test paths and 52 candidate scripts by name. Six tests and 18 scripts in those lists matched the exclusion filter. Additional earlier filtered names are listed separately in the census. Cross-checked the packed row oracle, backend records, explicit controls, EB aliases and ablation dispatch. Prior art for the census table is the Project-Tensor P1-D/P1-F1/PF2 route inventory (2026) applied to these entries. No prior art known to me for this specific mapping.

## Route census

- Commands 63–67. CENSUS.json. Ten current predicate sites, ten surrounding dispatch or entry records and one separate V-policy row. Twenty-one rows in total. Verified comparison tokens at every decision line, source hashes, 55 used inputs and both table hashes. Explicit TC_APA_SP opt-in except the separate session. Public packed delta at epsilon 0.01 and D128 is 6.348392486572266. Dense 4-bit example is 6.348393440246582. Neither implies the session's 8.1f. No live default partition consumer found in the three named trees. Negative result limited to static scope.
- Command 68, exit 1. Author data inspection used a string to index layer_meta. TypeError: list indices must be integers or slices, not str. No output created by the failed inspection. Command 69 reads layer_meta as a list and repeats the batch.

## Additional verification before timing the checker

- Commands 69–70. Confirmed scope counts and found a captured split witness in sp4 L00 KV6 Q25. Additional author check planned within the same CPU model scope. Test a NumPy tiling of the package lane/FMA tree for feasibility of literal all-pair replay. Do not change CPU_MODEL.json. Any difference is a red comparison and retained. No device timing.
- Prior art. Project-Tensor SP1.1 CPU cuda_bulk (2026), IEEE 754 (2008) and NumPy (2020) supply the operation order and dtypes. The approach uses cache blocking and packing from the GotoBLAS matrix multiplication literature (2008), unverified, lead to check "Anatomy of high-performance matrix multiplication 2008 cache blocking". Only the CPU array layout and comparison against this receipt are specific to CARRY-S0. No prior art known to me for this exact checker.

- Command 72. Trial on SPQ3 4B L00 KV6, last 256 positions × first 2048 keys, first eight query rows checked per layout. Every checked score bit matched the package lane reference. Largest array check process peak 143756 KiB. Typical feasibility about 200–350 ns/pair in this short CPU sample, 64 × 128 tile about 200 ns/pair. No device timing or speed conclusion. Proceed with full score replay, literal lane tree per pair, both masks hashed, saved counts per position compared, boundary score bits compared to the package reference and any exact threshold ties recorded for mutant fixtures. Targets and success conditions unchanged. Any mismatch is reported, no red data replaced.

- Commands 73–74. The standalone ordered replay is scripts/carry_s0_replay.py SHA-256 69e1d1bd10fa9e590fe9205c0f7f6a6a2576948def85959f4749d4997cde1e52. First 256 positions in SPQ3 4B L00 KV6, 131584 pairs. Direct reference and tiled masks, counts, preparation pins all matched. The full comparison uses the receipt mask hashes and the hash of each complete .npy count array, including all early rows. Direct audited scores compare entire binary32 words. The model, references and inputs are pinned again.

- Command 75. Full reference replay pilot on SPQ3 1.7B L11, 536936448 visible pairs, all eight heads passed, layer 253.18 s, 137304 KiB peak. Check tile fit at 32K before expanding.

- Command 76. 32K tile comparison on MX4CAP 1.7B L11 KV6, checked score words all matched. Core times (Python process_time) around 219–221 ns/pair for 64×128, typically higher for the smaller tiles. Wall time varied with host sharing. No change to the chosen tile. The redundant replay has no effect on the scoped primary measurement. Retain every complete layer and report exact replay coverage.

- Commands 77–80. Use one foreground nice 19 Python process and two NumPy workers over independent KV groups in that same layer. BLAS and OpenMP remain single-threaded. Prior art Python concurrent.futures (2011) for the thread pool, Project-Tensor SPQ4 (2026) for head grouping. Moved the serial checker and its successful pilot to superseded/serial_replay.py and superseded/serial_pilot_sp17_L11.json. Same arithmetic, same comparisons, same process memory limit and identical tile sizes. Repeat pilot layer in the full pass.

- Command 81. Full SPQ3 1.7B ordered replay all six layers passed. Same input, codebook, rotations, norms, codes, both mask hashes, serialized counts and summaries. Replay source SHA-256 b00add13e78a6b9a53f5a00ab3a94e27fcc552165a039b4a205da9f90a23e882.

- Commands 82–83. Serial and paired-worker L11 hashes identical. SP17 all layers checked 3221618688 visible pairs, 4695564 audited score words, zero differences. Wrote census and model tables from saved measurements including zero differences, position-any denominators, pooled within capture only.
- Commands 84–90. Confirmed AB-1 model pins, quality orientations, timing instrument and benchmark adapter. Two frozen harnesses have byte-identical Triton K1 row comparisons. They are benchmark code outside the ten engine sites. No live K1 match in the consumer roots. Added both to CENSUS.json as harness_comparators and retained the engine-only file at superseded/engine_census.json. The draft must replace the SP adapter and keep the FLASH and F32 controls.

- Command 91. Design options and source checks. Prior art. Project-Tensor SP1/SP1.1/SP2/PF2/EB/DS1, APA certificates and ENG9-S0 §14 (2026) supply the existing conventions, containment, options, tests and entries. Flash-Decoding (2023) supplies partitioned reduction, BLASST (2025) the threshold, online normalizer (2018) the separate softmax state. Parallel prefix (1986/1990) supplies the optional scan. External items unverified, lead to check "Flash-Decoding 2023", "BLASST 2512.12087", "online normalizer calculation for softmax 2018", "parallel prefix scan 1986 all prefix sums 1990". The count of logical maximum inputs is arithmetic on the existing loops. No prior art known to me for the carry-specific A/B comparison in these captures.

- Command 92. Full SPQ3 4B ordered replay all six layers passed. No per-layer hash discrepancy, failed containment or audited score mismatch. Verify all counts and retrieve real equality fixtures before the draft.

## Draft only

- Commands 93–96. SPQ3 literal replay 9664856064 pairs, 14086692 audited score words, zero disagreements. SP4 L07 KV0 Q1 p=2328 key=1889 is a tie for both comparisons. The draft uses that captured witness. Quality floor and speed orientation re-read from AB-1, DS1 R10/R11, PF2 and the compact score source. Quantizer provenance also cites PACKED_BACKEND at apa_packed.py:317–321.
- Prior art. Project-Tensor AB-1, DS1, PF2 (2026) for windows, KL directions, controls and timing. FLASH (FlashAttention-2 2023) and math SDPA for references. Relative entropy (1951), paired bootstrap (1979/1993), two one-sided equivalence checks (1987), program mutation testing (1978), Thinking Machines Lab batch invariance (2025). External items unverified, lead to check by the title and year terms in DESIGN.md. CARRY-S0 proposes the packed adapters, joint per-phase rule, fixed carry witnesses, cost cells and tie preference. No prior art known to me for this particular registration. No A/B executed or registered by this seat.

- Command 97. Prior art recorded in design. Also cite asymmetric distance computation (2011) and grouped-query attention (2023) for the existing dot against codes and GQA semantics. No new quantizer or device algorithm here. Unverified, lead to check "asymmetric distance computation 2011", "grouped query attention 2023".

- Commands 98–99. Ordered replay passed for all available 4B 32K data, L00 only, 4557.17 s. No promotion of this partial data to six layers or to measured active model routing. Inspected the saved comparison counts and process guard for the next long pass.
