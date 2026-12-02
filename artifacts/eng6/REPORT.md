# ENG6 report (lead copy of the seat's final message, 2026-11-30)

Lead notes, outside the seat's text:
- **m04 ruling (lead registration fault):** m04 is an equivalent mutant on this build. The mutated division
  `weight.numel() / V` executes (the marker shows it), but on every V = 0 path Build E refuses or returns before
  `row` is used, so the compiled code never traps. No test could fail on it. Recorded as equivalent, with the
  registration fault mine. The property it guards (no host division by V) is covered by the Z1 census.
- **Premise fault (lead):** the order said ENG5's host-operand guard is in production. It is not: ENG5-S shipped
  without Part H. The seat measured the admitted rows against Build B's own behaviour instead, which is what R3
  needs.

---

**Verdict: the seat's part passes except one mutant, which is RED.** G1, G4's CPU half, G6 and the Z1 census pass. Mutants m01, m02, m03 and m08 are killed on CPU. **m04_row_by_division survives**: on this build, dividing by V = 0 on the host does not trap, and Build E never uses `row` when V = 0, so no V = 0 row can see the mutant. Per L35 I stopped there and added no extra rows. G2, G3, G4's GPU half, G7 and the GPU mutants (m05, m06, m07) are staged, and every line's dry run exits 78. **A wrong premise in the order:** ENG5's host-operand guard is not in production 7a21f68e. Commit 5660f4755 shipped ENG5-S "without the host-operand guards". So I measured G1's admitted rows and R3's last sentence against Build B's own behaviour on the same host operands: same outcome, exception type, message, result and CUDA call count.

## Gates
- **G1: PASS.** `g1/G1_E.xml` shows 90 passed in 344.86 s. That covers:
  - 47 Q1 refusal rows (every clause for each entry);
  - 5 E1 and E2 host refusal rows;
  - 4 Z2 empty-result rows and 9 Z2 refusal rows, each matched to the call count on Build B's sibling path;
  - 23 admitted and sibling rows unchanged from Build B;
  - the record-completeness test and the `_storage_free_stats` smoke test.

  Every refusal gives `RuntimeError("<entry>: …")` with 0 CUDA calls. The same tests judged on Build B's record give 53 failed, 37 passed (`g1/G1_tests_on_B_record.xml`).
- **G2: STAGED** (g2_B, g2_E).
- **G3: STAGED** (g3_E, g3_B, g3_m05, g3_m06, g3_m07).
- **G4: CPU PASS; GPU STAGED.**
- **G5: FAIL on m04 (RED).** m01, m02, m03 and m08 are KILLED; m05, m06 and m07 are STAGED.
- **G6: PASS.** Every write is in the writable set. No GPU use, no git writes, nothing deleted. `git status` shows no writes by tests.
- **G7: STAGED.** It will be REPORTED once the lead runs it.

## Z1 census summary (`DIV_CENSUS.json`, Build B line numbers)
134 host sites. Inside the order's definition: 45 guarded, 2 cannot_be_zero, 12 defect. Outside it: 35 compile-time constants, 30 literals, 7 floating-point divisions, 3 element sizes.

L55 witnesses, one per class:
- **guarded:** kernels.cu:4407 `bulk.numel()/S`, with `S == 0 → return` at :4406;
- **cannot_be_zero:** matmul.cu:135 `INT_MAX / p.batch`, where p.batch starts at 1 and is multiplied only by extents ≥ 1;
- **defect:** kernels.cu:5688.

Defect rows and their fixes:
| Site | Fix |
|---|---|
| conv.cu:139, :140 (floor_div by stride sh/sw) | make_dims refuses `sh == 0 \|\| sw == 0` first: "`<entry>: conv/pool stride (sh, sw) must be nonzero`". This refuses, as Build B's sibling oh/ow ≤ 0 path does. |
| kernels.cu:4639, :4781 (`K / group_size`) | Q1 validator: `group_size must be > 0` |
| kernels.cu:4780 (`x.numel()/K`, fused) | Q1 validator: `in_features must be > 0` (K = 0) |
| kernels.cu:5471 (mxfp4 `x.numel()/K`, G = 0) | M is computed as a product of x's leading extents. M == 0 or N == 0 returns the empty result, as Build B's sibling path at :5476 does. K == 0 with a non-empty output is refused. |
| kernels.cu:5630, :5632 (kv_int4_pack `D % group`, `D / group`) | `group must be nonzero`, refused as Build B's sibling "D must be even…" path does |
| kernels.cu:5670 (kv_int4_unpack `D / group`) | `group must be nonzero`, refused as Build B's sibling "slice out of range" path does |
| kernels.cu:5688 (embedding forward `/V`) | E1: `row` is the product of `weight.shape[1:]`. V = 0 with a non-empty idx is refused; V = 0 with an empty idx returns the empty result. |
| kernels.cu:5706 (embedding backward `/V`) | `row` is a product |
| kernels.cu:9252 (gated_delta_step `H % Hk`) | Hk == 0 is refused, after Build B's existing "head mismatch" check |

## E2's mechanism and the reason for it
- **Host idx:** a host loop finds the first index outside [0, V). No CUDA call.
- **CUDA idx:**
  1. one 8-byte allocation, filled with 0xFF by `cudaMemsetAsync`;
  2. `embed_index_check_kernel`, which records the first bad position with `atomicMin`;
  3. one 8-byte `cudaMemcpy` readback;
  4. on the error path only, a second 8-byte readback of the offending value.

  The refusal names the position and the value.

**Why:**
- The gather and scatter kernels stay byte-identical, so R1 holds by construction.
- The refusal is raised on the host before the gather or scatter is launched. So no kernel ever indexes `weight` or the gradient with a bad value.
- The same check runs again in `embedding_backward` (E3), so an index changed in place after the forward is refused. That row uses `write_rows` in G3.
- The cost is one launch and one host sync per call; G7 measures it.

## Diff summary
`source.diff` (sha256 cbd9de51…): 4 files, +165 / −33.
- **kernels.cu:**
  - `validate_int4_weight` and `validate_int4_x`, shared by the three int4 entries;
  - embedding E1–E3, with `embedding_row`, `embedding_check_indices` and the check kernel;
  - `Storage::~Storage` checks the status of `cudaFree` / `cudaFreeAsync`. On failure, `note_storage_free_failure` counts it, stores the error name and calls `cudaGetLastError()`. `storage_free_stats` reads them back. The destructor never throws.
  - the Z2 fixes for mxfp4, kv_int4 and gated_delta_step.
- **conv.cu:** make_dims takes the entry name and refuses a zero stride.
- **bindings.cpp:** the `_storage_free_stats` entry.
- **core.h:** one declaration.

No existing test was edited and no knob was added.

## Every module sha256
| Build | Module sha256 |
|---|---|
| B | a02d74742227556996a0430f3b88c8b90dba3047f937af17e0a789400c222ac2 |
| E | 6990a042a53bba7b3329eab7817143477e7d053621f48fc2e980d4887b23d76d |
| m01 | 6b5a92379c7b321ce396ffb34337a641f202dee912a537c95da322675fa303ef |
| m02 | cffb6baccb6926f1b05b06bd9a224f0a404bd28944b3c83181bfc6dc85921820 |
| m03 | 0a56e13e27ee6597af92c9b232a37b3ebec6b97aeeb15152546529265f4ce8de |
| m04 | 93aec3deca5b2af758863c5a8f23c42601be97b849927cd10d42463a8f6d298f |
| m05 | f27aa25bec5a4f060ac0dba52a04d66dc9bea956dd2944817643d1b1af3779ca |
| m06 | 3a6d8a6725058fc05268977633e38a5853a249a94fe2b2fdbb5d8402636bd39c |
| m07 | 2def810423f1c74afff2fd8c11923b8090145af6a987149922cb1f39d3ec6964 |
| m08 | 683cddbd1b4a3dfb5a94edec8804362498dada0b8bcc5a3428e632280e1e044f |

Source maps are in `build/BUILD_<arm>.json` (B a09ec50f…, E de0433bd…).

## G4's CPU per-ID result and the intended changes
- **Result:** cpu_B and cpu_E each have 5919 IDs: 3173 passed, 2176 failed (GPU tests with CUDA hidden), 555 skipped, 15 errors, and 1 collection error (test_selector_accuracy.py). There are 0 differences (`G4_CPU_COMPARE.json`). The L128 tree check passed after both runs.
- **Intended changes** (`INTENDED_CHANGES.json`, written before any Build E run): no existing-test edits. It lists 20 behaviour-change classes, IC01–IC20 (rulings Q1, Q2, E1–E3, Z2, S1, S2), including:
  - message-only changes for refusals Build B already made (IC07);
  - out-of-range indices with `weight [V, 0]` (IC12);
  - Q2's K = 0 refusal covering int4_dequant's empty `[0, N]` result and int4_linear's K = 0 matmul result (IC02).

## Mutant table
| Mutant | Result |
|---|---|
| m01_group_size_unchecked | KILLED: 3/3 named tests fail (SIGFPE); marker present |
| m02_scales_shape_unchecked | KILLED: 6/6 fail (the rows reach a CUDA call); marker present |
| m03_idx_dtype_unchecked | KILLED: 2/2 fail; marker present |
| m04_row_by_division | **SURVIVED (RED)**: 3/3 named rows pass, although the marker shows the mutated line ran |
| m05_range_check_skipped | STAGED as g3_m05 (rule idx_refused) |
| m06_free_status_dropped | STAGED as g3_m06 (rule free_counted) |
| m07_error_not_consumed | STAGED as g3_m07 (rule later_entry_clean) |
| m08_one_div_fix_reverted | KILLED: 1/1 fails (SIGFPE); marker present |

## Each staged GPU line with its dry-run exit
The lead runs `python3 -B -P scripts/eng6_gpu_line.py run <line>` from the worktree root. That runs `forge-gpu-run --min <s> --max 540 --label eng6-<line> -- timeout <s>s python3 -B -P scripts/eng6_gpu_step.py <line>`. The lease check is at eng6_gpu_step.py:2.

| Line | --min | Inner timeout | Expected peak host bytes | Dry-run exit |
|---|---|---|---|---|
| g2_B, g2_E | 120 | 420s | 3 GiB | 78 / 78 |
| g3_E, g3_B, g3_m05, g3_m06, g3_m07 | 120 | 420s | 3 GiB | 78 each |
| g4_B_01 … g4_B_10 | 480 | 500s | 6 GiB | 78 each |
| g4_E_01 … g4_E_10 | 480 | 500s | 6 GiB | 78 each |
| g7 | 240 | 480s | 3 GiB | 78 |

- **After the lines (CPU):**
  - `eng6_gpu_verdict.py g2compare artifacts/eng6/gpu/g2_B artifacts/eng6/gpu/g2_E artifacts/eng6/G2_COMPARE.json`
  - `eng6_g4_compare.py artifacts/eng6/g4/gpu_B/outcomes.json artifacts/eng6/g4/gpu_E/outcomes.json artifacts/eng6/G4_GPU_COMPARE.json`
- **Post-device self-test (L48):** 43/43, covering the verdict rules, byte compare and readback of f32, f16 and bf16 down to 1-element shapes (`gpu_dry/VERDICT_SELFTEST.json`).
- **Not driven on CPU:** the step's children start with the lease check, so they cannot run outside a lease.

## Consumer lists (`CONSUMERS.json`)
| Role | Count | Sites |
|---|---|---|
| Product C++ callers | 21 | all reach the checks inside the bound C++ functions, including int4_grad's dequant and the embedding closure |
| Product Python callers | 27 | |
| Voice consumer sites | 7 | kokoro_tc/model.py:802, :850, :862; all int64 idx |
| GRAPA consumer sites | 4 | nn.Embedding; idx cast to int64 at grapa/model.py:82-83 |
| GRM consumer sites | 19 | int4 linears, kv_int4 with constant groups, mxfp4, gated_delta_step, two embeddings with int64 idx |

The engine has no int32 dtype at all. No consumer passes an operand this round refuses, so this is not RED.

## CHANGELOG entry (tensor_cuda/CHANGELOG.md)
```
## 2026-11-30 — ENG6 (orders/ENG6_OPERAND_CONTRACTS.md), commit: 
- int4_dequant, int4_linear, int4_linear_fused share one validator: packed uint8 rank 2, scales float16 [N, K/group_size],
  group_size > 0, K = 2*packed.shape[1] > 0, K % group_size == 0, non-empty zeros float16 [N, K/group_size], x rank >= 1
  with x.shape[-1] == K; refused before any CUDA call naming the entry and operand (rulings Q1, Q2; fixes INT4-K0-UNWRITTEN).
- embedding: weight rank >= 1, idx int64, V == 0 with non-empty idx refused; row is the product of weight.shape[1:];
  V == 0 with empty idx returns the empty result; every index outside [0, V) is refused by the call (host scan for host
  idx; check kernel + 8-byte readback for CUDA idx), in the forward and again in the backward (E1-E3; EMBED-V0-DIV).
- Storage::~Storage checks cudaFree/cudaFreeAsync, counts failures with the last error name (_C._storage_free_stats),
  never throws, and consumes its own error from the last-error slot (S1, S2; NATIVE-STORAGE-FREE-STATUS).
- Zero-divisor census (artifacts/eng6/DIV_CENSUS.json); fixes: conv/pool zero stride, mxfp4 zero groups, kv_int4 group 0,
  gated_delta_step zero key heads (Z1, Z2).
```

## Deviations
1. **m04 is RED** (G5). See the mutant table and `MUTANT_RESULTS.json`. Build B's own V = 0 rows did not trap either: e03 returned an unwritten `[2, 4]` output.
2. **Wrong premise in the order** about ENG5's guard. Rows were measured against Build B's behaviour instead (described at the top).
3. **e02 uses uint8 indices**, because the engine cannot build an int32 tensor. The MUTANTS.json named assertion was updated before any mutant ran.
4. **Tooling slips under L56(a), re-run each time:**
   - a waiter used pgrep and caught its own shell;
   - two foreground commands passed the tool's 600 s limit and were waited on to completion;
   - cpu_B r0 ran with a missing basetemp parent (2001 errors). It was superseded, and my in-flight cpu_E r0 was stopped; the tree was sha-checked afterwards.
5. **One script repair under L56(b):** eng6_rows H(). `np.ascontiguousarray` turns 0-d arrays into 1-d, so the rank-0 rows were wrong. The B and E records were re-taken; r0 and r1 are kept and marked superseded. The step script's timeout, ctypes and compare-rule changes were made before staging; no line has run.
6. **E3 is evidenced on the GPU line plus a code citation.** No CPU path reaches the backward with an out-of-range index.
7. **Comment length:** the E2 prior-art comment includes one "Ours: …" clause. It was left as built to keep the receipted source maps valid.
8. **Leave and list (scratch):** /tmp/eng6_shim, /tmp/eng6_src_B, /tmp/eng6_src_m0{1..8}_* (8 trees), /tmp/eng6_tmp.
9. **Disk:** /mnt/ForgeRealm free space fell from 96 GB to 50 GB during the round, from other users. My usage is about 1 GB under build-eng6.
10. **Screen before push:** suite outcomes and `READ_AUDIT.json` contain local paths.

## Every file written
All paths are under `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng6/`.
- **Engine:** `tensor_cuda/src/kernels.cu`, `tensor_cuda/src/conv.cu`, `tensor_cuda/src/bindings.cpp`, `tensor_cuda/include/tc/core.h`, and the installed module `tensor_cuda/tensor_cuda/_tensor_cuda.cpython-312-x86_64-linux-gnu.so` (Build E).
- **Tests:** `tensor_cuda/tests/test_eng6_operand_contracts.py`, `tensor_cuda/tests/support/eng6_free_inject.c`.
- **Scripts:** `scripts/eng6_{build,divscan,census,rows,probe,suite,g4_compare,gpu_step,gpu_line,gpu_verdict,mutants,readaudit}.py`. All run as `python3 -B -P`, and none shares a standard-library module name.
- **Receipts:** `artifacts/eng6/`: preflight_L01.txt, L99_readings.txt, div_scan_B.json, DIV_CENSUS.json, BOUNDARY_CENSUS.json, CONSUMERS.json, INTENDED_CHANGES.json, MUTANTS.json, MUTANT_RESULTS.json, G4_CPU_COMPARE.json, READ_AUDIT.json, GPU_LINES.json, source.diff, LEDGER.md, build/, g1/, g4/{cpu_B,cpu_E,superseded}, mutants/, gpu_dry/, suite_src/{B,E}.
- **Builds:** `tensor_cuda/build-eng6/{B,E,m01…m08}`, with a pkg/ directory in each.
- **Logs:** `logs/eng6_build_{B,E,mutants}.log`, `logs/eng6_probe_B.log`, `logs/eng6_g1_E.log`, `logs/eng6_g4_cpu_{B,E}.log` and their r0 versions.

## Prior art
- **Q1:** GPTQ (Frantar et al., 2022) and AWQ (Lin et al., 2023) group-quantized int4 layouts with `[N, K/group_size]` scales, plus this engine's validate_intn_weight. I took the layout and the clause wording.
- **E2/E3:** PyTorch's embedding index check ("index out of range in self": a host check for CPU tensors, a device-side assert for CUDA ones). I took "refuse every index outside [0, V)". Mine: a check kernel that records the first offending position with atomicMin, then one synchronous 8-byte readback (CUDA runtime cudaMemcpy).
- **S1/S2:** the CUDA runtime error model (each call returns its status; cudaGetLastError returns and resets the last error, except sticky errors); PyTorch's C10_CUDA_CHECK_WARN (consume, never throw in a destructor), as this file's P1T drain path already does. Mine: the counter and the last error name.
- **G3 injection:** LD_PRELOAD with dlsym(RTLD_NEXT), as in ENG3's counter, and library-interposition fault injection (LFI, Marinescu and Candea, 2009; unverified, lead to check "library fault injection LFI interposition"). Mine: producing the failure through a real `cudaSetDevice` call so the last-error slot holds it.
- **Sticky row:** the CUDA driver API (cuModuleLoadData / cuLaunchKernel) with a PTX `trap`.
- **G5:** mutation testing (DeMillo, Lipton and Sayward, 1978).
- **G1/G2/G4:** differential testing of two builds (McKeeman, 1998; unverified, lead to check). The read audit uses PEP 578 audit hooks.
- **Z1 scanner:** standard lexing (comment and string blanking, brace matching; Aho, Sethi and Ullman, 1986). No prior art known to me for the census table itself.

G4's GPU half, G2, G3, G7 and the GPU mutants are STAGED. Every dry run exited 78.
