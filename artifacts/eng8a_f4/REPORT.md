# ENG8A-F4 seat report (Claude Opus 5.5 Agent seat): report (Claude Opus 5.5, high effort)

Filed verbatim by the lead from the seat's final message (order orders/ENG8A_F4_REV4_FIXES.md (a732b1a14)).

I've carried out ENG8A-F4. My part of the round passes, but nothing has run on a GPU yet, so the round is not accepted until your lines pass. One GL1 clause cannot be observed on the CPU as written (Deviation 1); please rule on it.

# ENG8A-F4 seat report (Claude Opus 5.5 Agent seat, order a732b1a14)

**Verdict: the seat's part passes. The GPU gates are staged, not run.**
- **CPU gates:** GL0 (CPU part), GL1, GL2, GL4's CPU kills, GL5 and GL6 pass.
- **GPU:** GL3, GL0's GPU row, GL1's one-element values and mutant mL1 are staged in 8 lines. Every dry run exits 78.

## Gates
| Gate | Result |
|---|---|
| GL0 | **PASS** for the CPU part (Build H, before any edit). REV4-F02 and REV4-F03 reproduce exactly as REV4's receipt shows. The REV4-F01 GPU row is **STAGED** (`gl0_H`). |
| GL1 | **PASS** for the CPU clauses: 14 new stand-in rows. All 14 pass on I; 13 fail on H (only the rank-8 control passes there). The one-element row's "values as G's" clause is **STAGED** on the GPU (`gl1v_G` against `gl3_I`); see Deviation 1. |
| GL2 | **PASS**: 23 differences between H and I, all intended new IDs; 0 existing IDs changed. |
| GL3 | **STAGED**: lines `gl3_I` and `gpu_I_01` to `gpu_I_04`. |
| GL4 | mL2 and mL3 **KILLED** (CPU). mL1 **STAGED** (`mut_mL1`). |
| GL5 | **PASS**: the Scope locator now reads `ops.cpp:1020 (1017 at Build H, 1014 at Build G)`, with its anchor checked at I. |
| GL6 | **PASS**: writes only in the writable set. No GPU use, no git writes, nothing deleted. |

## Diff summary per ruling
- `source.diff` (4c8ff397…): 2 product files, +17/−7.
- `test_change.diff` (7e1937d2…): +166 lines, 0 removed.

**R-L1, `src/ops.cpp` `nan_to_num`:**
- **Forward:** when `tc::grad_enabled()` and the input requires grad, it computes `finite = ew_unary(a, U_ISFINITE)` after `ew_nan_to_num`. This is the same condition `from_op` uses. The closure captures `finite`, not the input.
- **Backward:** it flattens `finite`, `g` and a zeros array to rank 1, applies `where_nd`, then reshapes to `g.shape`. Reshape is metadata only.
- **No extra work without grad** (`RL1_FORWARD_WORK.json`, stand-in counts):

  | Input | H | I |
  |---|---|---|
  | does not require grad | 1 launch / 1 allocation | 1 / 1 |
  | requires grad, under no_grad | 1 / 1 | 1 / 1 |
  | requires grad | 1 / 1 | 2 / 2 (the mask) |

**R-L2, `tensor_cuda/functional.py`:**
- New helper `_type_name(arg)` returns `str.__str__(type.__dict__["__name__"].__get__(type(arg)))`.
- It is used at both named refusals: the type gate and the `operator.index` wrap.
- The `str.__str__` step covers a `str` subclass stored in the name slot. A scratch probe showed such a subclass's `__format__` runs under an f-string.

**R-L3:** ruled, no code change (CHANGELOG note).

**R-L4:** census receipt only (`CLEANUP_CENSUS.json`).

## Module sha256s
| Build | Module sha256 | Notes |
|---|---|---|
| G (reference, read-only) | 00dd20701507fd8999158e7f453e78a25e8864dccd2de82f02f879330dd50fd0 | |
| H (reference, read-only) | 25b7a4255e1bc24c3a1b356288919d46e4010bb677f597efabe4a824e8cd095f | |
| I | 675d96e75a623695c54d1416c2beef216e41e806b96d00a46d7b25b8cd9776cf | source map 5664037f167278bc7458483380294748fa652c0c2c56d6a27ca25686f64c8518 |
| mL1 | 300f6ba6b3e02917dbe4c3b29bd87b43bbbea27c36ee86fb1fb58f4bed1fa2df | `ops.cpp` patched (2884ab24…); differs from I only in `ops.cpp` |
| mL2 | 69410063fcbb64ff192fee2d4ca21d445e22706e93fd23cd1013ac87e1753430 | `ops.cpp` patched (908911cf…); differs from I only in `ops.cpp` |
| mL3 | I's module (675d96e7…) | plus a patched `functional.py` (25825e87…) |

I's source map differs from H's in exactly two files:
- `ops.cpp` f3ea1045f6749717778ad1c1ea12993b953da7b4381b91622f73b0f636d6589a
- `functional.py` 4ef4ec4da5cfd56d0a7af044a870433e5ba76f5e5e16d5b6d11715ef33703c59

## GL0 reproduction receipts (Build H before any edit; `GL0_REPRODUCE_H.json`)
**REV4-F02:** `tc.ones([0]+[1]*8, device="cpu", requires_grad=True).nan_to_num().backward()` raises on H:
```
where: rank 9 exceeds TC_MAX_DIMS=8, the size of the op's metadata arrays (cond [0, 1, 1, 1, 1, 1, 1, 1, 1] float32, x [0, 1, 1, 1, 1, 1, 1, 1, 1] float32, y [0, 1, 1, 1, 1, 1, 1, 1, 1] float32); refused before any allocation
```
- Rank 10 gives the same error; rank 8 works.
- G serves ranks 8, 9 and 10, with the gradient shape equal to the input shape.

**REV4-F03:** `BadName(np.int64, metaclass=Meta)` with `__index__ = None`, where `Meta.__name__` is a raising property.
- In all 3 positions on H: `RuntimeError "name lookup failed"`, with `__cause__` None and `__context__` TypeError (as in REV4).
- G gives the unnamed `TypeError "'NoneType' object is not callable"`.
- The same metaclass on a non-int class (`BadGate`) gives the same RuntimeError at the type gate, on both G and H. That is why R-L2 covers both refusals.

**REV4-F01:** staged as line `gl0_H`, not run:
- forward, then `x.detach().fill_(+inf)` or `fill_(3.0)`, then backward, in float32, float16 and bfloat16;
- the gradient records are kept for the H vs I compare.

**After the fix (`GL0_AFTER_I.json`):**
- Ranks 8, 9 and 10 (empty) are all served, as on G.
- BadName gives `TypeError "causal_pv: <arg> must be an int (got BadName)"` with `__cause__` TypeError.
- BadGate gives `TypeError "… (got BadGate)"`.

## GL1 rows (`GL1_CPU_ROWS.json`; I / H / G)
| Row | I | H | G |
|---|---|---|---|
| `test_gl1_nan_to_num_rank_served[cpu:9:0, cuda:9:0]` | ok, grad shape = input, float32 | where rank-9 error | ok |
| `…[cuda:9:1]` | ok, 2 launches (fill + select, so not an empty-only path) | rank error | ok |
| `…[cuda:10:1]` | ok | rank error | ok |
| `…[cuda:8:1]` (control) | ok | ok | ok |
| `test_gl1_type_name_refusal[{3 args}-index]` | TypeError "(got BadName)", cause TypeError, 0 CUDA calls, slot 0 | RuntimeError "eng8af4 name lookup" | unnamed TypeError |
| `…-gate` | TypeError "(got BadGate)", no cause, 0 calls | RuntimeError | RuntimeError |
| `…-strsub` | TypeError "(got Renamed)", cause TypeError, 0 calls | RuntimeError "eng8af4 name format" | unnamed TypeError |

**Census change (`CLEANUP_CENSUS.json`, 46 rows: 26 consume on failure, 12 cannot leave the slot set, 8 need the fix):**
- Build I's C++ sources differ from H's only in `ops.cpp`, so every `ops.cpp` locator after line 251 moved by +3.
- **Scope (REV4-F05):** `ops.cpp:1014` → `ops.cpp:1020 (1017 at Build H, 1014 at Build G)`.
- **`~BackwardGemm` row:** 694-704 → 697-707.
- **Its inner `initialize()` locator:** 776-778 → 789-791 (786-788 at H). The carried 776-778 was stale even at G.
- **Anchors:** checked at I.
- **`fixed_this_round`:** [] (no cleanup site was fixed this round).
- **R-L1's mask:** its release reaches `Storage::~Storage`, an existing census row. No new site class.

**Operand census (`OPERAND_CENSUS.txt`):**
- **Package:** the `nan_to_num` callers are still `functional.py:159` and `:192`.
- **Test files:** `test_eng8a_gpu.py` and `test_eng8a_stand_in.py` call `Tensor.nan_to_num`. 22 test files reach a changed function; all are in GL2's suite.
- **Consumer roots:** GRM core 0 hits, Voice engine 0 hits. GRAPA has 104 hits, all `np.nan_to_num` or copies of the binding line.
- **`causal_pv` / `_type_name`:** no caller outside the package.

## GL2 per-ID result and intended changes
- **Run:** cpu99_I (r2) in its own scope: 6343 IDs, 3180 passed / 2451 failed / 712 skipped. The collection error is the same as H's; 0 tree writes.
- **Baseline:** F3's cpu99_H, 6320 IDs.
- **Verdict: PASS.** 23 differences, all intended; `existing_ids_changed` is empty (`GL2_CPU_COMPARE.json`). The r1 run gave the identical per-ID result (`*.r1`).

`INTENDED_CHANGES.json` was written at 15:09:22 UTC, from the observed after-run and before the verdict.
- **gl2_cpu (H vs I):**
  - R-L1: `test_gl1_nan_to_num_rank_served[cpu:9:0, cuda:10:1, cuda:8:1, cuda:9:0, cuda:9:1]` (5), passed.
  - R-L2: `test_gl1_type_name_refusal[{chunk_rows,first_query,window}-{gate,index,strsub}]` (9), passed.
  - R-L1: `test_gl3_nan_to_num_grad_after_inplace_write[{to_finite,to_inf}-{bfloat16,float16,float32}]` (6), skipped.
  - R-L1: `test_gl3_nan_to_num_grad_high_rank[rank10, rank9, rank9_one]` (3), skipped.
- **gl3_gpu (F T22 vs I), registered before any GPU run:**
  - F3's 70 registrations, carried.
  - This round's 14 stand-in IDs, expected skipped.
  - This round's 9 GPU rows, expected passed.
  - No existing ID is registered as changing.

## Mutant table
`MUTANTS.json` was written at 15:10:36 UTC, before any mutant ran. Results are in `MUTANT_RESULTS.json`.

| Mutant | Result |
|---|---|
| mL1 (the backward reads the input's storage again) | **STAGED** (`mut_mL1`). Killing rows: the 6 in-place rows. |
| mL2 (the select is rank-limited again) | **KILLED**: `[cuda:9:1]`, `[cuda:9:0]` and `[cpu:9:0]` all raise "where: rank 9 exceeds TC_MAX_DIMS=8". Marker present in each. |
| mL3 (the type name is read through the metaclass property) | **KILLED**: `test_gl1_type_name_refusal[first_query-index]` raises RuntimeError "eng8af4 name lookup". Marker present. |

## Staged GPU lines (`GPU_LINES.json`)
Each line's command is `forge-gpu-run --min <s> --max 540 --label eng8af4-<line> -- timeout <t>s python3 -B -P scripts/eng8af4_gpu_step.py <line>`. Run them with `python3 -B -P scripts/eng8af4_gpu_line.py run <line>` from the worktree root, then `scripts/eng8af4_gpu_verdict.py`.

| Line | Rows | --min / timeout | Dry-run exit |
|---|---|---|---|
| gl0_H | 6 in-place rows on H (expected to fail; reproduction) | 120 / 300 | 78 |
| gl1v_G | rank9_one, rank9, rank10 on G (the values reference) | 120 / 300 | 78 |
| gl3_I | 44 rows (see below) | 180 / 300 | 78 |
| mut_mL1 | 6 in-place rows | 120 / 300 | 78 |
| gpu_I_01 … gpu_I_04 | suite parts, budget 360 s; F (T22) vs I | 480 / 500 | 78 each |

**gl3_I's 44 rows:** 6 in-place, 3 rank, GK3 ×3, R-G2, GF4's 14 (including R-F5 ×2, F01/F02 and the C++ rows), and GA4/GA5's 17. Its finite-V records are compared with F's T22 records bitwise.

**Checks before staging:**
- **Dry runs:** budget 540 ≥ min, and no governor or lease record.
- **HOST_PROOF:** 59/59 step rows have their entry preconditions held, including a `fill_` check that the write goes through an alias sharing the input's storage.
- **Host engine:** I's rule passes all 12 GL3 rows. H/mL1's rule fails only the 6 in-place rows. G's rule fails in-place, rank9 and rank10, and passes rank9_one. mL2's rule raises on the 3 rank rows.
- **Helpers and verdict driver:** give the expected results.
- **LEASE_SIDE:** all 5 distinct paths exit 0 under bwrap.
- **Estimate:** about 1.4 s per row, from F's T22 line times.
- **Write-once paths:** `artifacts/eng8a_f4/gpu/<line>/`, `artifacts/eng8a_f4/suite/gpu_I/part_<n>/` and `/tmp/eng8af4_pt/gpu_*`.
- **Inputs the lines need:** `/tmp/eng8af4_mut/mL1/pkg` and `/tmp/eng8af4_tree_I`.

## CHANGELOG entry
```
## 2026-12-15 — ENG8A-F4 (orders/ENG8A_F4_REV4_FIXES.md), commit:
- src/ops.cpp nan_to_num (R-L1; ENG8AREV4-F01, F02): when the input requires grad (grad mode on), the forward also
  computes the input's finite mask, and the backward captures that mask instead of the input; the backward reads no
  storage the caller can write. The backward's select flattens the mask, the incoming gradient and zeros to rank 1,
  selects and restores the gradient's shape, so it serves every rank the forward accepts (rank 9 and above and empty
  tensors as Build G served them). Result: the incoming gradient where the input was finite at forward time, 0 where it
  was NaN or +/-inf, unchanged by later writes to the input. No extra forward work when the input does not require grad
  or grad mode is off. The engine-wide saved-input version check is registered separately.
- tc.causal_pv (R-L2; ENG8AREV4-F03): both named refusals (the type gate and the operator.index wrap) read the argument's
  type name from the type's own __name__ slot as an exact str, running no caller code (a metaclass __name__ property, a
  str subclass in the slot). Messages are unchanged for every type whose metaclass does not override __name__.
- R-L3 (ENG8AREV4-F04), ruled: R-K2 converts Exception subclasses only; a BaseException that is not an Exception
  (KeyboardInterrupt, SystemExit, a caller-defined one) propagates unchanged, as Python convention requires. No code change.
- Cleanup census (R-L4; ENG8AREV4-F05): artifacts/eng8a_f4/CLEANUP_CENSUS.json moves the ops.cpp locators to Build I:
  the bp::Scope instantiation at ops.cpp:1020, the ~BackwardGemm row (697-707) and its initialize() locator (789-791).
- Tests: stand-in rows for nan_to_num's backward at rank 9 and 10 (empty on CPU and CUDA devices, one element; rank 8
  control) and for the type-name refusal (raising metaclass at the conversion refusal and at the type gate, str-subclass
  name); GPU rows for the gradient after an in-place write of +inf or 3.0 over the input (float32, float16, bfloat16)
  and for rank 9/10 values, including a one-element rank-9 row.
```

## Deviations
1. **GL1's "values as G's" for the one-element rank-9 row cannot be observed on the CPU.**
   - A nonempty CPU-device `nan_to_num` raises "no CUDA-capable device" on every build.
   - The stand-in records launches but executes none. So both G's value (seed fill) and I's value (select) come out of unexecuted kernels.
   - On the CPU, GL1 checks: served, no rank error, gradient shape and dtype as G's, and the select's launch. That launch rules out an empty-only path, and mL2 is killed by these rows.
   - The values are staged instead: `gl1v_G` against `gl3_I`. The `rank9_one` gradient must be 1 on both builds, and the rank 9/10 records must equal G's at every finite position.
   - If you read that clause as CPU-only, it cannot hold as written and GL1 is RED on that clause.
2. **R-L2 is applied at both named refusals, not only the conversion wrap.**
   - The type gate had the same defect on G and H (BadGate rows).
   - For a metaclass whose `__name__` property returns a different, non-raising string, the message now names the type's slot name at both sites.
   - R-L2 requires this at the conversion refusal; at the gate it goes beyond the ruling, which ties to R-L5's "no message changes".
3. **My own new GPU row was defective and was fixed before any GPU run.**
   - The host proof's first run (`HOST_PROOF.r1.json`) showed `test_gl3_nan_to_num_grad_high_rank[rank9|rank10]` hitting "ew_binary: rank 9 exceeds TC_MAX_DIMS=8" at the upstream multiply. On a GPU it would have failed before reaching the backward.
   - The multiply now goes through rank 1. The row's ID and assertions are unchanged.
   - The r1 receipts were moved aside, not deleted: tree, cpu99_I, GL2 compare and log.
   - The tree and cpu99_I were redone as r2. r2's per-ID result is identical to r1's. The registration predates both verdicts.
   - `/tmp/eng8af4_src_I` still holds the pre-fix test copy. Build I's receipt covers only src, include and the package, so the build is unaffected.
4. **The census corrects two more stale `ops.cpp` locators beyond the Scope:** the `~BackwardGemm` row moved by R-L1, and the inner 776-778, which was stale from an earlier build.
5. **Additions beyond the minimum:**
   - the `gl1v_G` line;
   - the rank-10 rows;
   - the gate and strsub rows;
   - the cuda:8:1 control;
   - `RL1_FORWARD_WORK.json`.
6. **L56 items:**
   - (a) a slip: the first configure was given the tree root (nothing built); re-run with the `tensor_cuda/` folder.
   - (a) a slip in my census note text (:329/:352 → :330/:353); corrected and re-run.
   - (b) repair 1 of 3: the host engine lacked `reshape`.
   - Three tool writes were blocked by the hook and retried unchanged.
7. **The GPU suite's intended changes are a registration before the run,** not an observed after-run.
8. **Empty folders:** the lease-side run created empty `artifacts/eng8a_f4/gpu` and `suite/gpu_I`, as in F1 to F3.
9. **The harness moved the r2 suite call to the background** after its 600 s cap. I waited for its outcomes file with a bounded poll before continuing.

## Files written
All under `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/`:
- **Product:** `tensor_cuda/src/ops.cpp`, `tensor_cuda/tensor_cuda/functional.py`
- **Tests:** `tensor_cuda/tests/test_eng8a_stand_in.py` (+110), `tensor_cuda/tests/test_eng8a_gpu.py` (+56)
- **Scripts:** `scripts/eng8af4_{gl0,build,tree,suite,compare,intended,cpu_rows,mutants,gpu_step,gpu_line,gpu_verdict,host_proof,lease_side,census,operand_census,nograd_probe}.py`
- **Receipts** in `artifacts/eng8a_f4/`:
  - `LEDGER.txt`, `preflight_L01.txt`, `L58_CENSUS.txt`
  - `GL0_REPRODUCE_H.json`, `GL0_AFTER_I.json`, `GL1_CPU_ROWS.json`, `cpu_rows/{G,H,I}/`
  - `INTENDED_CHANGES.json`, `GL2_CPU_COMPARE.json`, `GL2_CPU_COMPARE.r1.json`
  - `suite/` (`TREE_I.json`, `TREE_I.r1.json`, `cpu99_I/`, `cpu99_I.r1/`, empty `gpu_I/`)
  - `MUTANTS.json`, `MUTANT_RESULTS.json`, `mutants/build/`
  - `GPU_LINES.json`, `gpu_dry/` (8 files), empty `gpu/`, `HOST_PROOF.json`, `HOST_PROOF.r1.json`, `LEASE_SIDE.json`, `RL1_FORWARD_WORK.json`
  - `CLEANUP_CENSUS.json`, `OPERAND_CENSUS.txt`, `COPIED_SCRIPTS.json`, `source.diff`, `test_change.diff`
  - `build/` (`BUILD_I.json`, `PKG_I.json`, `build_receipts*`)
- **Build:** `tensor_cuda/build-eng8a/I/` (65 MB)
- **Logs:** `logs/eng8af4_{build_I,build_mL1,build_mL2,suite_cpu99_I,suite_cpu99_I.r1,host_proof,lease_side}.log`
- **Scratch, left in place:** `/tmp/eng8af4_src_I` (22 MB), `/tmp/eng8af4_tree_I` (656 MB), `/tmp/eng8af4_tree_I.r1` (656 MB), `/tmp/eng8af4_mut` (142 MB), `/tmp/eng8af4_pt` (201 MB), `/tmp/eng8af4_tmp`, `/tmp/eng8af4_probe`

## Prior art
- **R-L1:**
  - PyTorch's `nan_to_num` derivative, `grad * isfinite(self)` (tools/autograd/derivatives.yaml), and its saved-tensor version counters.
  - I took the finite mask from it. Taking the mask at forward time, so nothing is saved that the caller can write, is mine: no prior art known to me.
  - Flatten, select, reshape is ordinary practice; no specific source known to me.
  - Unverified, lead to check: "derivatives.yaml nan_to_num", "PyTorch saved tensor version counter".
- **R-L2:**
  - CPython's `type.__name__` getset descriptor (Objects/typeobject.c) and `operator.index` (PEP 357, Oliphant, 2006).
  - Reading the slot directly is ordinary practice; no other prior art known to me.
- **R-L4 and the instruments:**
  - the CUDA Runtime error model;
  - scope guards (Alexandrescu and Marginean, 2000), for the carried bp rows;
  - reverse-mode accumulation (Linnainmaa, 1970), for the host engine;
  - LD_PRELOAD interposition (glibc);
  - bubblewrap.
- **Mutation testing:** DeMillo, Lipton and Sayward, 1978.
- **Nothing else new.**
