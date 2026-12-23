# ENG9-C report: backward now refuses saved storage written after the forward (ENG-SAVED-VERSION)

**Verdict: every CPU gate passes.** That covers GC0 to GC5, GC10 and GC11, plus GC9's stand-in line. The 10 GPU lines for GC4, GC6, GC7, GC8 and GC9 are staged, and every dry run exits 78; they are waiting for you to run them.
- No GPU was used, no git writes were made and nothing was deleted.
- No stop condition was hit:
  - no Python product change;
  - no closure arithmetic or capture list changed;
  - no inherited test pins completion where C refuses;
  - the floors held.
- The stand-in served every GC1 row on both builds, so no GC1 row moved to the GPU.

## What changed (worktree `.../tensor_fork_apa_wt_eng9c`)

**`tensor_cuda/include/tc/autograd.h`** (sha256 `54c943e6…`)
- `:22-33` `struct SavedSlot` (kind Input/Output/Aux, index, name, `NDArray data`, a reader bit mask, the revision) and `SavedSlots`.
- `:35-37` the declarations of `saved_input`, `saved_output` and `saved_aux`.
- `:51` the new member `Variable::saved`.
- `:68` the `from_op` change (R-S10): `from_op(NDArray, std::vector<Tensor>, const char*, GradFn, SavedSlots saved = {})`. The added argument defaults to `{}`, so every other caller compiles unchanged.

**`tensor_cuda/src/autograd.cpp`** (sha256 `71b2b053…`)
- `:140-174` helpers, plus `check_saved()` at `:165-173`, which throws the R-S2 text `"<op> backward: saved tensor <slot> was modified in place after the forward (revision <r0>, now <r1>)"`.
- `:176-194` `SavedSlot::label()` and the three slot builders.
- `:214-224` inside `from_op`'s `if (req)` block: a slot is kept, with its revision taken at the forward, only when its reader mask overlaps the parents active at the forward (R-S7).
- **The check site is `:361`:** `check_saved(*node);` is the first statement inside `if (node->grad.defined())`. It runs before the closure and inside the existing `try`, so the R-HG5 unwind restores every leaf gradient on a refusal (R-S9).

**`tensor_cuda/src/ops.cpp`** (sha256 `d3dc6d20…`)
- Only the tails of 42 `from_op` calls changed: 40 closures, with `int4_grad` and `intn_grad` each reached through 2 registration sites.
- GC3 shows mechanically that the closure text, with the slot lists removed, equals the base.

No other product file changed. `tc_signal` includes no engine header, so it needs no rebuild under R-S10.

## Gates

| Gate | Verdict | Receipt (`artifacts/eng9c/`) |
|---|---|---|
| GC0 | **PASS** | `GC0_VERDICT.json`, `GC0_CITES.json`, `gc0/PROBES_{B,C}.json` |
| GC1 | **PASS** | `GC1_GC2.json` |
| GC2 | **PASS** | `GC1_GC2.json` |
| GC3 | **PASS** | `GC3_CENSUS.json`, `GC3_SELFCHECK.json` |
| GC4, CPU rows | **PASS** | `GC4_CPU.json` |
| GC4, GPU rows | staged (line `gc4_C`) | — |
| GC5 | **PASS** on both lanes | `GC5_COMPARE_cpu99.json`, `GC5_COMPARE_cpuempty.json`, `GC5_CLEAN_EXPORT.json` |
| GC6, GC7, GC8, GC9 | staged | `GPU_LINES.json` |
| GC9 stand-in line | reported | `GC9_STANDIN.json` |
| GC10 | **PASS** | `GC10_MUTANTS.json` |
| GC11 | **PASS**: 119 rows, all inside the writable set | `GC11_WRITE_AUDIT.json`, `GIT_STATUS_IGNORED.txt` |

**GC0**
- All 71 GC1 refusal rows complete on Build B, which is the base behaviour.
- The S0-A probes `i1_*` match their recorded outcomes on B (completed or raised, error type and text, `a.grad` defined). The stand-in's sha256 equals the one r3 used.
- 62 of 62 cites are found. `ops.cpp` is identical between `6f23891f7` and `761f71418`.

**GC1**
- 71 of 71 rows raise the ruled text, and every leaf's `.grad` handle is unchanged after the refusal (a primed leaf keeps its `data_ptr`; the others stay None).
- The 71 rows are:
  - 62 slot rows across the 42 sites;
  - 6 view rows through `detach` or `reshape`, one or more per class;
  - 3 extra `data_ptr` plus `mark_modified()` rows.
- The 3 GPU-lane rows are skipped on the CPU.

**GC2**
- (a) 23 rows across the 20 non-reading ops complete.
- (b) 16 rows that write a parent the op does not save complete.
- (c) R-S7: `mul` with `a` frozen, then a write to `b`: completes, and `b.grad` is defined. The paired write to `a` raises `mul … input 0`. With `a` active, a write to `b` raises.
- (d) A write before the forward completes.
- (e) A write after a completed backward, followed by a fresh forward and backward, completes.
- A node whose gradient is undefined at its turn, with a written saved slot, completes.

**GC3**
- C has 0 misses and 0 extra slots. B has 62 slot misses over 40 closures.
- `Variable::data` is assigned only at `autograd.cpp:134` (make) and `:203` (from_op). This is R-S8.
- `Storage::revision` is written only by the `++` in `core.h:135`.

**GC4, CPU rows**
- On both CPU lanes, every shipped ID gives the same outcome on C as on B. The shipped set is:
  - `test_bwd_r4_checkpoint_revision.py`;
  - `test_bwd_r1_hook.py` and `test_bwd_r1_review.py` (the `attach_vjp` revision rows);
  - all `test_eng9a_*.py`;
  - `test_checkpoint.py`.
- On lane 99 the only failures are GPU rows. They fail the same way on B, and they run on line `gc4_C`.

**GC5**
- cpu99: B 7,144 IDs, C 7,265. cpuempty: the same counts.
- On each lane there are 121 differences, which are exactly the 121 registered new IDs. There are 0 unexpected differences, 0 mismatches against the registered outcomes, and the collection errors are equal.
- The L189 clean-export run: 4 runs, 118 passed and 3 skipped each, 0 differences.

## GC3 census summary

- 72 `from_op` calls:
  - 40 closures that read caller-writable storage, unguarded (42 sites);
  - 20 that read no such storage;
  - 8 that only throw;
  - 2 guarded by their own revision check (`attach_vjp`, `checkpoint`; they declare no slot, per R-S6).
- Declared slots, each with the parents whose gradient reads it:

| Ops | Slots (reading parents) |
|---|---|
| mul, matmul | `input 0`←{1}, `input 1`←{0} |
| div | `input 0`←{1}, `input 1`←{0,1} |
| maximum, minimum | `input 0`←{0,1}, `input 1`←{0,1} |
| log, relu, gelu, gelu_exact, silu, abs, sin, cos, asin, acos, atan, sinh, cosh, log2, log10, pow, max, min, prod, clamp (through its `ad` alias) | `input 0`←{0} |
| exp, sqrt, sigmoid, tanh, tan, reciprocal | `output`←{0} |
| where | `aux cond`←{0,1} |
| masked_fill | `aux mask`←{0} |
| gather | `aux index`←{0} |
| topk | `aux idx`←{0} (the indices Tensor returned to the caller shares this storage) |
| embedding | `aux idx`←{0} |
| int4_linear, int4_linear_fused, intn_linear, intn_linear_fused | `aux packed`, `aux scales`, `aux zeros`, each ←{0} |
| apa_selective_train | q, k, `aux kq`, v and (variant path only) `output`, each ←{0,1,2} |

- `nan_to_num` declares no slot (R-S5).
- The census self-check finds 1 miss each when run on the mC3 and mC4 sources.

## Mutants

All module sha256 values match their build receipts. The restored build equals the control build (`468c99a5…`), and the restored sources equal C's.

| Mutant | Killing row (`test_eng9c_saved_revision.py`) | Outcome | Marker `ENG9C_MUTANT_LINE` |
|---|---|---|---|
| mC1: check skipped | `…refuses_with_the_ruled_text[refuse-mul-input_1-scale]` | failed | mC1 |
| mC2: revision read at the backward | same row | failed | mC2 |
| mC3: `mul` declares only `a` | same row | failed | mC3 |
| mC4: `exp` declares no output slot | `[refuse-exp-output-scale]` | failed | mC4 |
| mC5: compare is `>` (now > recorded) | **equivalent** | survives the whole file; marker present in the mul row | mC5 |
| mC6: check runs for a node with an undefined gradient | `…window_complete[undefined_grad_node]` | failed | mC6 |
| mC7: slots recorded regardless of R-S7 | `…decided_at_the_forward[rs7-a_frozen-input_1]` | failed | mC7 |
| mC8: check keyed to the Tensor handle (a per-Variable counter bumped by `scale_` and `mark_modified`) | `[refuse-mul-input_1-scale-detach]` | failed | mC8 |

- **Why mC5 is equivalent:** `Storage::revision` starts at 0 and is written only by `++` in `mark_modified` (the GC3 `storage_revision_writes` census). A saved revision can never be above the current one.
- **mC8 is specific to the view:** on mC8 the direct-write row still passes.

## Module sha256

| Build | sha256 |
|---|---|
| B (copied after the check) | `6220d493c508026509a9f45ba9b26cc8dc75bebd1e8a6459e5eb17ce5e86556b` |
| C | `a060bd4a4284fc264fecfc1c6b7c11d6600d3c7ff59156d2b641621b94f70593` |
| tc_signal (Voice line) | `e258e7855c647ace1bb598c12523b58c31ad65cf820339a5651b58001d31c8e3` |
| mutant control and restored | `468c99a59a77fb71956482d3b567521a25791035b96642c268011ea74257e9f8` |
| mC1 | `912e394559b3a496dc89f748e0dd59943dde021fa53d0c2c16f701224ef54074` |
| mC2 | `974b28aaed491105281e02e84f213e978973f2dba3257ca8ad945a0c42fc44fe` |
| mC3 | `11161a6ece21ba61b39e70179e2478cd4cf81d5cf41a78854089bdc0279602dd` |
| mC4 | `3609fbfccfff8933f65eb3d19ab1be4501fb726537c94dc0a0a5aae5674dd80d` |
| mC5 | `d86a4318cc4d351ad9608ab323807812e0ce09ee34944f8967b516567e28232f` |
| mC6 | `b34fd4b577718e089e6bc97b8f733dc8e7a8da9e55e8f8d3cc7f410d4f2a3dac` |
| mC7 | `85fd16fa11c6b14f5297963f34f0a17f1bebe4bed8d85d0477949da223509c93` |
| mC8 | `53f6079ec6ac282cd1776a1663a631c72d80547351fa4e3d92f45d686590f675` |

- B's source map of the `761f71418` archive equals Build F's (49 files).
- `L103_TREE_MAP.json` is PASS for both B and C.

## EXPECTED_CHANGES.json and GC5 per lane

- **Registration:** 121 new IDs (sha256 `7360ebc3…`), written at 14:04:34Z, before any gated C run or suite. No existing ID is registered.
- **Expected outcomes:**
  - CPU lanes: the stand-in and import rows pass, and the 3 GPU rows are skipped.
  - GPU lane: the stand-in rows are skipped, and the GPU and import rows pass.
- **cpu99:** PASS. 121 differences, all registered, 0 unexpected.
- **cpuempty:** PASS. 121 differences, all registered, 0 unexpected.
- **For the GPU lane, the B reference is ENG9A-F1's gpu_F series**, whose module equals Build B's.
  - Tree F and tree B differ only under `artifacts/eng9a`.
  - ENG9A-F1's CPU series on tree F against this round's B series show 0 differences in 7,144 IDs per lane (`OBS_F_VS_B_*.json`, `TREE_F_VS_B.json`).

## GC9 stand-in host time (`GC9_STANDIN.json`)

- The quiet gate came out `quiet: false`: the 1-minute load was about 10 at the gate (cut-off 4), and no seat processes were found.
- 9 B/C pairs plus 9 B/B pairs, each a forward and backward over a 10,000-op chain (`mul` records 2 slots, `sigmoid` records 1).
- **Median C/B is 1.029 against a B/B null of 1.015**, at 0.05 to 0.07 s per process.
- The whole line took 134 s, including the 120 s quiet wait, so `--min 360` is kept.
- These are host times only: under the stand-in, kernels are recorded and not executed.

## Staged GPU lines

Run `python3 -B -P scripts/eng9c_gpu_line.py run <line>`, then `scripts/eng9c_gpu_verdict.py`.

| Line | `--min` | Inner timeout | Dry-run exit |
|---|---|---|---|
| `gc4_C` | 180 | 300 s | 78 |
| `gc7_values` | 180 | 300 s | 78 |
| `gc8_voice` | 180 | 470 s | 78 |
| `gc8_grapa` | 180 | 470 s | 78 |
| `gc9_cost` | 360 | 470 s | 78 |
| `gpu_C_01` to `gpu_C_05` | 480 | 500 s | 78 each |

- Every dry run had budget ≥ min (`gpu_dry/*.json`).
- `LEASE_SIDE.json`: 10 of 10 lines exit 0 with a RESULT.json.
- `HOST_PROOF_VERDICT.json` is PASS:
  - GRAPA completes on both B and C under the stand-in: 338 of 338 parameter gradients, 0 of 4 frozen operands with `.grad`, no refusal.
  - For Voice, the first unmet need is `cudaPointerGetAttributes` (in `__dlpack__`).
- `VERDICT_FIXTURES.json` is PASS (22 rows), and `NAME_CHECK.txt` is PASS (39 names).
- **L125 lease check:** `scripts/eng9c_gpu_step.py:3-5`. It runs right after `import subprocess` and before any engine import.

## Consumer notice (draft)

- **What changes for everyone:** a backward now raises `RuntimeError` when storage that an op's backward reads was written in place, through the engine or through `mark_modified()`, between that op's forward and its backward. Gradients on calls that pass are unchanged.
- **Voice:** none expected.
  - `_weight_views` makes `detach()` views of cached weights. A write to a cached weight between `wave_with_grad` and `loss_and_backward` would now raise; S0-A's survey of the code (no run) found no such write.
  - The KV-GH1 checkpoint replay records its own slots at replay time.
- **GRAPA:** none expected. The loop order is zero_grad, forward, backward, clip, step. The host proof completes the step with no refusal.
- **GRM:** none expected for the scribe's student parameters (`scribe/train.py`): the scribe runs no in-place write between forward and backward. `write_rows` paths run under `no_grad`.
- **Still uncovered:** writers that do not bump a revision (DLPack foreign writes, raw `data_ptr`, APA `packed_append` codes and scales, tc_signal `out=`). Callers must still call `mark_modified()` after them (R-S3).

## Deviations

1. **Development runs before registration.** `test_eng9c_saved_revision.py` was run against C's package during development, before `EXPECTED_CHANGES.json` was written. The registration still came before every gated C run and suite, and it lists only new IDs, taken from a collection run.
2. **Tool slips under L56(a), each re-run:**
   - The GC0 cite checker used the wrong token for `ops.cpp:923/:960`. The first cites run read 60 of 62; the second reads 62 of 62.
   - GC9's seat-process pattern matched Xorg's `-seat seat0` argument. The first receipt is in `superseded/GC9_STANDIN_r1_seat_regex.json`.
   - GC4's first verdict counted lane-99 GPU-row failures against C. That `GC4_CPU.json` was overwritten, and its logs remain as `gc4/pytest_*_{B,C}.log` without a lane suffix. The re-run uses both lanes and the B-equality rule.
3. **Tree C rebuilt once** after script edits (`superseded/TREE_C_r1.json`). The mutant kill runs used r1, whose `test_eng9c_saved_revision.py` is identical to the final file.
4. **The lease side left two empty folders**, `artifacts/eng9c/gpu/` and `artifacts/eng9c/suite/gpu_C/`. Neither blocks the lines.
5. **Dead test branch.** `test_eng9c_saved_revision.py`'s child contains an unused `dlpack_alias` row kind that no row runs. The suites already ran on this file, so I did not remove it.
6. **Import test skips two scripts.** `test_eng9c_verdict_import.py` only parses the two argv-driven S0-A probe copies; it does not import them.
7. **Seal grep hit.** The order says no test file holds a `source_sha256` seal, but grep finds `test_apa_sp3_a5.py:161`. It is a receipt-file hash (a pin plan), not a seal on `autograd.cpp` or `ops.cpp`.
8. **tc_signal build folder.** The tc_signal module for the Voice line was built in `tensor_cuda/build-eng9c/tcsig`, because R-S10 does not need `tc_signal/build-eng9c`.
9. **APA reader sets are a judgment call.** The fused backward reads all of q, k, kq, v (and `out` on the variant path) for any gradient, so each of those slots declares all three parents as readers. This refuses more than a per-gradient reading of R-S7 would. **This is for you to check.**
10. **No gpu_B series is staged.** GC6 compares against ENG9A-F1's gpu_F series; the evidence is above.

## Files written

All are under `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng9c/`, as observed in `git status --ignored`.

- **Product:** `tensor_cuda/include/tc/autograd.h`, `tensor_cuda/src/autograd.cpp`, `tensor_cuda/src/ops.cpp`.
- **Tests:** `tensor_cuda/tests/test_eng9c_saved_revision.py`, `tensor_cuda/tests/test_eng9c_verdict_import.py`.
- **Scripts:** `scripts/eng9c_{build,census,census_selfcheck,clean_export,compare,consumer,copy_b,expected,export,gates,gc9_standin,gpu_child,gpu_line,gpu_step,gpu_verdict,host_proof,host_proof_verdict,l38_census,lease_side,mutants,name_check,s0a_probe_autograd,s0a_run_probes,suite,tcsig_build}.py`. The L08 copies, with sha256 before and after and their diffs, are listed in `artifacts/eng9c/COPIED_SCRIPTS.json` and `artifacts/eng9c/copied/`.
- **Receipts, `artifacts/eng9c/`:**
  - ledger and censuses: `LEDGER.txt`, `preflight_L01.txt`, `L58_CENSUS.txt`, `L38_CENSUS.json`, `BASE_PRODUCT_SHA256.txt`;
  - gates: every receipt named in the gate table, plus `gc0/`, `gc1_gc2/` and `gc4/`;
  - builds, mutants and suites: `build/`, `mutants/`, `suite/`;
  - GPU staging: `gpu_dry/`, `GPU_LINES.json`, `LEASE_SIDE.json`, `HOST_PROOF*.json`, `VERDICT_FIXTURES.json`, `NAME_CHECK.txt`;
  - other records: `superseded/`, `LEAD_RUN_ADDED.json`, `TREE_F_VS_B.json`, `OBS_F_VS_B_*.json`, `L103_TREE_MAP.json`, `COPIED_SCRIPTS.json`.
- **Builds:** `tensor_cuda/build-eng9c/` (B, C, mut, mut_modules, tcsig): 467 MB. The receipts take 58 MB.
- **Scratch left in /tmp (nothing deleted):** `eng9c_{tmp,pkg_B,pkg_C,src_B,src_C,standin,tree_B,tree_C,tree_C.r1,mut,pt,gpu,clean_C,clean_pkg,scratch}`.

## CHANGELOG entry (tensor_cuda/CHANGELOG.md)

2026-12-21, ENG9-C (order `903961130`), commit: lead to fill.
- **ENG-SAVED-VERSION.** Each op closure that reads storage a caller can write now declares it as a saved slot at `from_op`. `from_op` gains a defaulted `SavedSlots` argument.
  - Slot kinds: `saved_input(i, …)`, `saved_output(…)`, `saved_aux(name, …)`, each with a mask of the parents whose gradient reads it.
  - A slot records its `Storage::revision` at the forward, and only when one of its reading parents is active at the forward (R-S1, R-S7).
- `backward_impl` checks every slot of a node just before that node's closure runs, inside the R-HG5 transactional `try` (R-S9). A mismatch raises `RuntimeError` with `"<op> backward: saved tensor <slot> was modified in place after the forward (revision <r0>, now <r1>)"` (R-S2).
- The slots cover 40 closures (42 `from_op` sites). Not covered: non-bumping writers (R-S3), leaf writes (R-S4), `nan_to_num` (R-S5), and `attach_vjp`/`checkpoint`, which keep their own checks (R-S6). No closure arithmetic changed.

## Prior art

- **The saved-slot revision check** follows PyTorch's `SavedVariable` (Paszke et al., 2019, NeurIPS).
  - Taken: the version recorded at save and compared at use, one counter shared by views, and per-op saved sets.
  - Ours: `Storage::revision` as the counter, slots passed as a `from_op` argument, and one check site in `backward_impl` before the closure.
  - Unverified, lead to check: "SavedVariable unpack version_counter modified by an inplace operation".
  - This citation is also at the code site, `autograd.cpp:161-164`.
- **The R-S7 reader mask** follows PyTorch's generated autograd code, which saves an input only when another input's gradient needs it. Unverified, lead to check: "autograd codegen should_compute_output SavedVariable". Code site: `autograd.cpp:214-216`.
- **Tooling:**
  - GC3 census: reaching-definitions dataflow (Aho, Sethi and Ullman, 1986), applied to the source text with regular expressions.
  - GC10 and the census self-check: mutation testing (DeMillo, Lipton and Sayward, 1978).
  - Rows: differential comparison across builds (McKeeman, 1998; unverified).
  - The LD_PRELOAD stand-in is this repository's own (ENG8).
  - GC9: interleaved A/B process timing with an A/A null, ordinary practice; no prior art known to me beyond that.
- The same citations are in `artifacts/eng9c/LEDGER.txt`.

compare artifacts/eng9c/suite/cpu99_B vs artifacts/eng9c/suite/cpu99_C PASS ids 7144 7265 differences 121 unexpected 0 collection errors equal True
compare artifacts/eng9c/suite/cpuempty_B vs artifacts/eng9c/suite/cpuempty_C PASS ids 7144 7265 differences 121 unexpected 0 collection errors equal True
