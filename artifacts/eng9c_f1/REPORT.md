# ENG9C-F1 report: ENG9C-REV1's four findings fixed

**Verdict: every CPU gate (GCF0 to GCF6, GCF8) passes.** The 9 GPU lines (GCF7) are staged and every dry run exits 78; they wait for the lead.
- No GPU work was done and there were no git writes.
- The only deletes were this seat's own scratch under `/mnt/ForgeRealm/tmp/eng9cf1_*`.
- No stop condition was hit: no closure body, capture list or Python product file changed, no existing assertion changed, and both R-C3 rows could be built.
- **Read before running the GPU lines:** `forge-gpu-run --status` said `halted`, window end `2026-12-25T05:00:00+00:00`, at 10:55Z today.

Worktree: `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng9c`. Receipts are under its `artifacts/eng9c_f1/` unless a path says otherwise.

## What changed

**`tensor_cuda/src/ops.cpp`** (sha256 `e15ccfa7…`): the two `apa_selective_train` slot lists only.
- `:1055-1059`, variant path (R-C1): `input 2` has readers `{0, 1}`. `output` has readers `{0, 1}` and is left out for variants `b` and `f_pass_a`. A variant added later would declare `output` by default, which is the safe side.
- `:1070`, default path: `input 2` has readers `{0, 1}`.
- `:1054` is the prior-art citation, the only comment added.

**`tensor_cuda/src/autograd.cpp`** (sha256 `8fa32492…`)
- `:220` (R-C4): `v->saved.reserve(saved.size());` before the recording loop. `autograd.h` is unchanged.

**`tensor_cuda/tests/test_eng9c_saved_revision.py`** (sha256 `2a78924f…`)
- `:148` (R-C2): the `apa_selective_train/variant` builder moves from `b` to `f`; its assertions are unchanged.
- `:99-110`: `b_apa` takes the active set, and uses bfloat16 for `g1` and `g2`, whose kernels require it.
- `:408` (R-C3): 2 rows that change `requires_grad` after the forward.
- `:422` and `:431`: 14 APA rows that must complete and 24 that must refuse (GCF1).
- The unreferenced `dlpack_alias` handler is gone (R-C5).

## Gates

| Gate | Verdict | Receipt |
|---|---|---|
| GCF0 reproduce on C | **PASS** | `GCF0.json` |
| GCF1 APA rows | **PASS** | `GCF1_GCF2_GCF4.json` |
| GCF2 reader-rule rows | **PASS** on D and on C | `GCF1_GCF2_GCF4.json` |
| GCF3 census | **PASS** | `GCF3_CENSUS.json`, `APA_READERS.json` |
| GCF4 shipped rows | **PASS** | `GCF1_GCF2_GCF4.json`, `GCF4_SHIPPED.json` |
| GCF5 suite, both CPU lanes | **PASS** | `GCF5_COMPARE_cpu99.json`, `GCF5_COMPARE_cpuempty.json`, `GCF5_CLEAN_EXPORT.json` |
| GCF6 mutants | **PASS**, 10 of 10 killed | `GCF6_MUTANTS.json` |
| GCF7 GPU lines | staged, 9 of 9 dry runs exit 78 | `GPU_LINES.json`, `gpu_dry/` |
| GCF8 write audit | **PASS**: 167 rows, 67 there before this seat, 0 new outside the writable set | `GCF8_WRITE_AUDIT.json`, `GIT_STATUS_IGNORED.txt` |

**GCF0.** The module and probe sha256 match the registered values, and the probe has no edits. All 11 probe rows, not only the 5 gated ones, equal REV1's recorded outcomes and messages.
- L99 re-location at `143c34475`: all 17 cites were found, but 7 lie outside the cited lines:

| Cited | Actual |
|---|---|
| `ops.cpp:1044` | `:1045` |
| `kernels.cu:4110` | `:4109` |
| `kernels.cu:4177-4179` | `:4174` |
| `kernels.cu:4362` | `:4372` |
| `kernels.cu:4376` | `:4385` |
| test `:229-240` | `:204` |
| test `:259-268` | `:238` |

**GCF1** (rows per case, all pass):
- (a) `v` only active, write to `v`, completes: 7 variants.
- (b) `q` only active, write to `v`, raises: 7 variants.
- (c) all active, write to `out`, completes: `a`, `b`, `f_pass_a`.
- (d) `q` only active, write to `out`, raises: `d`, `f`, `g1`, `g2`.
- (e) the R-C2 row raises as before.
- Rows I added:
  - `v` only active, write to `out` on the 4 reading variants, completes (4).
  - `k` only active, write to `v` (3) or `out` (1), raises.
  - `v` only active, write to `q`, `k` or `kq`, raises (9). These exclude a fix that drops reader 2 from every slot.
- On Build C exactly 13 of the new rows fail, as expected.

**GCF2.** Active then frozen raises the ruled text, and both gradients stay `None`. Frozen then active completes with `a.grad` `None` and `b.grad` defined.

**GCF3.** 0 misses and 0 extra slots on D.
- The declared APA readers equal `APA_READERS.json` for all 7 variants.
- The other 70 `from_op` calls declare the same slots as C, and closure text is unchanged apart from slot lists.
- The census reports a miss on each of 4 planted sources (mC3, mC4, mCF1, mCF2).

**GCF4.** The two test files give 158 passed and 3 GPU rows skipped on D. In 8 shipped groups across both lanes, every ID gives the same outcome on D as on C.

## APA_READERS.json in summary

I took the census before any product edit, with a taint pass over the kernel source, and checked it against my own reading. The pass reports all 4 planted defects that make dV read `vd` or `out`.

| Variant | Kernels | `qd`, `kd`, `kqd` feed | `vd` feeds | `out` feeds |
|---|---|---|---|---|
| `a` | `apa_selective_bwd_kernel` | dQ, dK, dV | dQ, dK | not read |
| `b` | `bk1` (OUTPUT_DOT false) | dQ, dK, dV | dQ, dK | not read |
| `d` | `bk1` (OUTPUT_DOT true) | dQ, dK, dV | dQ, dK | dQ, dK |
| `f` | `bk1` (OUTPUT_DOT true), `bk2_kv` | dQ, dK, dV | dQ, dK | dQ, dK |
| `f_pass_a` | `bk1` (OUTPUT_DOT false), `bk2_kv` | dQ, dK, dV | dQ, dK | not read |
| `g1`, `g2` | `bk3::backward`, query and key halves | dQ, dK, dV | dQ, dK | dQ, dK |

- **No variant's dV reads `vd` or `out`**, so reader 2 is kept nowhere on those two slots.
- Resulting declarations: `input 0`, `input 1` and `aux kq` ←{0,1,2}; `input 2` ←{0,1}; `output` ←{0,1} on `d`, `f`, `g1`, `g2` only.
- `bp_kernel_2_set_variant` refuses variant `c` (`ops.cpp:28`), so it is not in the table.
- **Assumption in the pass:** in `bk3::backward`, storing into the shared `scratch` array overwrites every column read next. The reason is in the JSON. `gf1_values` checks the result on the device.

**Callers** (`OPERAND_CENSUS.json`):
- The Voice engine and GRM `core` have 0 hits.
- GRAPA product code calls the op at `grapa/attention.py:71`, and switches variants at `grapa/fwd_precision.py:410,417` (`g1` and `g2` map to `f`, `:105`).
- L38: no inherited test pins a refusal D removes.

## Mutants

Every kill has its marker, `ENG9CF1_MUTANT_LINE <id>`, in the killing row. The restored build equals the control.

| Mutant | Killing row (`test_eng9c_saved_revision.py`) | What the row saw |
|---|---|---|
| mCF1 | `…no_active_gradient_reads_completes[apa-a-v_active-input_2]` | raised, `input 2` text |
| mCF2 | `…no_active_gradient_reads_completes[apa-b-qkv_active-output]` | raised, `output` text |
| mCF3 | `…leaves_the_checked_slots[rs7_change-a_active_then_frozen]` | completed; the paired row also fails |
| mC1, mC2, mC3 | `…refuses_with_the_ruled_text[refuse-mul-input_1-scale]` | completed |
| mC4 | `…refuses_with_the_ruled_text[refuse-exp-output-scale]` | completed |
| mC6 | `…window_complete[undefined_grad_node]` | raised |
| mC7 | `…decided_at_the_forward[rs7-a_frozen-input_1]` | raised |
| mC8 | `…refuses_with_the_ruled_text[refuse-mul-input_1-scale-detach]` | completed; the direct-write row passes |

mC5 was not re-applied, because the order's table leaves it out (equivalent).

## Module sha256

| Build | sha256 |
|---|---|
| B | `6220d493c508026509a9f45ba9b26cc8dc75bebd1e8a6459e5eb17ce5e86556b` |
| C | `a060bd4a4284fc264fecfc1c6b7c11d6600d3c7ff59156d2b641621b94f70593` |
| **D** | `712f7e11f87329f09abd3372d8d93e95a9c95dc3c09e37d8799d7e417062ac15` |
| mutant control and restored | `8508b9cf8c6950754da6292269102e5a6514f8921d92ec9de5c57844ceb30d2c` |
| mCF1 | `7f3b488c4b408a6a9d1791af6a8dcab6a53f496eda50382fcdb6dff7e966ce3d` |
| mCF2 | `16631b454e350fa2e5bd1bf3d55e709b574b63ccef7f23529abb62d5e3db8cb4` |
| mCF3 | `919aac026ce66e3d05eb2cc762e4928e148956d26c8c57b2299a602ef18230cb` |
| mC1 | `a17611e8c2e654e6a87f8b77da99fc55ba80732b356c4a21b810d4c0e6e21a7d` |
| mC2 | `8c7696a048fbb914f189ff6b91e8830cbb1b6b141fd771c7e6b6e2352c8cc297` |
| mC3 | `a79ebcf38662e1467f3b703b234bf638e6f249fe93bb4b1ba8a2a972e86d18dc` |
| mC4 | `f59b56179485fe4c741030673979c9cb63cea53ea01fc918c962d2470ef21da6` |
| mC6 | `d3983a738b672cb2d350d05cef7d7479d8073087bbd293f2c7881bf104fa4d88` |
| mC7 | `d2dca3b0ab4022d67ad5ead1ab3c8d0873b4dfd353e638d365581e3bc02e1bf1` |
| mC8 | `7f7a9dfac402ae2545b19d02c15fb807c282bbca931d2a0a02b91fc34945b8e3` |

`L103_TREE_MAP.json` is PASS for B, C and D: 49 source files each, 0 differences.

## EXPECTED_CHANGES.json and GCF5

- Registered at 11:10:23Z, before the first Build D run (sha256 `82294c7f…`): 40 new IDs, plus 5 R-C2-changed IDs whose outcome stays the same.
- Both arms were run this session, C and D on each lane.

| Lane | C IDs | D IDs | Differences | Unexpected | Shared failures compared by message |
|---|---|---|---|---|---|
| cpu99 | 7,265 | 7,305 | 40, all registered | **0** | 2,451, 0 differ |
| cpuempty | 7,265 | 7,305 | 40, all registered | **0** | 2,247, 0 differ |

- L189 clean export: 4 runs, 158 passed and 3 skipped each, 0 differences.

## Staged GPU lines

Run `python3 -B -P scripts/eng9c_f1_gpu_line.py run <line>` for each, then `python3 -B -P scripts/eng9c_f1_gpu_verdict.py`.

| Line | `--min` | Inner timeout | Dry-run exit |
|---|---|---|---|
| `gf1_values` | 180 | 300 s | 78 |
| `gf4_D` | 180 | 300 s | 78 |
| `gf8_voice`, `gf8_grapa` | 180 | 470 s | 78 each |
| `gpu_D_01` to `gpu_D_05` | 480 | 500 s | 78 each |

- **`gf1_values` gates 26 cells on D.** Every variant is gated with one query row per head, so each key gets one contribution. Six-row cells are gated for `f`, `f_pass_a`, `g1` and `g2`.
- **Six-row cells on `a`, `b` and `d` are recorded only.** Those kernels sum dK and dV with `atomicAdd`, so their bits depend on block order.
- **I added a 60-cell control on Build B**, which has no check. A write to each APA storage may change only the gradients the census lists, and a write to `v` must visibly change dQ.
- `LEASE_SIDE.json`: 9 of 9 exit 0 with a `RESULT.json`.
- `HOST_PROOF_VERDICT.json`: PASS. Voice's first unmet need is `cudaPointerGetAttributes`, on B and D alike.
- `VERDICT_FIXTURES.json`: PASS, 23 rows. `NAME_CHECK.txt`: PASS, 41 names.
- L125 lease check: `scripts/eng9c_f1_gpu_step.py:3-5`.

## Consumer notice addition (GRAPA)

- **All variants:** a write to `v` between the forward and the backward no longer refuses when only `v` was active at the forward.
- **`g1`, `g2`, `f`, `d`:** a write to the output still refuses when `q` or `k` was active, and completes when only `v` was.
- **`b`, `f_pass_a`:** a write to the output now completes. The default `a` never declared it.
- GRAPA trains `q`, `k` and `v` together under `g1`, `f` or `a`, so nothing changes for its training. Voice and GRM do not call the op.

## Deviations

1. **L56(a) slips:**
   - The first development run of the rows errored on every row because the basetemp's parent folder was missing; it was re-run.
   - One caller-census label was written before I had read the test; I read it and corrected the label.
2. **L56(b), two repairs to `eng9c_f1_apa_readers.py` before its receipt was written.** It first over-reported dV for `g1` and `g2` (the scratch store was joined with old values). It also skipped identifiers after `:` in a ternary, which a planted defect caught.
3. **The compare script gained the failure-message rule and its normaliser**, and the normaliser was adjusted after `EXPECTED_CHANGES.json` was written but before any D suite. I calibrated it on ENG9-C and ENG9A-F1 recorded series, with 0 false differences. It also applies to the GPU suite, so that check is stricter than ENG9-C's GC6.
4. **Tree D was rebuilt once after the suites**, because `eng9c_f1_clean_export.py` had to be split into shorter steps. The two tree receipts differ in that file only (`superseded/TREE_D_r1.json`).
5. **Mutants ran only their named rows and paired rows**, not the whole file as ENG9-C did. The control passes every named row.
6. **For the lead's commit screen:** 8 suite part files contain the home path, from inherited test failures. They, the 4 junit files over 3 MB and the logs are listed with sha256 in `HOLD_BACK_CANDIDATES.tsv`.

## Files written

- **Product:** `tensor_cuda/src/ops.cpp`, `tensor_cuda/src/autograd.cpp`.
- **Test:** `tensor_cuda/tests/test_eng9c_saved_revision.py`.
- **Scripts:**
  - `scripts/eng9c_f1_{build,census,clean_export,compare,consumer,expected,export,gates,gpu_child,gpu_line,gpu_step,gpu_verdict,host_proof,host_proof_verdict,lease_side,mutants,name_check,suite}.py`, copied from ENG9-C. Every changed line is in `COPIED_SCRIPTS.json` and `copied/`.
  - New: `scripts/eng9c_f1_apa_readers.py`, `scripts/eng9c_f1_callers.py`.
- **Receipts (57 MB), besides those named above:** `LEDGER.txt`, `preflight_L01.txt`, `L58_CENSUS.txt`, `LEAD_RUN_ADDED.json`, `HOST_PROOF.json`, `probes/`, `build/`, `mutants/`, `suite/`, `gcf1_gcf2_gcf4/`, `gcf4/`. `gpu/` and `suite/gpu_D/` are empty folders the lease-side run left; they do not block the lines.
- **Builds (513 MB):** `tensor_cuda/build-eng9c-f1/{D,mut,mut_modules}`.
- **Scratch left (about 1.7 GB):** `/mnt/ForgeRealm/tmp/eng9cf1_{gpu,mut,pt,src_D,standin,tmp,tree_B,tree_D}`. The line preflight rebuilds a missing tree. At the end `/mnt/ForgeRealm` had 66 GB free.

## CHANGELOG entry (tensor_cuda/CHANGELOG.md)

2026-12-22, ENG9C-F1 (order `5581ef35a`), commit: lead to fill.
- `apa_selective_train`'s saved slots name only the parents whose gradient term reads each storage, per backward variant (R-C1, from ENG9C-REV1 F01). `input 2` (`v`) and `output` are read by dQ and dK only. `output` is declared on variants `d`, `f`, `g1` and `g2`, and no longer on `b` and `f_pass_a`. Writes that refused on ENG9-C and now complete: `v` or the output with only `v` active, and the output under `b` or `f_pass_a`.
- `from_op` reserves its slot vector before recording (R-C4, F03).
- Tests: rows per APA variant and active set; rows that change `requires_grad` after the forward (R-C3, F02); the variant refusal row builds with `f` (R-C2); an unreferenced row handler removed (R-C5, F04).
- No closure body, capture list, signature or Python file changed.

## Prior art

- **R-C1.** dV = PᵀdO is the standard attention backward (Dao et al., FlashAttention, 2022, which the kernels already cite for the output-dot identity). Taken: the formula. Ours: the per-variant reader sets for the mixed-score APA kernels. Cited at `ops.cpp:1054`. Unverified, lead to check: "FlashAttention backward Di sum dO O 2022".
- **The reader rule** is unchanged from ENG9-C: PyTorch's generated code saves an input only when another input's gradient needs it. Unverified, lead to check: "autograd codegen should_compute_output SavedVariable".
- **R-C4.** Reserving a vector before appending is ordinary practice; no prior art known to me beyond that.
- **The APA census:** taint propagation (Denning and Denning, 1977) and reaching definitions (Aho, Sethi and Ullman, 1986), applied to C++ text. Both unverified, lead to check.
- **`gf1_values`' Build B control:** changing one input at a time as a dependence test. Unverified, lead to check: "noninterference testing perturb input".
- **Mutants and planted defects:** DeMillo, Lipton and Sayward, 1978. **Rows compared across builds:** McKeeman, 1998, unverified.

compare artifacts/eng9c_f1/suite/cpu99_C vs artifacts/eng9c_f1/suite/cpu99_D PASS ids 7265 7305 differences 40 unexpected 0 messages 2451 differing 0 collection errors equal True
compare artifacts/eng9c_f1/suite/cpuempty_C vs artifacts/eng9c_f1/suite/cpuempty_D PASS ids 7265 7305 differences 40 unexpected 0 messages 2247 differing 0 collection errors equal True