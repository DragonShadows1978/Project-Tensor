# ENG7-PX Amendment 5: fix the G2 sparse line's host-side digest fault, prove every A4 line kind's post-GPU host code on the host, and stage the G2 sparse line alone (Codex; no GPU; harness only)

Amends: `orders/ENG7_PX_CAUSAL_FIXES.md` (`24ff6e6cc`) and Amendments 1 to 4 (`423ec3b5f`, `cd9b1b66c`, `40bf6d192`,
`ba73f656b`). They stand except where this amendment replaces them. This file is registered before the round resumes
and is immutable.

YOUR WRITABLE TARGET is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng7px`,
limited in this round to `artifacts/eng7/r4/a5/` (new) and scratch `/tmp/eng7_scratch/a5/`. Edits and dry runs there
are AUTHORIZED. **Every file under `artifacts/eng7/r4/a4/` stays byte-identical:** its pins are in use by the lead's
running G4 suite lines. No product edit, no rebuild, no GPU.

## Why

The lead ran A4's 54 staged lines (A4 seat commit `28ec3acba`, lead L160 `f830d5826`). W1 to W3, every GW and mixed line,
the dense G2 line, M05R and all cost lines gave their registered readings. The G2 sparse line
(`eng7-a4-G2-gemm_bfloat16`) failed twice, on a harness fault after the GPU work. Its receipt is the lead's log
`eng7-a4-G2-gemm_bfloat16.rerun1.log`; the folder of the first attempt is kept as
`device/lines/eng7-a4-G2-gemm_bfloat16.lead_rerun1`:
- `paired.py:53` stores `selected[0].any(axis=-1).T`, a transposed view, then `paired.py:55` calls
  `witnesses.digest` (`witnesses.py:20-21`), which does `memoryview(a).cast("B")`;
- NumPy refuses the cast for a view that is not C-contiguous: "TypeError: memoryview: casts are restricted to
  C-contiguous views". The Build B sample stops after saving size 37's arrays.

H1 (A4's host proof) covered operand preparation up to the first GPU call, so host code after the GPU call never ran
before the device line. ENG7 A3's mixed-line fault was host code around the GPU call too.

## Amendment A5

- **A5.1, the fix.** Make every array the G2 sample digests or saves C-contiguous at the point it is formed, so the
  saved bytes and the digest describe the same layout. Put the fix in new copies under `artifacts/eng7/r4/a5/` (the
  entry script and the modules it changes), each with its sha256 and a diff against its A4 original. The sample's
  cases, sizes, census checks and the G2 bar stay as registered in A4.
- **A5.2, census.** List every `digest(` call and every `save` of an array produced after a GPU call in the A4
  harness (file:line), with each array's layout at that point. Fix in the A5 copies any other array that can reach the
  cast without being C-contiguous, and list each one.
- **A5.3, host proof of the post-GPU host code (gate H2).** For every A4 line kind (gw, mixed, g2_sparse, g2_dense,
  suite, cost, w1_engine, w1_kernel, w2, w3), run the host code that follows the GPU call on stand-in outputs on the CPU:
  saves, digests, the bar and comparison functions, receipt writes.
  - Each stand-in has the registered shape, dtype and memory layout of the real output. For G2 sparse that includes
    the transposed selection mask, and the bar function `below_cap` must run on two such samples.
  - Receipt `artifacts/eng7/r4/a5/HOST_POSTGPU_A5.json`: one row per kind, each with the stop observed and its result.
    The A4 code must fail the G2 sparse row as the device did, and the A5 code must pass it.
- **A5.4, stage.** Stage the G2 sparse line alone under the new ID `eng7-a5-G2-gemm_bfloat16`, with its own pins file
  for the A5 harness and its prerequisites as in A4. Dry-run it once to exit 78. Its registered reading stays
  `BELOW_CAP_BAR` (the A4 G2 bar).

## Gates

- **H2:** every row of `HOST_POSTGPU_A5.json` passes as A5.3 says, including the A4 code failing the G2 sparse row.
- **A5 diff:** `artifacts/eng7/r4/a4/` and the product are byte-identical to `f830d5826`. The A5 copies differ from their
  A4 originals only by A5.1 and A5.2's fixes.
- **Stage:** the one line staged and dry-run to exit 78.
- **G6:** writes only in this round's writable set; no GPU; no git writes; nothing deleted.

**Registered acceptance:** your part passes when H2, the A5 diff check, the stage and G6 pass. The round is accepted
when the lead's G2 sparse line gives `BELOW_CAP_BAR` (the A4 bar holds).

## Mechanism & scope

- **Measures:** whether the G2 sparse line's host code after the GPU call runs as staged, and whether every A4 line
  kind's post-GPU host code runs on the registered output layouts.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng7px/orders/ENG7_PX_A4_REFINE_PLACEMENT.md`
- **Exercises:** `paired.py`, `witnesses.py` and the entry script (as A5 copies), H2's stand-ins, and the staged line.
- **Does not cover:** product behaviour (unchanged); the G4 suites (the lead re-runs them in parts); every other A4 line
  (already run); promotion.
- **Operand census:** every `digest(` call and every post-GPU `save` in the A4 harness (file:line), per A5.2.
- **Baseline isolation:** as the order: Build B is ENG6 at `be1ef7b55`; the A4 builds are reused unchanged.
- **Required evidence:** the A5 copies with sha256 and diffs, the census, `HOST_POSTGPU_A5.json`, the pins file, the
  staged line with its dry-run exit, and the report.
- **Forbidden configuration:** any edit under `artifacts/eng7/r4/a4/`; any product edit or rebuild; a change to the
  G2 cases, sizes, census checks or bar; a stand-in with a layout other than the real output's.

## Registration checklist (order-lint)

- **L16:** the cheapest pass would wrap the one digest call. Excluded: A5.2's census covers every digest and save, and
  H2 runs every line kind's post-GPU host code on the real layouts.
- **L17:** n/a (no visual or experiential output).
- **L56:** the repair allowance is 2 for this amendment.
- **L59:** the registration is this amendment's commit; the start record is the `SHIM-RUN` line of `logs/eng7_r6.log`.
- **L67:** no build; `/tmp` 20 GB stop.
- **L74:** filter risk none (a layout fix in a receipt helper and host replays of post-processing).
- **L76:** the lead writes nothing in the writable set while you run, and runs nothing that reads the A5 files.
- **L79 host proof:** A5.3's H2 covers the host code after the GPU call for every line kind; the A4 H1 still covers the
  code before it. No test module skips at collection here (no pytest line is staged). Multi-device or large lines:
  none (1 GPU, 12 GiB).
- **L114:** big jobs seat launched in a MemoryMax=14G scope; none needs systemd in the seat.
- **L118:** only `eng7-a5-G2-gemm_bfloat16` is staged; no other line reads the A5 files.
- **L160:** new files listed by the seat (git status --porcelain -uall); the lead re-runs H2 on git archive of the lead's
  commit.
- **L162:** oracle as A4; adaptation: the layout of the digested arrays only.
- **All other lessons:** as answered in the order and Amendments 1 to 4, unchanged.

## Rules

As the order. NO git writes. NO subagents. No background waits. No deletes (`/tmp` is exempt). No GPU. RED honesty.
Lean code: the CHANGELOG entry goes in your final message. Prior Art Directive applies. **Wall:** 90 minutes.

## Done

Your final message: the A5.1 fix with file:line and diffs, the A5.2 census, H2's table with every row's stop, the A5
diff check, the staged line with its dry-run exit, deviations, prior art and the CHANGELOG entry.
