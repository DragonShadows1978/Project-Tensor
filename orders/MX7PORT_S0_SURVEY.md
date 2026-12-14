# MX7PORT S0: what it takes to bring the fast APA store (MX7-B) onto production main's decode session, as a draft plan (CPU, read-only)

**Dispatched 2026-12-14** on branch `s0-1214`, from production main `6b5c257a5` (APA-DS1DEF merged). This is a survey
round: it writes a design draft for the lead. It registers nothing, changes no product code and runs no GPU work.

## Why

The owner's APA goals: APA keeps every key, the top-scoring keys at full precision and the bulk tail quantized in
storage; APA decode runs within 1.x of flash; and (the owner's "A is fine", 12-06) consumers get APA by default only
once APA's cache is smaller than flash's. Production main now has `ApaDecodeSession` (DS1DEF, merged 12-08), an
engine-owned decode session that owns a capacity-sized K/V cache and decodes in place at 1.06 to 1.13x flash. Its
cache keeps full bf16 K and V, so it is not smaller than flash's.

The lab's fast store is the memory line:
- branch `apa-mx7b` (`7bbf02df0`) built it; branch `apa-mx7bf1` (`9c0a46d2c`) fixed review findings on top;
- design `artifacts/apa_mx7b/DESIGN_B.md` (policy B, budgeted hot set, paged pools), with the earlier
  `artifacts/apa_mx7d/DESIGN.md` and `artifacts/apa_mx7/REPORT*.md`;
- the blind review `artifacts/apa_mx7rev/REPORT.md` on branch `apa-mx7rev` (one BLOCKER, a missing barrier in
  `reduce_heads`, fixed and race-checked in F1; six MINOR and three NIT), which also holds a port census against an
  older production main;
- F1's GPU round (`artifacts/apa_mx7bf1/REPORT_R4.md` and the lead summary on `apa-mx7bf1`): speed against flash
  passed on 1.7B 8K, 1.7B 32K and 4B 24K; the determinism gate stayed RED on clock fields (a staging defect); 4B 8K
  speed was blocked by a stage-1 held-out RED;
- recorded memory (lead R6 series on `apa-mx7b`): the store saves about a third of flash's K/V bytes at 24K to 32K and
  less at 8K.

The merge base of `apa-mx7bf1` with production main is `2478a4d08` (11-14). Since then production has merged ENG3 to
ENG7, BWD, PF2, DS1 and DS1DEF. The lead needs to know what a port of the fast store onto today's main involves, what
must close in the lab first, and what bars a promotion must clear, before registering the port round.

## The task

Write `docs/MX7PORT_S0_SURVEY.md`, citing `file:line` (with branch and commit) for every fact, with:

1. **What the fast store is.** Its public API, kernels, storage layout and bytes per key (hot, cold, page tables), its
   policy B rules, and its numerics contract (what is bitwise equal to what, and what is within a tolerance). Name
   the files on `apa-mx7bf1` that are the product and which are lab harness.
2. **Lab items still open.** From the review, F1's reports and the lead summary: each MINOR and NIT with its status
   (fixed in F1, open, or ruled), the determinism gate's clock-field defect, and the 4B 8K held-out RED. Say for each
   whether it blocks a port, and what closes it.
3. **The port census.** Compare the fast store's engine files with production main at `6b5c257a5`
   (`git diff`, `git merge-tree` and `git log`, read-only): which hunks apply cleanly, which conflict, which are
   already present. In particular, how the store relates to `ApaDecodeSession` and the pitched decode entries (DS1):
   can the store be a tier the session owns, or does it need its own session? Which session contracts (capacity,
   in-place decode, refusals, out-of-memory sequence, current device) the store must meet.
4. **Bars for a promotion,** each traced to its owner: the owner's APA definition (top keys full, tail quantized in
   storage; a uniform read is not APA); within 1.x of flash per decode token on each cell class; cache bytes below
   flash's on the cells the owner's consumers use (and what the measured consumer workloads are: GRM keeps a turn
   under about 190 tokens and GRAPA uses 4,096 windows, per the lead's 11-26 investigation; say what that means for
   where the store wins); quality against SP's floor; and the engine bars every infrastructure merge clears (blind
   cross-model review, mutation suite, the existing GPU suite unchanged).
5. **A draft plan**: the rounds in order (lab closures, port, review, merged-tree check), each with its writable set,
   gates, mutants and GPU lines in brief, a cost forecast in seat hours and GPU hours, and every lead ruling needed.
   Note that the GPU is shared: GRM has a long run planned this week and pins the installed engine module.
6. **Prior art** for the store's methods (the MX design reports cite some; BLASST arXiv 2512.12087; paged K/V as in
   vLLM's PagedAttention, Kwon et al. 2023; KV quantization such as KIVI, Liu et al. 2024), with what is taken and
   what is new. Unverified items are marked "lead to check".

## Mechanism & scope

- **Measures:** nothing scientific. The deliverables are a reading of the fast store, a port census against today's
  main, the promotion bars with their sources, and a draft plan.
- **Mechanism doc:** `tensor_cuda/CHANGELOG.md` at this base (the shipped `ApaDecodeSession` contract), `docs/APA.md`;
  and `artifacts/apa_mx7b/DESIGN_B.md` on branch `apa-mx7bf1` (read with
  `git show`).
- **Exercises:** reading the lab branches and production main; read-only git (`show`, `diff`, `merge-tree`, `log`).
- **Does not cover:**
  - any port, fix or build;
  - GPU work;
  - new measurements;
  - promotion.
- **Operand census:** the fast store's engine files on `apa-mx7bf1`; production main's APA files at `6b5c257a5`.
- **Baseline isolation:** production main `6b5c257a5`; the fast store at `9c0a46d2c`.
- **Required evidence:** the survey document with cites; the port census table as JSON under `artifacts/mx7port_s0/`.
- **Forbidden configuration:**
  - edits to product code or existing files;
  - writes outside the writable list;
  - GPU;
  - git writes (no merge, checkout or worktree; `git merge-tree` writes nothing to refs);
  - deleting anything yourself.

## Where to work

**Seat:** Claude Opus 5.5, high effort (Agent tool).

YOUR WRITABLE TARGET is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x`
(branch `s0-1214`). Writes are AUTHORIZED in:
- `docs/MX7PORT_S0_SURVEY.md`;
- `artifacts/mx7port_s0/` (new);
- scratch under `/tmp/mx7ports0_*`. Point `TMPDIR` there.

**Shared worktree.** Two other survey seats work in this worktree at the same time, writing only
`docs/ENG8_S0_SURVEY.md` + `artifacts/eng8_s0/` + `tensor_cuda/build-eng8s0/`, and `docs/NARROW_S0_SURVEY.md` +
`artifacts/narrow_s0/` + `tensor_cuda/build-narrows0/`. Never write in their paths.

**Read-only:** everything else here; every other worktree and branch of this fork (the `apa-mx7*` worktrees under
`/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/` may be read directly); the production repository.

**Rules:**
- Read `/mnt/Shared/HOUSE_RULES.md`, `/mnt/ForgeRealm/Project-Tensor/AGENTS.md` and, in this worktree, `docs/APA.md`, sections 2 and 3 of
  `docs/APA_PAPER_DRAFT.md`, and `artifacts/ds1def_promotion/PROMOTION.md` (the session's merged scope) first. This order is immutable.
- No git writes (read-only git is allowed). No subagents. No background waits. Every command under 10 minutes, with
  `timeout` and `nice -n 19`.
- **GPU:** none. Do not import the engine.
- **No deletes.** Never run `rm`, `rmdir`, `unlink`, `git clean`, `find -delete` or an inline delete call. Leave and
  list.
- Never kill a process you did not start. Never walk `/`, `/mnt` or `/mnt/Shared` recursively; search inside the roots
  named here.
- **Your final message is the report.** If a document write is refused, put the full survey in the final message.
- **Prior Art Directive:** as in AGENTS.md.

## Registration checklist (order-lint)

- **L01:** the instruments are git (read-only) and python3. Record `git --version` and `python3 --version`.
- **L02:** n/a. No GPU line is staged or run.
- **L05:** n/a. No attribution claim is made.
- **L08:** n/a. No script is copied or run beyond your own readers.
- **L09:** n/a (no identity comparison is gated; clock files none).
- **L16:** the cheapest passing survey restates the lab reports. Excluded: the port census is re-taken against
  `6b5c257a5` with `git merge-tree`, and every bar names its owner and source.
- **L20:** n/a. No parameter is calibrated.
- **L21:** the fork is local, but write as if public: no personal names, home paths as `$HOME/...`.
- **L41:** n/a. No mutant runs; the draft names the assertion that kills each proposed mutant.
- **L55:** for the store's bytes per key, show one worked instance from its layout (fields and sizes) at one cell.
- **L56:** (a) a slip in running your own tools goes under Deviations: re-run and continue. (b) An exception in your
  own scripts is repaired at most 3 times, each recorded.
- **L58:** n/a. Nothing imports the engine or touches a device.
- **L65:** no deletes, as stated.
- **L67:** n/a. No line keeps receipts beyond text and JSON under `artifacts/mx7port_s0/` (well under 50 MB).
- **L81:** each figure taken from a lab receipt gives a 'source records: ...' line naming what that receipt measured
  (cell, model, metric, run) and asserts nothing beyond it.
- **L82:** the writable set is new paths only; no product code is edited.
- **L90:** the port census records each file's role (product engine, product Python, test, lab harness) with a count
  per role.
- **L99:** the recorded facts in "Why" come from the lead's register and may be stale; the seat re-reads each from the
  branch receipts first, and a difference is reported, not a STOP.
- **L109:** your helpers run as `python3 -B -P` (or `-I`); none shares a standard-library module name.
- **L114:** n/a (no job over 1 GB). L114 GPU: n/a (no GPU line).
- **L127:** Claude seat: final message is the report, lead files it at `artifacts/mx7port_s0/REPORT.md`.
- **L128:** n/a (no arm-swapping runner).
- **L164:** n/a (no RAM or disk floor; reading only).

## Done

Your final message gives:
- the path and sha256 of `docs/MX7PORT_S0_SURVEY.md`;
- the fast store in brief (API, bytes per key, numerics contract);
- the open lab items with status and whether each blocks the port;
- the port census summary (clean / conflict / present, per role);
- the promotion bars with owners and sources, and where the store wins for the measured consumer workloads;
- the draft plan with costs and the rulings needed;
- the deviations;
- every file written;
- a "Prior art" heading.
