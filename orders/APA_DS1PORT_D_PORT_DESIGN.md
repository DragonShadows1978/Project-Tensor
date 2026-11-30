# APA-DS1PORT-D: map DS1's K/V row pitch onto production main and draft the port round's registration (Codex; read, trial-apply and compile only)

Follows: none in this directory (it follows APA-DS1 and its fix rounds A1 to A7, review chain closed by DS1-REV3 at
`60f5815d7` on branch `apa-2p`)
ID reuse: none

YOUR WRITABLE TARGET is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1port`
(branch `apa-ds1port`, from production main `7a21f68e`, at the commit carrying this order). Writes are AUTHORIZED,
limited to:
- `artifacts/apa_ds1port/` (new): the census, the design, the draft registration and the report;
- new `scripts/apa_ds1port_*.py`;
- `logs/apa_ds1port_*`;
- scratch under `/tmp/ds1port_*`, including an exported tree and a trial build there. Point `TMPDIR` at it.

**Read-only:**
- every product file in this worktree (this round edits no product code);
- `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_apa2p` (DS1, its fix rounds, its
  reviews and receipts under `artifacts/apa_ds1*/`, `artifacts/apa_2p/` and `artifacts/apa_ab1/`);
- `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_apa2pprod` (P1-S3's port of the
  packed path toward production);
- the production repository `/mnt/ForgeRealm/Project-Tensor`;
- the consumer roots `/mnt/ForgeRealm/Project-Voice/engine`, `/mnt/ForgeRealm/GRAPA-Native-LLM` and
  `/mnt/ForgeRealm/GraftRepository` (grep only, for callers).

Never walk `/`, `/mnt` or `/mnt/Shared` recursively; search inside these roots by path, and never enter
`/mnt/Shared/ForgeRealm_Link`.

## Why

The owner asked on 2026-11-02 for APA decode speed, with the target "within 1.x of flash". In the lab, AB-1 measured
packed SP decode at 1.99× flash's time per token at 32K on Qwen3-1.7B. 31.7 ms of SP's 39.7 ms summed attention time
was a contiguous K/V prefix copy made every step. DS1 gave the packed decode entries a K/V head-row pitch, so decode
reads the cache in place. On GPU it measured:
- 0 prefix bytes copied in every cell;
- SP at 1.08 to 1.16× flash per token on every cell;
- logits bitwise equal to AB-1 in 25 of 25 records.

Three reviews (REV1 to REV3) and fix rounds A6, A7 and A7b closed with no open finding.

Production main has the packed path (P1, PF2) but not DS1. Main still copies the prefix every step. DS1's base split
from main's history at `fd32b6dc5` (2026-09-28). Since then main has taken P1, PF2, ENG3 to ENG5-S and BWD.

This round maps DS1 onto main and drafts the port round's registration. It changes no product code.

## Lead rulings (binding)

1. **The port carries DS1 only.** That is DS1's product diff with A1 to A7b: `git diff aaa9b4ea 60f5815d7` over
   `tensor_cuda/src`, `tensor_cuda/include`, `tensor_cuda/tensor_cuda` and `tensor_cuda/CMakeLists.txt` (11 files,
   +381/−110). MEM1's lossless 12-bit tier is not ported: APA memory work continues in the MX7 line. Lab harness
   scripts (`scripts/apa_ab1_arms.py`, `scripts/apa_ds1_*`) are not product. The draft says which of them the port
   round copies as test or measurement tools.
2. **Default behaviour on main is unchanged** for every caller that passes no pitch. DS1's compact-default identity
   is the model for this.
3. **Main's newer contracts win** where they meet DS1's code:
   - ENG5's host-operand guard and status checks;
   - ENG3's host paths;
   - P1-S3's per-device ticket ownership under a single-stream contract (DS1-REV1 F03);
   - PF2's non-finite decode clause;
   - BWD's operand checks.
   Where DS1's code and one of these cannot both hold, record both sides in the design. Do not resolve it; the lead
   rules.

## Work

- **W1, hunk map** (`artifacts/apa_ds1port/HUNK_MAP.json`). For every hunk of the product diff, give:
  - DS1's file:line, and the code it meets on main at `7a21f68e` (file:line, read with
    `git -C /mnt/ForgeRealm/Project-Tensor show 7a21f68e:<path>`);
  - a class: `applies` (the context is identical on main), `conflicts` (main changed the context; say how),
    `present` (main already has it), or `obsolete` (main removed the code it touches);
  - for `conflicts`, the commit on main that changed the context (`git log` on main, read-only).
- **W2, contract meeting points** (`artifacts/apa_ds1port/CONTRACTS.md`). For each of ruling 3's contracts that DS1's
  code meets:
  - where the two meet;
  - whether both hold as written;
  - if not, the two sides, with file:line on both.
  Check DS1's in-place cache contract (capacity buffers, `valid_rows`) against P1-S3's ticket ownership in
  particular.
- **W3, callers** (`artifacts/apa_ds1port/CALLERS.json`). List every caller of each entry the port changes:
  - in-repo product callers on main (C++ and Python);
  - main's existing tests;
  - consumer sites (grep only).
  For each, give file:line, the call shape, and whether it keeps working unchanged under ruling 2.
- **W4, trial apply and compile.**
  - Export main's tree with `git -C <this worktree> archive 7a21f68e` into `/tmp/ds1port_tree/`.
  - Apply DS1's product diff with `patch -p1`, first with `--dry-run`, working only inside `/tmp/ds1port_tree/`, and
    record each hunk's result. Do not resolve conflicts by hand.
  - Compile the exported tree as it stands. If it applies cleanly, also compile the patched tree, under
    `/tmp/ds1port_build/` (compile only, no GPU), and record the exits.
  - Never run `git apply`, `git am`, `git merge`, `git merge-tree --write-tree` or any other git command that writes
    to a repository.
- **W5, draft registration** (`artifacts/apa_ds1port/REGISTRATION_DRAFT.md`). It drafts the port round, for the lead
  to seal. It names:
  - the writable set;
  - the conflict resolutions it proposes (from W1 and W2), each marked as needing the lead's ruling where ruling 3
    applies;
  - **gates**, at least these:
    - compact-default identity on main: Build B (main) against Build P (main plus the port), bitwise, for callers
      passing no pitch;
    - DS1's identity cases with distinct capacities, and the five stride mutants (DS1-REV1 F01, as A6 built them);
    - the `valid_rows` refusal and its callers (A6, A7);
    - DS1's logit records on main, bitwise equal between Build P's pitched decode and Build B's compact decode on the
      same inputs;
    - zero prefix bytes copied per step;
    - speed: whole-model decode ms per token, SP against flash on DS1's cells, under the owner's bar (the upper
      one-sided 95 % bound under 2.0×), with ≤ 1.10× reported;
    - ENG5's host guard and status checks unchanged;
    - production's test suite per ID, Build B against Build P;
  - the staged GPU lines, each in the house form (below), with expected exits;
  - its own registration checklist answers (order-lint lessons), in draft.
- **W6, report** (`artifacts/apa_ds1port/REPORT.md`): W1's counts per class, W2's meeting points with any conflict
  between contracts, W3's counts, W4's exits, and W5's gate list.

## Mechanism & scope

- **Measures:** how DS1's reviewed change meets production main, hunk by hunk and contract by contract, and what the
  port round must register.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_apa2p/orders/APA_DS1_KV_PITCH.md`,
  with `artifacts/apa_2p/SURVEY.md` (S4) and `artifacts/apa_ds1_rev1/LEAD_DISPOSITION.md` in the same worktree.
- **Exercises:** the product diff; main's code at `7a21f68e`; the trial apply and compile in `/tmp`; the callers.
- **Does not cover:**
  - any edit to product code in a repository;
  - MEM1;
  - GPU runs;
  - the port round itself;
  - promotion.
- **Operand census:** every hunk of DS1's product diff; every entry it changes and its callers; ruling 3's contracts.
- **Baseline isolation:** main `7a21f68e` is the target and DS1 `60f5815d7` is the source; nothing else is merged.
- **Required evidence:** `HUNK_MAP.json`; `CONTRACTS.md`; `CALLERS.json`; the trial apply and compile logs with exits;
  `REGISTRATION_DRAFT.md`; `REPORT.md`.
- **Forbidden configuration:**
  - edits outside the writable set;
  - git writes of any kind (including object writes);
  - GPU use;
  - deletes.

## Seat and rules

Codex gpt-6.2-sol, xhigh effort.

**Rules:** read `/mnt/Shared/HOUSE_RULES.md` and `/mnt/ForgeRealm/Project-Tensor/AGENTS.md` first. This order is
immutable.
- No git writes, no subagents, no background waits. Every command runs under a `timeout` (a build under 60 minutes,
  anything else under 30).
- **No deletes:** never `rm`, `rmdir`, `unlink`, `git clean`, `find -delete` or an inline delete call. Leave and list.
  `/tmp` scratch may be left in place.
- **No GPU:** every command runs with `CUDA_VISIBLE_DEVICES` empty. Never call `forge-gpu-run` except with
  `FORGE_GPU_DRY_RUN=1`. Never run `compute-sanitizer`.
- **Builds:** at most `-j4` under `nice -n 19`, under an `RLIMIT_AS` of at most 8,000,000,000 bytes, started only with
  at least 12 GB MemAvailable. Never start a systemd scope.
- Stop below 40 GB free on `/mnt/ForgeRealm`.
- **Wall:** 5 hours. Your final message is the report; also write `artifacts/apa_ds1port/REPORT.md`.
- **Prior art:** follow `AGENTS.md`. Known: row pitch for strided tensors (NumPy strides, cuBLAS leading dimensions);
  paged and in-place KV caches (vLLM, Kwon et al. 2023). Write "no prior art known to me" where none applies.
- The remote is public: no personal names, no raw quotes, home paths as `$HOME/...`.

**Staged-line form for the draft** (W5): `forge-gpu-run --min <seconds, at most 480> --max 540 --label ds1port-<line>
-- timeout <≤500>s ...`. Each step script runs `forge-gpu-lease-check --require-held` before any engine or CUDA import
and refuses on a non-zero exit. Each line writes under its own new directory and refuses to start if it exists.

## Registration checklist (order-lint)

- **L01:** the instruments are git (read-only), patch, python3, cmake and nvcc (compile only). Run each with
  `--version` first and record the outputs in `artifacts/apa_ds1port/INSTRUMENTS.log`.
- **L02:** n/a (no GPU lane runs in this round; the draft names each staged line's smoke as its dry run).
- **L03:** n/a (no share is gated).
- **L09:** n/a (no identity gate runs here; the draft states its compare rules).
- **L10:** n/a (no identity gate runs here).
- **L16:** the cheapest passing design would list files, not hunks, and call every conflict "applies with care".
  Excluded: W1 classifies every hunk against main's lines with the commit that changed them, and W4's trial apply
  records each hunk's mechanical result.
- **L17:** n/a (no visual or experiential output).
- **L21:** `*.json` is git-ignored here; the lead force-adds the receipts after screening. This order is the
  registration, tracked under `orders/`.
- **L31:** n/a (no arm tests an alternative to an owner requirement; the draft keeps the owner's speed bar).
- **L35:** if a question cannot be answered as written, say why and answer what can be.
- **L38:** n/a (no test is edited).
- **L41:** n/a (no mutants run; the draft carries DS1's five stride mutants).
- **L45:** n/a (no GPU line runs).
- **L56:** (a) tool slips go under Deviations: re-run and continue; (b) at most 3 repairs of your own scripts.
- **L58:** every command runs with `CUDA_VISIBLE_DEVICES` empty.
- **L59:** the start record is the `SHIM-RUN` line of `logs/apa_ds1port_r1.log`.
- **L64:** reads are this worktree, the two named worktrees, production (read-only git) and the consumer roots (grep).
- **L65:** no deletes, in the leave-and-list form.
- **L67:** the exported tree and trial build stay under `/tmp/ds1port_*`, about 2 GB. Free space at sealing: 107 GB on
  `/mnt/ForgeRealm`. `/tmp` is on the root disk; check `df /tmp` before the build and stop below 20 GB there.
- **L79:** `FORGE_GPU_DRY_RUN=1` returns 78 without a device check; the draft says each staged line uses it once.
- **L82:** n/a (no product file is writable).
- **L99:** the lead's readings before sealing:
  - `git diff --shortstat aaa9b4ea 60f5815d7` over the product paths gave 11 files, +381/−110;
  - `git merge-base aaa9b4ea 7a21f68e` gave `fd32b6dc5` (2026-09-28);
  - main's `tensor_cuda/src/apa_spo/` has 17 files, including all eight DS1 touches there.
  Re-run these first and record any difference.
- **L109:** helpers run as `python3 -B -P`; none shares a standard-library module name.
- **L114:** big jobs rlimit 8,000,000,000 bytes (the trial build), started with at least 12 GB MemAvailable; none needs
  systemd in the seat.
- **L117:** n/a (no gradient).
- **L118:** the consumers of the changed entries are W3's census (product callers, tests, consumer sites).
- **L125:** n/a (no GPU line is staged to run in this round; the draft requires `--require-held` in each step script).
- **L128:** n/a (no arm-swapping runner).

## Done

Your final message gives, verbatim:
- W1's counts per class, with every `conflicts` hunk listed;
- W2's meeting points, with any case where two contracts cannot both hold;
- W3's counts and any caller that would break;
- W4's apply and compile exits;
- the draft's gate list;
- the deviations;
- every file written.
