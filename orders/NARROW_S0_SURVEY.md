# NARROW S0: census of integer narrowings left in the engine after ENG6, and a draft fix round (CPU, read-mostly)

**Dispatched 2026-12-14** on branch `s0-1214`, from production main `6b5c257a5`. This is a survey round: it writes a
census and a design draft for the lead. It registers nothing, changes no product code and runs no GPU work.

## Why

ENG6 (merged) made TensorCUDA refuse operands whose extents would overflow the integer types the engine computes with.
Its F2 seat took a narrowing census (`artifacts/eng6/NARROW_CENSUS_F2.json` on branch `eng6`, 375 sites, scanner
`scripts/eng6_narrowscan.py`: explicit casts in host code plus GCC `-Wconversion` on the host translation of every
`.cu` and `.cpp`) and fixed the sites inside its F01 definition. Three residual classes were left outside that
definition and recorded as ENG-NARROW-RESIDUALS:
- 78 kernel or library arguments narrowed from extents;
- `Tensor.sort` narrowing a last extent above `INT_MAX` to topk's `k`;
- 63 implicit narrowings in included `.cuh` headers.

Since then ENG7, DS1 and DS1DEF added engine code (`gemm_apa`, pitched decode, `ApaDecodeSession`), so the census is
stale. The lead needs a fresh census at this base, each residual classified as a real defect or harmless, and a fix
round design.

## The task

Write `docs/NARROW_S0_SURVEY.md`, citing `file:line` at `6b5c257a5` for every fact, with:

1. **The census, re-taken.** Copy ENG6's scanner and census scripts byte for byte from branch `eng6`
   (`git show eng6:scripts/eng6_narrowscan.py` and `eng6:scripts/eng6_narrow_census.py`, read-only git) into
   `artifacts/narrow_s0/`, with sha256 and every changed literal listed. Run them on this base, headers included this
   time. Write `artifacts/narrow_s0/NARROW_CENSUS.json` with every site: file:line, the expression, source and target
   types, and a class.
2. **Classes.** Use ENG6-F2's classes where they apply (read `artifacts/eng6/REPORT_F2.md` and `REPORT_F3.md` on
   branch `eng6`) and add:
   - `defect_reachable`: a public entry accepts an operand whose extent makes this narrowing change its value (name the
     entry and the smallest such extent, and whether ENG6's refusals already stop it before this line);
   - `guarded_upstream`: an ENG6 refusal or another check stops every such operand first (cite it);
   - `harmless`: the value is bounded by construction (cite the bound);
   - `unclassified`: you could not decide (say what is missing).
   Give the count per class, and per file. Compare with ENG6-F2's 375 sites: which are gone, which are new (name the
   round that added them, from `git log -L` or blame, read-only).
3. **The three recorded residuals.** For each of the 78 kernel or library arguments, the `Tensor.sort` case and the 63
   header sites: present at this base or not, and its class.
4. **Producing paths.** For each `defect_reachable` site, the smallest operand that reaches it, whether that operand
   fits in this machine's 12 GB GPU (so a GPU witness is possible) or only in a CPU model of the arithmetic, and
   whether any consumer (`/mnt/ForgeRealm/Project-Voice/engine`, `/mnt/ForgeRealm/GRAPA-Native-LLM`,
   `/mnt/ForgeRealm/GraftRepositoryMemory`, grep only) passes extents near it.
5. **A draft order** for an implementing round: fix rule per class (refuse at entry, widen the type, or clamp with a
   check), witnesses (CPU arithmetic models where the operand cannot fit; GPU lines where it can), mutants with the
   assertion that kills each, a cost forecast, and a registration checklist the lead can finish. Mark every choice
   that needs a lead ruling.
6. **Prior art:** CERT C INT31-C, GCC `-Wconversion`, and anything else you use, with what is taken and what is new.
   Unverified items are marked "lead to check".

A CPU build is needed for the host translation; build out of tree under `tensor_cuda/build-narrows0/`. Never build into
the package directory `tensor_cuda/tensor_cuda/`.

## Mechanism & scope

- **Measures:** nothing scientific. The deliverables are a fresh narrowing census with classes, producing paths, and a
  draft order.
- **Mechanism doc:** `tensor_cuda/CHANGELOG.md` at this base (ENG6's shipped operand contract), and ENG6-F2's census
  recipe in `artifacts/eng6/REPORT_F2.md` on branch `eng6` (read with `git show`).
- **Exercises:** ENG6's scanner on this base; GCC `-Wconversion` on the host translation; static reading of engine
  sources and consumers.
- **Does not cover:**
  - any fix;
  - GPU work;
  - the other open engine defects (a parallel seat surveys them in `ENG8_S0_BACKLOG_SURVEY.md`);
  - promotion.
- **Operand census:** every narrowing site the scanner reports at this base, plus the three recorded residual classes.
- **Baseline isolation:** production main `6b5c257a5` as checked out here; ENG6-F2's census is the comparison.
- **Required evidence:** the census JSON, the scanner logs, the survey document with `file:line` cites.
- **Forbidden configuration:**
  - edits to product code or existing tests;
  - writes outside the writable list;
  - GPU;
  - git writes;
  - deleting anything yourself.

## Where to work

**Seat:** Claude Opus 5.5, high effort (Agent tool).

YOUR WRITABLE TARGET is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x`
(branch `s0-1214`). Writes are AUTHORIZED in:
- `docs/NARROW_S0_SURVEY.md`;
- `artifacts/narrow_s0/` (new);
- `tensor_cuda/build-narrows0/` (new);
- scratch under `/tmp/narrows0_*`. Point `TMPDIR` there.

**Shared worktree.** Two other survey seats work in this worktree at the same time, writing only
`docs/ENG8_S0_SURVEY.md` + `artifacts/eng8_s0/` + `tensor_cuda/build-eng8s0/`, and `docs/MX7PORT_S0_SURVEY.md` +
`artifacts/mx7port_s0/`. Never write, move or build in their paths.

**Read-only:** everything else here; every other worktree and branch; the production repository; the consumer roots
(grep only).

**Rules:**
- Read `/mnt/Shared/HOUSE_RULES.md` and `/mnt/ForgeRealm/Project-Tensor/AGENTS.md` first. This order is immutable.
- No git writes (read-only git is allowed). No subagents. No background waits. Every command under 30 minutes (builds
  under 60), with `timeout` and `nice -n 19`.
- Builds run in their own scope: `systemd-run --user --scope -p MemoryMax=12G -p OOMPolicy=continue -p CPUWeight=50`.
- **GPU:** none. Never remove or override `CUDA_VISIBLE_DEVICES` in a child of yours. Never run `compute-sanitizer`.
- **No deletes.** Never run `rm`, `rmdir`, `unlink`, `git clean`, `find -delete` or an inline delete call. Leave and
  list.
- Never kill a process you did not start. Never walk `/`, `/mnt` or `/mnt/Shared` recursively; search inside the roots
  named here.
- **Your final message is the report.** If a document write is refused, put the full survey in the final message.
- **Prior Art Directive:** as in AGENTS.md.

## Registration checklist (order-lint)

- **L01:** the instruments are python3, gcc (for `-Wconversion`), nvcc (for the host translation) and cmake. Run each
  with `--version` before use and record it.
- **L02:** n/a. No GPU line is staged or run. The draft order says how each proposed GPU line will be smoked.
- **L05:** n/a. No attribution claim is made.
- **L08:** ENG6's scripts are copied byte for byte into `artifacts/narrow_s0/`, every changed literal listed with
  sha256 before and after; default output paths redirected there.
- **L09:** n/a (no identity comparison is gated; clock files none).
- **L16:** the cheapest passing survey re-labels ENG6-F2's rows without re-scanning. Excluded: the census is re-run at
  this base with headers included, and the diff against ENG6-F2 names gone and new sites.
- **L20:** n/a. No parameter is calibrated.
- **L21:** the fork is local, but write as if public: no personal names, home paths as `$HOME/...`.
- **L41:** n/a. No mutant runs. The draft names, for each proposed mutant, the assertion that kills it and how a
  later round shows the killing test executes the mutated line.
- **L55:** for one site per class, show the expression, the operand extent that reaches it, and the value before and
  after the narrowing (computed in Python integers).
- **L56:** (a) a slip in running your own tools goes under Deviations: re-run and continue. (b) An exception in your
  own scripts is repaired at most 3 times, each recorded.
- **L58:** n/a. No probe imports the engine; the scan reads source and compiler diagnostics only.
- **L65:** no deletes, as stated.
- **L67:** the only large write is one build tree (ENG5's whole build tree with arms and mutants was 989 MB).
  `df -B1 /mnt/ForgeRealm` at sealing, 2026-12-14 15:25: 45,598,973,952 free. Stop line 35 GB before the build.
- **L81:** every comparison with ENG6-F2 gives a 'source records: ...' line naming what its census row captured
  (expression, types, class), and asserts nothing beyond it.
- **L82:** the writable set is new paths only; no product code is edited.
- **L90:** the census records each site's role (product engine source, test, harness, header) with a count per role;
  only product and header sites are classified for the fix round.
- **L99:** the residual counts above (78, 1, 63) are as recorded by ENG6-F2 at its tree; the seat re-takes them first,
  and a difference is reported, not a STOP.
- **L109:** your helpers run as `python3 -B -P` (or `-I`); none shares a standard-library module name.
- **L114:** big jobs (the build) run in the seat's own `systemd-run --user --scope -p MemoryMax=12G` (Claude seat);
  L114 GPU: n/a (no GPU line).
- **L127:** Claude seat: final message is the report, lead files it at `artifacts/narrow_s0/REPORT.md`.
- **L128:** n/a (no arm-swapping runner).
- **L164:** floors guard the build (a job over 1 GB); on miss: wait 20 min in 60-second steps, then STOP the build
  (report the census from the explicit-cast scan alone). Static reading is not gated.

## Done

Your final message gives:
- the path and sha256 of `docs/NARROW_S0_SURVEY.md` and `artifacts/narrow_s0/NARROW_CENSUS.json`;
- the count per class and per file, and the diff against ENG6-F2 (gone / new);
- the three recorded residuals' status;
- every `defect_reachable` site with its smallest operand and witness kind;
- the draft order in brief, with the cost forecast;
- the deviations;
- every file written;
- a "Prior art" heading.
