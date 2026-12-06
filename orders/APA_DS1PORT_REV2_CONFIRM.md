# APA-DS1PORT-REV2: confirm review (Claude) of DS1's product changes after REV1 and of the merge onto production main

Follows: APA-DS1PORT-REV1 (blind Claude Opus review of `7a21f68e4..ad69c50db`, receipts `cf8f7bdaf` on branch
`ds1portrev`: 0 product defects; DS1PR-F01 to F07), DS1 port amendment A6 (`83d5d21a6`), DS1 r14 (`6bc3efc72`) and
DS1PORT-M1 round 2 (receipts `3676dba58`, lead L160 `6e7341b18`). Promotion tree: `49f53e558`. Base: production main
`2ae7d04ff`.
ID reuse: none

YOUR WRITABLE TARGET is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1merge/artifacts/ds1portrev2/` (new) and scratch under
`/tmp/ds1portrev2_scratch/`. Writes there are AUTHORIZED. Point `TMPDIR` at the scratch.

**Read-only:** every other file in this worktree, every other worktree, the production repository (read and `git -C`
reads only), and the consumer roots `/mnt/ForgeRealm/Project-Voice/engine`, `/mnt/ForgeRealm/GRAPA-Native-LLM` and
`/mnt/ForgeRealm/GraftRepository` (grep only).
**Searching:** never walk `/`, `/mnt` or `/mnt/Shared` recursively. Search inside this worktree or a named root by path.

## Preflight

- creates: /tmp/ds1portrev2_scratch/

## What this is

A confirm review, so it covers only what changed after REV1 (the review-loop rule: confirm = the prior diff only).

- **Diff A (DS1's product change after REV1):** `git diff ad69c50db 6bc3efc72 -- tensor_cuda/src tensor_cuda/include
  tensor_cuda/tensor_cuda tensor_cuda/CMakeLists.txt` (4 files, +37/−52). This is A6.2 (non-packed stubs for
  `apa_eb3_pitched` and `apa_eb4_pitched`) and A6.3 (the DS1-era no-rows overload of `packed_append_pitched` dropped).
- **Diff B (the merge):** DS1's change as it lands on production main: `git diff 2ae7d04ff 49f53e558 --` the same paths
  (7 files, +422/−56), against DS1's change on its own base: `git diff 7a21f68e4 6bc3efc72 --` the same paths. Git
  auto-merged `tensor_cuda/src/bindings.cpp` and `tensor_cuda/tensor_cuda/__init__.py`; the other five files equal
  DS1's. Main's engine diff since DS1's base is `git diff 7a21f68e4 2ae7d04ff --` the same paths.

Read the whole of each changed function, not only the hunks.

**The specification:** the rulings of `orders/APA_DS1PORT_I1_IMPLEMENT.md` and its amendments, A6 in
`orders/APA_DS1PORT_I1_A6_REVIEW_FINDINGS.md`, and REV1's findings (`git show ds1portrev:artifacts/ds1portrev/findings.json`
and `git show ds1portrev:artifacts/ds1portrev/REPORT.md`).

**It is blind to the author's account.** Do not read `artifacts/apa_ds1port_impl/REPORT.md`,
`artifacts/apa_ds1port_impl/LEDGER.md`, `artifacts/ds1merge/REPORT.md`, `artifacts/ds1merge/r2/REPORT.md`, any
`LEDGER.md` under `artifacts/ds1merge/`, `logs/`, or commit message bodies. Receipt JSON and TSV files are data and may
be read.

## Questions

1. **A6.2 and A6.3 as ruled.** Are the stubs and the overload removal implemented as A6 states? Cite the code. List
   every caller of the dropped overload in this worktree's `tensor_cuda/`, `tc_signal/`, `tests/` and `scripts/`, and
   in the three consumer roots (grep, file:line), and say whether any still calls it.
2. **No new defect in Diff A.** Under the finding rule below, does Diff A introduce a defect? Can any call that passes
   no pitch now give a different result, refusal or side effect than before Diff A?
3. **The merge keeps DS1's meaning.** For each DS1 hunk of `bindings.cpp` and `__init__.py` in Diff B, does it do on
   main's code what it did on DS1's base? Check the names, helpers, argument conversions, registration and export
   lists it relies on, and anything main changed near it. Main's storage-lifecycle hunks (`tensor_cuda/src/kernels.cu`,
   the `note_storage_free_failure` handler and the checked frees in `Storage::~Storage`) lie on DS1's path. Can a DS1
   compact or pitched call now reach that handler in a way that changes its result, refusal or side effect?
4. **Production test coverage.** Which of DS1's new or changed entries (the pitched EB3/EB4 runs, the pitched prepare,
   pack and append, the stubs) does a test under `tensor_cuda/tests`, `tc_signal/tests` or `tests` in `49f53e558` call?
   List each entry with the calling test (file:line) or "none". This is a census. A missing test is hardening under the
   finding rule, not a blocking finding.

## Method

- **Reading first.** Every answer cites file:line in `49f53e558` (or in `6bc3efc72` for Diff A).
- **CPU probes are allowed,** with `CUDA_VISIBLE_DEVICES` empty, under `artifacts/ds1portrev2/probes/`. Built modules
  you may import read-only: `tensor_cuda/build-ds1merge/products/packed/` and `.../nonpacked/` (round 1's after
  builds of `4917185ca`, whose engine and test paths equal `49f53e558`). Do not build.
- **GPU witnesses are staged, not run.** At most two lines in `artifacts/ds1portrev2/GPU_LINES.json`, in the form
  `forge-gpu-run --min <≤480> --max 540 --label ds1portrev2-<id> -- timeout <≤500>s ...`. The step checks
  `forge-gpu-lease-check --require-held` before any engine import, writes under its own new folder, and refuses an
  existing one. Dry-run each once with `FORGE_GPU_DRY_RUN=1 FORGE_GPU_RUN_LOG=/tmp/ds1portrev2_scratch/forge.log`
  (exit 78).
- **No GPU of any kind for you.** Never run `compute-sanitizer`.
- **A finding** has an ID (`DS1PR2-Fnn`), a severity (BLOCKER, MAJOR, MINOR or NIT), file:line, the governing ruling,
  the argument, the witness, and a suggested fix.
- **Finding rule:** blocking = a named code path that gives a wrong result, reads or writes outside an allocation,
  ignores a status and then returns a result, refuses an input production serves correctly (other than a listed
  intended change), or lets an earlier row depend on later inputs. Anything else is hardening, raised once.
- Write `artifacts/ds1portrev2/findings.json` early and keep it current.

## Mechanism & scope

- **Measures:** whether DS1's product changes after REV1, and DS1's change as merged onto production main, are correct
  under their rulings with no new defect.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1merge/orders/APA_DS1PORT_I1_A6_REVIEW_FINDINGS.md`
- **Exercises:** Diff A and Diff B, each changed function, main's storage-lifecycle hunks on DS1's path, and the test
  files of `49f53e558` as data.
- **Does not cover:** what REV1 covered and Diff A did not change; code neither diff touches; the SASS layout
  difference DS1PORT-M1 found (a separate GPU re-measurement); GPU runs; promotion.
- **Operand census:** every function either diff touches and its callers (grep); every caller of the dropped overload.
- **Baseline isolation:** Diff A against `ad69c50db` (REV1's reviewed tree); Diff B against `2ae7d04ff` and DS1's base
  `7a21f68e4`.
- **Required evidence:** `findings.json`, probes with commands and outputs, any staged GPU line with its dry-run exit,
  `INSTRUMENTS.log`, and the final message.
- **Forbidden configuration:** reading the excluded accounts; edits outside the target; any GPU use; any build; git
  writes; deleting anything.

## Machine rules

At most one CPU-busy process at a time at `nice -n 19`. A job over 1 GB runs in its own scope:
`systemd-run --user --scope --quiet -p MemoryMax=12G -p OOMPolicy=continue -p CPUWeight=50 --unit=ds1portrev2-<job>
<command>`, started only with `MemAvailable` at or above 12 GB. Every command under a `timeout` (30 minutes).
**Ceiling:** 2 hours.

## Registration checklist (order-lint)

- **L01:** git (read-only), python3, pytest and `forge-gpu-run` (dry run only), with versions in
  `artifacts/ds1portrev2/INSTRUMENTS.log`.
- **L03:** n/a. No share is gated.
- **L09:** n/a (no identity gate).
- **L16:** the cheapest passing review would read the hunks and say "correct". Excluded: every question needs file:line
  citations, question 1 needs a caller census, question 3 needs each DS1 hunk checked against main's code, and the
  finding rule names concrete failure kinds.
- **L17:** n/a (no visual or experiential output).
- **L21:** `*.json` is git-ignored; the lead force-adds receipts after screening. Public remote: no personal names, no
  raw quotes, home paths as `$HOME/...`.
- **L31:** n/a.
- **L34:** a Claude model reviews code a Codex seat wrote: cross-model.
- **L58:** probes run with `CUDA_VISIBLE_DEVICES` empty.
- **L59:** the registration is this order's commit; the start record is the Agent dispatch time in the lead's ledger.
- **L64:** reads are this worktree, the `ds1portrev` branch by `git show`, the production repository and the three
  consumer roots.
- **L74:** filter risk off Codex (Claude seat).
- **L76:** the lead writes nothing in the writable set while the seat runs.
- **L114:** Claude seat; jobs over 1 GB in their own `MemoryMax=12G` scope (machine rules).
- **L119:** the finding rule above; hardening goes to the register.
- **L125:** any staged step script checks the lease before importing the engine.
- **L127:** Claude seat: the final message is the report; the lead files it verbatim as
  `artifacts/ds1portrev2/REPORT.md`. Do not write `REPORT.md` yourself.
- **L160:** n/a (a code review; no gate judges a commit).
- **L56:** a slip in running your own tools is recorded under Deviations and re-run into a fresh path; there is no
  registered gate here, so no repair allowance is needed; the only STOP is the ceiling.
- **L79 / L48 / L103:** any staged witness line has `--min` ≤ 480 ≤ `--max` 540 − margin 30, names the module it
  imports (path and sha256) and refuses another; the lead runs it as written only after its own host check.
- **L90:** roles: each caller-census row is classed product, test, harness/script or consumer; treatment: report-only.
- **L164:** floors guard probe jobs over 1 GB; on miss: wait in 60-second steps up to 30 minutes, then STOP.
- **L07, L14, L81, L107:** n/a (no form gate, no gain gate, no derived expectation, no change list).

## Rules

Read `/mnt/Shared/HOUSE_RULES.md` and `/mnt/ForgeRealm/Project-Tensor/AGENTS.md` first. NO git writes. NO subagents. No
background waits. No deletes (`/tmp` is exempt). Never walk `/` or `/mnt` recursively. Never kill a process you did not
start. No browser tools. RED honesty. The Prior Art Directive applies to any fix you suggest. This order is immutable.

## Done

Your final message: each question's answer with citations, the findings table matching `findings.json`, the caller
census, the test-coverage census, probes with commands and verbatim outputs, any staged GPU line with its dry-run exit,
and the instrument versions.
