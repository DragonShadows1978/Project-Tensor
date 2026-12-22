# ENG9C-F1: fix ENG9C-REV1's findings (APA reader sets, the forward-time reader rule rows, slot storage, a dead row)

**Dispatched 2026-12-22** on branch `eng9c`, worktree `tensor_fork_apa_wt_eng9c`, from `143c34475` (ENG9-C `5644b5df9`,
its GPU receipts `b44335e2d`, the REV1 order `5f8fc6e4d` and REV1's receipts). This is a fix round. Its GPU lines are
staged for the lead; the seat runs none.

## Why

ENG9C-REV1 (Gemini, receipts `143c34475`, `artifacts/eng9c_rev1/REPORT.md`, `findings.json`, `probes/probe_rev1.py`)
confirmed the check site, the rollback, R-S8's storage identity, the completeness of the 40 closures and the slot
lifetime, and found four defects. Real findings are fixed, never waived; all four are fixed in this one round.

- **F01 (MINOR).** `apa_selective_train` (`tensor_cuda/src/ops.cpp:1054-1055`, `:1065-1066`) gives `input 2` (`vd`)
  and `output` (`out`) the readers `{0, 1, 2}`. In O = P(Q, K, Kq) V, dV = P^T dO: per the reviewer's kernel reading
  (`kernels.cu:3822-3831`, `:4013-4053`, `:4177-4179`, `:4362`, `:4376`), `vd` and `out` feed only the row dot that
  forms dQ and dK. The variant branch (`ops.cpp:1044`) also declares `output` for variants `b` and `f_pass_a`, whose
  kernels are instantiated with `OUTPUT_DOT=false` (`kernels.cu:4110`, `:4242`) and never read `out`. Probes `P1` and `P2`
  on Build C: a write to `v` with only `v` active, and a write to `out` under variant `b` or `f_pass_a`, each raise where
  nothing stale is read. No consumer reaches either configuration.
- **F02 (MINOR).** The R-S7 rows (`tensor_cuda/tests/test_eng9c_saved_revision.py:229-240`, `:294`, `:355-364`) never
  change `requires_grad` between the forward and the backward, so a reader decision made at the backward would pass
  every row. The product decides at the forward (`autograd.cpp:217-224`; probes `P3a`, `P3b`).
- **F03 (NIT).** `from_op` appends matching slots one at a time with no reserve (`autograd.cpp:223`), and the 42 call
  sites build the slot vector before `from_op` tests whether any parent requires grad.
- **F04 (NIT).** The `dlpack_alias` handler in the test's child script (`test_eng9c_saved_revision.py:259-268`) is not
  referenced by any row list.

## Lead rulings

- **R-C1 (F01).** Each APA slot's reader set follows R-S7 from the gradient formula of each backward variant, taken from
  the kernels, not from the review. Take the census first into `artifacts/eng9c_f1/APA_READERS.json`: for every variant
  `bp_kernel_2_set_variant` accepts (and the default path), which of `qd`, `kd`, `kqd`, `vd`, `out` each kernel reads, and
  which gradient term (dQ, dK, dV) each read feeds, with file:line. The declarations then follow the census: a storage
  is declared with exactly the parents whose term reads it, and `output` is declared only on variants whose backward
  reads `out`. If the census shows a dV term reading `vd` or `out` in some variant, that variant keeps reader 2 there, and
  the report says so. Capture lists and closure bodies stay unchanged.
- **R-C2 (existing APA output row).** The existing refusal row keyed `apa_selective_train/variant` builds with variant
  `b` (`test_eng9c_saved_revision.py:147`), which R-C1 makes a non-reading variant for `out`. That row's builder moves to
  a variant that the census shows reading `out` (prefer one GRAPA uses: `f`, `g1`); its assertions stay unchanged. Every
  variant that does not read `out` gets a new control row: a write to `out` completes.
- **R-C3 (F02).** Add rows in which `requires_grad` changes after the forward: (a) `mul` with `a` active at the forward,
  `a.requires_grad = False` before the backward, a write to `b`: the backward raises with the R-S2 text; (b) `a` frozen
  at the forward, `a.requires_grad = True` before the backward, a write to `b`: the backward completes and `a.grad` stays
  `None`. If (a) or (b) cannot be built because the engine refuses the `requires_grad` change, STOP and report.
- **R-C4 (F03).** One fix: `from_op` stores the matching slots without per-element regrowth (reserve, or filter in place
  and move the vector). The call-site construction stays: the closure is built at the same sites before the same test,
  and GC9 measured the cost inside its null (median C/B 0.977 against B/B 1.026, `artifacts/eng9c/GPU_VERDICT.json`).
  No further rows for F03.
- **R-C5 (F04).** Remove the unreferenced `dlpack_alias` handler. R-S3 routes stay outside the check and need no row.
- **Stop and report** if a closure body or capture list needs a change, an existing assertion would change (other than
  R-C2's builder variant), or a Python product change is needed.

## Gates (registered here, before any after-run)

| Gate | Pass condition |
|---|---|
| GCF0 reproduce | On Build C (module sha256 `a060bd4a4284fc264fecfc1c6b7c11d6600d3c7ff59156d2b641621b94f70593`, checked first), the reviewer's `probe_rev1.py`, copied byte for byte from `artifacts/eng9c_rev1/probes/`, gives REV1's recorded outcomes: `P1` and both `P2` rows raise with the texts in `artifacts/eng9c_rev1/REPORT.md` section 4.2; `P3a` raises and `P3b` completes |
| GCF1 APA rows (CPU, stand-in) | On Build D: (a) `q`, `k`, `kq` frozen, `v` active, a write to `v`: completes, `v.grad` defined; (b) `q` active only, a write to `v`: raises with the R-S2 text for `input 2`; (c) each variant that does not read `out` per `APA_READERS.json`, all parents active, a write to `out`: completes; (d) each variant that reads `out`, `q` active, a write to `out`: raises with the R-S2 text for `output`; (e) the R-C2 row raises as before |
| GCF2 reader-rule rows (CPU, stand-in) | On Build D, R-C3's rows (a) and (b) give the outcomes ruled there; on Build C they give the same outcomes (the product already decides at the forward) |
| GCF3 census | ENG9-C's census (`scripts/eng9c_census.py`, copied to `scripts/eng9c_f1_census.py`, every changed line listed) on D's source: 0 misses; the APA reader sets equal `APA_READERS.json`; every other closure's declared slots equal C's |
| GCF4 shipped rows | Every row of `test_eng9c_saved_revision.py` and `test_eng9c_verdict_import.py`, and GC4's CPU rows, pass on D |
| GCF5 suite, CPU lanes 99 and empty | Per test ID, C against D over ENG9-C's GC5 lanes: 0 unexpected differences; the registered differences (in `artifacts/eng9c_f1/EXPECTED_CHANGES.json`, written before the first D run) are the new and R-C2-changed IDs only |
| GCF6 mutants | each killed by its named row, with the marker showing the row ran the mutated line |
| GCF7 GPU lines (staged) | dry-run to rc 78; the lead runs them (see below) |
| GCF8 write and scope audit | `git status --porcelain --ignored` lists only the writable set |

## Mutants

Each prints `ENG9CF1_MUTANT_LINE <id>` on stderr from inside the mutated branch (L41); the killing row captures it.

| Mutant | Killing assertion |
|---|---|
| mCF1 `input 2` declared with reader 2 again | GCF1(a): the backward raises |
| mCF2 `output` declared for every variant other than the default again | GCF1(c) for variant `b`: the backward raises |
| mCF3 the reader decision taken from live `requires_grad` at the backward | GCF2 row (a) or (b) |
| mC1, mC2, mC3, mC4, mC6, mC7, mC8 (ENG9-C's, re-applied to D's source because `from_op` changed) | their ENG9-C killing rows, as in `artifacts/eng9c/GC10_MUTANTS.json` |

## CPU and GPU lines

- **CPU (the seat runs them):** GCF0 to GCF6 and GCF8.
- **GPU (the seat stages, the lead runs):** start from ENG9-C's line, step and verdict scripts (`scripts/eng9c_gpu_*.py`,
  copied byte for byte to `scripts/eng9c_f1_gpu_*.py`, every changed line listed) and its `GPU_LINES.json`. Lines:
  - `gf1_values`: on D on the device, (a) `q`, `k`, `kq` frozen, `v` active: `v.grad` after a write to `v` between the
    forward and the backward equals `v.grad` from the same call with no write, bitwise; (b) each variant that does not
    read `out`, all parents active: every gradient after a write to `out` equals the no-write run's, bitwise. Operands
    nonzero and non-constant (R-F8), checked before use.
  - `gf4_D`: `test_eng9c_saved_revision.py`'s GPU rows and GC4's GPU rows on D.
  - `gf8_grapa` and `gf8_voice`: ENG9-C's `gc8_grapa` and `gc8_voice` on D, every gradient array equal to B's bitwise.
  - `gpu_D_*`: the GPU suite per test ID on D against ENG9-C's `gpu_C_*` series, 0 unexpected outside the registered IDs.
  Write them to `artifacts/eng9c_f1/GPU_LINES.json` with a verdict script the lead runs after, and dry-run each through
  `forge-gpu-run` with `FORGE_GPU_DRY_RUN=1` (rc 78). The lead coordinates the GPU block with GRM.

## Mechanism & scope

- **Measures:** whether the APA closures' saved slots name exactly the parents whose gradient term reads each storage,
  per variant; whether the reader rule is shown to be decided at the forward; and that nothing else in ENG9-C changes.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng9c/artifacts/eng9c_rev1/REPORT.md`
- **Exercises:** the two `apa_selective_train` `from_op` calls, `from_op`'s slot storage, the R-S7 rows, on Build D
  against Build C under the host-memory stand-in; staged GPU value, consumer and suite lines.
- **Does not cover:** the other 38 closures beyond GCF3's census and GCF5's suite (REV1 confirmed them); R-S3 writers;
  ENG9-A and ENG9-B; performance beyond R-C4.
- **Operand census:** every variant `bp_kernel_2_set_variant` accepts and the kernels each one launches
  (`APA_READERS.json`); every caller of `apa_selective_train` in `tensor_cuda/` and the consumer roots
  (`/mnt/ForgeRealm/Project-Voice/engine`, `/mnt/ForgeRealm/GRAPA-Native-LLM`, `/mnt/ForgeRealm/GraftRepository/core`,
  grep only), with the variant each one sets.
- **Baseline isolation:** Build C from ENG9-C (`tensor_cuda/build-eng9c/C/`), reused after the sha256 check above; Build
  B the same way (sha256 `6220d493c508026509a9f45ba9b26cc8dc75bebd1e8a6459e5eb17ce5e86556b`); Build D from a git
  archive of your tip state (product and test files only), with its module sha256; never the live worktree.
- **Required evidence:** under `artifacts/eng9c_f1/`: gate receipts GCF0 to GCF8, `APA_READERS.json`, the mutant table
  with killing rows, build records with module sha256, `EXPECTED_CHANGES.json`, `GPU_LINES.json` and the dry-run,
  host-proof and lease-side receipts.
- **Forbidden configuration:** GPU work by the seat; edits outside the writable set; a changed closure body or capture
  list; an existing assertion changed (R-C2's builder variant excepted); Python product changes; edits to ENG9-C's
  `scripts/eng9c_*.py`, `artifacts/eng9c/`, `artifacts/eng9c_rev1/` or `tensor_cuda/build-eng9c/`; git writes; deletes.

## Where to work

**Seat:** Claude Opus 5.6, high effort (Agent tool, `opus56-high`).

YOUR WRITABLE TARGET is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng9c`
(branch `eng9c`). Edits and builds are AUTHORIZED in:
- `tensor_cuda/src/ops.cpp`: the two `apa_selective_train` `from_op` slot lists only;
- `tensor_cuda/src/autograd.cpp` and `tensor_cuda/include/tc/autograd.h`: `from_op`'s slot storage only (R-C4);
- `tensor_cuda/tests/test_eng9c_saved_revision.py`: new rows, R-C2's builder variant, R-C5's removal; no existing
  assertion changes;
- new `scripts/eng9c_f1_*.py`, `artifacts/eng9c_f1/`, `tensor_cuda/build-eng9c-f1/`;
- scratch under `/mnt/ForgeRealm/tmp/eng9cf1_*` (trees, pytest basetemps, archives; point `TMPDIR` there), and under
  `/tmp/eng9cf1_*` only where a gate needs `/tmp`.

**Read-only:** everything else here, including ENG9-C's scripts, receipts and builds, REV1's receipts and
`tensor_cuda/CHANGELOG.md` (your entry goes in the final report); every other worktree; the production repository; the
consumer roots (grep only).

**Rules:**
- Read `/mnt/Shared/HOUSE_RULES.md` and `/mnt/ForgeRealm/Project-Tensor/AGENTS.md` first. This order is immutable.
- Write as if public: no personal names; home paths as `os.path.expanduser('~/…')` or `$HOME/…`; other projects' code
  cited as file:line, never copied into receipts.
- No git writes (read-only git, and `git archive` to a file under your scratch, are allowed). No subagents. No
  background waits: run builds, suites and exports synchronously. Every command under 30 minutes (builds under 60),
  with `timeout` and `nice -n 19`.
- Builds and suite runs over 1 GB run in their own scope: `systemd-run --user --scope -p MemoryMax=12G
  -p OOMPolicy=continue -p CPUWeight=50`, started only with `MemAvailable` at or above 12 GB.
- **GPU:** none. Never remove or override `CUDA_VISIBLE_DEVICES` in a child of yours; run CPU work with it set to `99`.
  Never run `compute-sanitizer`.
- **Disk:** check `df -h /mnt/ForgeRealm /mnt/ForgeRealm/tmp` before each build and each suite tree; stop below 40 GB free
  on `/mnt/ForgeRealm` or 10 GB on `/mnt/ForgeRealm/tmp`.
- **No deletes.** Never run `rm`, `rmdir`, `unlink`, `git clean`, `find -delete` or an inline delete call outside
  `/tmp` and `/mnt/ForgeRealm/tmp`. Leave and list.
- Never kill a process you did not start. Never walk `/`, `/mnt` or `/mnt/Shared` recursively.
- **Lean code:** no comment says what code does or why it is correct; docstrings one line at most. The why goes in the
  CHANGELOG entry in your final report. The Prior Art code-site citation is the one allowed comment.
- **Your final message is the report.**
- **Prior Art Directive:** as in AGENTS.md (code-site citation, report heading). R-C1 is the attention backward's
  standard form (dV = P^T dO); the reader rule follows PyTorch's saved-variable codegen as ENG9-C cited it.

## Registration checklist (order-lint)

- **L01:** nvcc 12.6, gcc, cmake and the stand-in compiler: `--version` and a no-op each; a no-op row through the
  stand-in.
- **L02:** every staged GPU line is dry-run through `forge-gpu-run` to rc 78 before the report.
- **L05:** n/a. No attribution claim.
- **L08:** the reviewer's `probe_rev1.py` copied byte for byte from `artifacts/eng9c_rev1/probes/` into
  `artifacts/eng9c_f1/probes/` (sha256 `5266d49d58ea9eee1ceae41789e5402fa7eca0ca5364645f149f31c2ce882ceb`), any edit
  listed line by line (module and stand-in paths only); ENG9-C's census, mutant, suite and GPU scripts copied the same
  way to `scripts/eng9c_f1_*`, sha256 before and after.
- **L09:** clock files none: no file is compared whole; `gf1_values` and `gf8_*` compare gradients per element on
  same-width unsigned views after dtype and shape checks; GCF5 compares per test ID outcome and message. line 57: "copied
  byte for byte" and "recorded outcomes" (the probe copy, sha256 against `artifacts/eng9c_rev1/probes/`; then each probe
  row's outcome and message fields, never whole files); line 82: "copied byte for byte" (script copies, sha256 before
  and after); lines 84, 85 and 88: "bitwise" (gradients per element on same-width unsigned views, as above).
- **L16:** the cheapest pass for F01 drops every APA slot, so nothing refuses: GCF1(b), (d) and (e) exclude it. A pass
  that fixes `vd` but leaves `output` on every non-default variant fails GCF1(c) and mCF2. A pass that copies the
  review's claim without the census is excluded by `APA_READERS.json` being required evidence and by `gf1_values`, which
  checks on the device that dV is unchanged by a write to `v`. For F02, rows that change nothing after the forward pass
  on C and D alike; mCF3 excludes them.
  L16 calibration: n/a (no new reading of a visual or experiential objective).
  L16 delivered: n/a (no gate claims a property of the delivered artifact).
- **L19:** `gf1_values` and `gf8_*` arrays are classified per R-F8 (one element: nonzero; two or more: nonzero and
  non-constant) before comparison.
- **L20:** n/a. No parameter is calibrated.
- **L25:** n/a. No row depends on thread timing.
- **L34:** Claude seat (`opus56-high`): the rows use the LD_PRELOAD runtime stand-in, which has stopped Codex seats.
- **L38:** inherited pins: the one existing row whose outcome R-C1 would change is the `apa_selective_train/variant`
  output row (variant `b`); R-C2 rules it. The seat greps `tensor_cuda/tests` and `tc_signal/tests` for
  `apa_selective_train` and `bp_kernel_2_set_variant` and lists every hit with whether D changes its outcome; any other
  test that pins a refusal D removes is a STOP. No `tensor_cuda/tests` file holds a `source_sha256` seal over
  `ops.cpp` or `autograd.cpp` (ENG9-C's L38 census).
- **L40:** pytest uses `-p no:cacheprovider`, `--basetemp` and `TMPDIR` under `/mnt/ForgeRealm/tmp/eng9cf1_*`. Do not
  run `test_terrain_render.py`.
- **L41:** markers as in the mutant table.
- **L46:** n/a. No `/tmp` confinement fix.
- **L48:** every staged GPU line is run by its dry-run gate exactly as written (same script, same argv, plain
  subprocess from the stated cwd); where the CPU host cannot finish a line, the receipt records the first unmet need, and
  the gate drives the verdict steps after the device call on constructed returns of each dtype and shape class, listed
  per step with a terminal label.
- **L55:** REV1's probes `P1`, `P2`, `P3a`, `P3b` are the instances; GCF0 re-shows them.
- **L56:** (a) a slip in running your own tools goes under Deviations: re-run into a fresh path and continue. (b) An
  exception in your own scripts is repaired at most 3 times, each recorded verbatim, none changing a registered rule. The
  STOP list (R-C3, the rulings' stop line, L175) is exhaustive.
- **L58:** CPU work runs with `CUDA_VISIBLE_DEVICES=99`; census `grep -rn "CUDA_VISIBLE_DEVICES" tensor_cuda/tensor_cuda
  tensor_cuda/tests` first (ENG9-C's `artifacts/eng9c/L58_CENSUS.txt` is the base record); guard: GCF5 lists files with a
  hit for the GPU lane; compute-sanitizer never run.
- **L64:** reads: this worktree, ENG9-C's builds and receipts, REV1's receipts, and the consumer roots (grep only), plus
  what the inherited suites read (ENG9-C's GC5 lanes ran them in this layout).
- **L65:** no deletes, as stated.
- **L67:** builds (D and up to 10 mutant builds; ENG9-C's `tensor_cuda/build-eng9c/` with C and 8 mutants is in a 2.4 GB
  worktree) and receipts stay under 4 GB; `df -h /mnt/ForgeRealm` at sealing, 2026-12-22: 97 GB free. Stop line 40 GB
  before each build.
- **L79:** CPU dry runs of staged lines stop before the lease through `FORGE_GPU_DRY_RUN=1` in the environment of the
  `forge-gpu-run` call (rc 78).
  - L79 budget: every staged line has --min 180 <= --max 540 - margin 60 (`gf1_values`, `gf4_D`, `gf8_*`) or --min 480
    <= --max 540 - margin 60 (`gpu_D_*` suite parts), and its dry-run budget 540 >= min.
  - L79 (run time): --min 180 >= each value, row and consumer line's run (basis: ENG9-C's `gc4_C`, `gc7_values` and
    `gc8_*` lines in T30, each under 120 s) and --min 480 >= each suite part's run (basis: ENG9-C's `gpu_C_*` parts);
    retry on 75 (lease not taken): only a line with no `RESULT.json` under `artifacts/eng9c_f1/gpu/<line>/`.
  - L79 (host proof): `gf1_values` and `gf8_*` steps prepared on the CPU build under the stand-in at their own shapes ->
    `artifacts/eng9c_f1/HOST_PROOF.json`.
  - L79 (lease side): every staged line run from its sealed argv with the device nodes absent (bubblewrap, as ENG9-C's
    `LEASE_SIDE.json`) -> `artifacts/eng9c_f1/LEASE_SIDE.json`.
- **L81:** source records: REV1's probe outputs (REPORT.md section 4.2) record outcome, error type, message and `.grad`
  handle existence only (kernels do not run under the stand-in), never values.
- **L82:** the writable set above; the write list in the report comes from an observed `git status --ignored`.
- **L89:** routes to the APA saved storages: the tensors themselves, views sharing their `Storage`, and the output;
  GCF1 covers each slot per variant class.
- **L90:** roles: product (the two `apa_selective_train` `from_op` calls, `from_op`), test (the new and R-C2 rows), and
  consumer callers from the operand census (grep only, unchanged), counted per role in the report.
- **L99:** cites are from REV1 at `5644b5df9`; GCF0 re-locates them at `143c34475`.
- **L103:** native libraries: Build C's module (sha256 above) and Build D's module rebuilt after the native edits from a
  git archive of the tip, each with a full-tree sha256 map of `tensor_cuda/src`, `tensor_cuda/include` and
  `tensor_cuda/tensor_cuda` against its commit in its build record; every staged line refuses, before the lease, a module
  whose sha256 differs from the registered one; gate to library map: GCF0 C; GCF1 to GCF5 and GCF8 D (GCF2 also C);
  GCF6 each mutant's own module; staged lines B, C and D as named.
- **L109:** helpers run as `python3 -B -P`; none shares a standard-library module name.
- **L114:** builds and suites in their own scope (Claude seat); GPU lines through `forge-gpu-run` only, run by the lead.
- **L117:** trained operands per consumer: GRAPA trains `q`, `k`, `v` through `apa_selective_train`
  (`grapa/attention.py:71`, all active); Voice and GRM's `core` do not call it (REV1's census). No operand's gradient is
  refused or omitted here.
- **L118:** consumers of the changed declarations: the existing APA refusal rows (R-C2), GC5's and GC6's expectation
  tables (GCF5 and `gpu_D_*`), `gc8_grapa` (`gf8_grapa`), and ENG9-C's census (GCF3).
- **L119:** blocking = a named producing path through a public entry, shown by a probe or a row; a case shown only by
  an edited input no code of ours writes is hardening, fixed once and lead-verified; the confirm review covers this
  round's diff (`143c34475..<F1 tip> -- tensor_cuda/src tensor_cuda/include tensor_cuda/tests`) and REV1's findings only.
- **L125:** each staged line's step script runs `forge-gpu-lease-check --require-held` as its first statement, before it
  imports the engine or any CUDA library and before it touches `CUDA_VISIBLE_DEVICES`, and refuses on a non-zero exit;
  the report cites that file:line per script.
- **L126:** n/a (no live run writes the roots the suites read).
- **L127:** Claude seat: the final message is the report; the lead files it at `artifacts/eng9c_f1/REPORT.md`.
- **L128:** n/a (no arm-swapping runner).
- **L162:** oracle Build C's observed outcome (GCF0) and rulings R-C1 to R-C3 (D) for the reviewer's probes; adaptations
  module and stand-in paths only, each listed (cases, expected strings and assertions never change); refusal order:
  `check_saved` before the closure, as ENG9-C.
  L162 copied: scripts read `artifacts/eng9c_rev1/probes/probe_rev1.py` (the lead read its recorded outputs in REV1's
  report; the seat runs it once on C at GCF0) -> records; degenerate expected outputs none (on D the GCF1 and GCF2 rows
  judge, not the probe).
- **L163:** scripts the seat writes or edits print paths via absolute `str(path)` (never `Path.relative_to(ROOT)`);
  static root guard: none in Project-Tensor; the L189 clean-export run companion -> seat.
- **L164:** floors guard each build and suite tree (jobs over 1 GB); on a miss wait 20 min in 60-second steps, then
  STOP and report.
- **L175:** proceed rule present (Registration checklist, L175): lead-run cases are the staged GPU lines; a finding that
  only moves a case, companion or suite to the lead is recorded with its id and a static witness in
  `artifacts/eng9c_f1/LEAD_RUN_ADDED.json` and the seat continues; it stops only for a CPU gate FAIL, a build that still
  fails after 3 repairs, a needed closure-body, capture-list or Python product change, an existing assertion change
  beyond R-C2, an inherited pin per L38, R-C3's unbuildable row, or a disk floor.
- **L189:** clean-export run `artifacts/eng9c_f1/GCF5_CLEAN_EXPORT.json` (to be written: the changed test file run from a
  git archive of D as well as in the worktree); inputs: tracked `tensor_cuda/tests/support/eng8h_fakert.c` / built the D
  module / skip-when-absent as ENG9-C's test file, any new one listed by file:line.
- **L191:** fixture run `artifacts/eng9c_f1/VERDICT_FIXTURES.json` (row shapes pass, fail, missing receipt, wrong module
  sha256; hand-made rows in the recorded format, approved only in that receipt); name check
  `artifacts/eng9c_f1/NAME_CHECK.txt` (every script and path named in `GPU_LINES.json` exists in D's export); import test
  `tensor_cuda/tests/test_eng9c_verdict_import.py::test_import` covers `scripts/eng9c_*.py`, so the new
  `scripts/eng9c_f1_*.py` import with `-B -P` there.
- **L196:** trees, basetemps and archives go on `/mnt/ForgeRealm/tmp/eng9cf1_*` (FR-TMP), at most two trees and two
  basetemps at once (ENG9-C's GC5 lanes used one of each per lane); FR-TMP had 22 GB free at sealing (`df -h`,
  2026-12-22), stop line 10 GB. The seat clears its own FR-TMP and `/tmp` copies after the step that uses them.
- **All other lessons:** as answered in `orders/ENG9C_SAVED_REVISION_CHECK.md`.

## Done

Your final message gives:
- what changed (file:line) and each gate's verdict with its receipt path;
- `APA_READERS.json` in summary (per variant: storages read, by which term) and the declarations that follow from it;
- the mutant table with killing rows and markers;
- module sha256 of B, C, D and each mutant build;
- `EXPECTED_CHANGES.json` and the GCF5 result per lane;
- the staged GPU lines and their dry-run exits;
- a consumer notice addition (GRAPA: which of its variants change which declarations), if any;
- deviations;
- every file written;
- the CHANGELOG entry;
- a "Prior art" heading.
