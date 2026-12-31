# ORDER ENG-GDNC-M0-F2: ENG-GDNC-M0-F1 resumed, with the closed-file rule scoped to what the seat reads

Serves GRM's ranked list **line 8, "arm A: tuning on our engine"**. ENG-GDNC-M0-F1's work (`orders/ENG_GDNC_M0_F1.md`)
taken up where it stopped (`artifacts/gdnc_m0_f1/REPORT.md`, commit `864076a2d`), for ENG-GDNC-M0 (receipts
`artifacts/gdnc_m0/` at `6305dc4a0`). CPU only; no engine change, no card.

## Why

- **ENG-GDNC-M0-F1 stopped under L56** after 337 s. The seat's name screen found that the closed-file pattern also
  lists the packages' `tokenizer.json` and `vocab.json`. They are vocabulary data in which the word occurs as a
  token, and GRM's loader must read them (`scripts/pkg1/package.py:22-25,107-108,160-166`,
  `scripts/ldr2/lean_loader.py:38,103-109`). Three frozen S1 outcome files also matched. That is a lead
  registration fault: the rule is about what a Codex seat reads into its own context, not about data its programs
  read. R5 scopes it. F1's partial edits to six `scripts/gdnc_m0_*.py` files are committed at `864076a2d`
  unverified; this round starts from them.
- **ENG-GDNC-M0** staged its five card lines but is RED on three checks (`artifacts/gdnc_m0/REPORT.md`):
  1. **L79, line L5 (4B):** its host estimate is 156.879 s, against a `--min` of 120 s and an inner timeout of 110 s
     (`HOST_PROOF.json`). On the card, the 4B line could be killed by its own timeout.
  2. **S1:** `tensor_cuda/tests/test_gdnc_reference.py::test_g1`, the ENG-GDNC-D1 design test in E's tree, was not in
     `EXPECTED_CHANGES.json`. No baseline outcome changed (0 of 7,699). This round changes no engine file, so S1 is not
     re-run; the lead records the disposition.
  3. **K9:** `artifacts/gdnc_d1_f1/G1.json` was ignored and untracked at launch. It is ENG-GDNC-D1-F1's 8.5 MB
     receipt, held out of commits by the lead's 3 MB rule; its sha256 is in that round's committed `SHA256SUMS`. The
     order's exception list missed it: a lead registration fault, fixed here.
- **Lead finding on probe B.** The seat found that the full-attention block defaults to the APA blend
  (`core/qwen35_tc.py:394-406` in GRM's archive at `293a0c0a`). The port picks its route by the block's
  `attention_mode`: `"apa_selective"` takes `_cublas_blend_attention`, and any other value takes the dense
  `F.scaled_dot_product_attention` (`:406-410`). ENG-GDNC-M0 compares the full block with the dense formula
  (Rblock0 + D0 + Mask) whatever route runs. That comparison is wrong for the default route.

## The work (lead rulings)

- **R1, time limits from the estimates.** For every line L1 to L5, recompute the L79 estimate the ENG-GDNC-M0 way:
  3 x the CPU-side time of the same steps, plus the package-load allowance (35 s for the 4B, 15 s for each 0.8B
  package). Include the extra probe B cases of R2.
  - `--min` = that estimate rounded up to the next multiple of 30 s, and at least 120 s.
  - Inner timeout = `--min` - 10 s.
  - Keep `--max 600` and the margin of 120 s. If a `--min` above 480 s is needed, split that line in two by package
    phase (B, then C), with the same rule for each half.
- **R2, probe B's full block on both routes.** Run the full-attention block twice per length, in the same process,
  each with a reading before and a release after, as probe B does now:
  - **route A:** `attention_mode` as loaded (the default, `"apa_selective"`); formula Rblock0 + A0;
  - **route D:** `attention_mode` set to the port's dense value (`:406-410`) in this process only; formula
    Rblock0 + D0 + Mask.
  - Record the route value each case ran with, read back from the block after the call.
  - The skip rule, G-B0, G-B1 and G-B2 apply to each route's case with its own formula.
  - Record by file:line whether the blend's backward path keeps the score gradients (the seat's note cites the
    binding at `tensor_cuda/src/bindings.cpp:2672-2679`). Report it; no bar.
- **R3, K9's exceptions.** K9 also excepts `artifacts/gdnc_d1_f1/G1.json` (present at launch, listed in that round's
  `SHA256SUMS`). Every other part of K9 stands.
- **R5, the closed-file rule, scoped.** "Do not open" covers what you read into your own context: printing, paging,
  searching with shown matches, or editing a file. Programs you run may read any file in their read set, the
  packages' `tokenizer.json`, `vocab.json` and `merges.txt` and the S1 receipts included, as long as they never print
  that file's contents to your context. Hashing a file, and reading it inside a loader or a checker whose output is
  only counts, hashes, sizes and verdicts, is allowed. Each closed code file stays closed to you as before.
- **R4, files.** You may edit `scripts/gdnc_m0_*.py` (ENG-GDNC-M0's own files). Regenerate `GPU_LINES.json`,
  `HOST_PROOF.json`, `LEASE_SIDE.json`, `DRY_RUNS.json`, `VERDICT_FIXTURES.json`, `MUTANTS.json`, `K9.json`,
  `WRITE_LIST.txt`, `SHA256SUMS` and the five files in `gpu_dry/` under `artifacts/gdnc_m0/`, starting from F1's
  committed script edits. If a line is split
  (R1), its halves' dry-run files go in `gpu_dry/` too. Put the round's own records in
  `artifacts/gdnc_m0_f2/`; `artifacts/gdnc_m0_f1/` stays byte for byte as committed at `864076a2d`. Every other file in `artifacts/gdnc_m0/` stays byte for byte as committed at `6305dc4a0`,
  `REPORT.md` and the first round's records included. No engine, test or build change.

## Gates (registered here, before any run)

A failed gate is a result. Report it with its receipt.

- **F0 (CPU):**
  - **Preflight (L01):** `python3 --version`, `~/.local/bin/rg --version` and `git --version`, each with a no-op.
  - **Re-locate** every file:line cited here in GRM's archive and in this tree.
  - **Frozen files:** sha256 of every `artifacts/gdnc_m0/` file outside R4's regenerated list, before and after
    your work, equal; and the module sha256s of builds B and E equal `BUILD_B.json` and `BUILD_E.json`.
  - **F1's records:** sha256 of every file in `artifacts/gdnc_m0_f1/`, before and after, equal.
  - Receipt: `artifacts/gdnc_m0_f2/F0.json`.
- **H1 (CPU):** the host proof, re-run for every line with R2's cases, prepares every case and row up to the device
  call. Every line's `--min` meets R1 against its new estimate. Receipt: `HOST_PROOF.json`.
- **D1 (CPU):** every line's dry run through `forge-gpu-run` with `FORGE_GPU_DRY_RUN=1` exits 78, and every lease-side
  job exits 0 with the device nodes absent. Receipts: `DRY_RUNS.json`, `LEASE_SIDE.json`.
- **V1 (CPU):** the verdict fixtures cover a route A case and a route D case of the full block, each judged against
  its own formula, plus ENG-GDNC-M0's fixture classes. Receipt: `VERDICT_FIXTURES.json`.
- **M' (CPU):** ENG-GDNC-M0's three mutants are killed again on their rows, and one new mutant, mV4: the verdict
  judges a route A case against the dense formula. mV4 is killed on V1's route A fixture, where Rblock0 + D0 + Mask
  passes a retained value that Rblock0 + A0 fails. Receipt: `MUTANTS.json`.
- **K9':** `git status --porcelain -uall --ignored` lists only the writable set, apart from the lead's dispatch logs
  under `logs/`, the retained scratch under `scratch/gdnc_d1/`, and R3's file.

## Mechanism & scope

- **Measures:** nothing new on the device. This round makes the staged lines' time limits meet their own estimates
  and makes probe B judge each attention route by its own formula.
- **Mechanism doc:** artifacts/gdnc_d1_f1/DESIGN.md
- **Exercises:** the probe and staging scripts on the CPU; the host proof, the dry runs, the verdict fixtures and the
  mutants.
- **Does not cover:** any card run; any engine, test or build change; S1, which this round does not re-run; GRM's
  training route.
- **Operand census:** ENG-GDNC-M0's cases and rows, plus R2's route D cases of the full block.
- **Baseline isolation:** builds B and E stay as built by ENG-GDNC-M0, checked by module sha256 (F0).
- **Required evidence:** R4's regenerated files under `artifacts/gdnc_m0/`, and `F0.json` and `WRITE_LIST.txt` under
  `artifacts/gdnc_m0_f2/`.
- **Forbidden configuration:** GPU work; edits outside the writable set; any write in GRM's trees; engine, test or
  build changes; torch or transformers; git writes; deletes.

## Done when

All of these hold, with receipts:
1. F0 passes.
2. H1, D1 and V1 pass, with every line's `--min` meeting R1.
3. All four mutants are killed on their rows.
4. K9' passes.

**Stop then.** Write the report and end. Do not run any GPU line.

**Time limit (a budget, not a rail):** report 90 minutes after launch, even if gates are left.

## Where to work

**Seat:** Codex `gpt-6.3-astra`, reasoning effort `high`, service tier `default` (fast is OFF).

YOUR WRITABLE TARGET is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_gdnc`
(branch `gdnc-m0`, at the commit that adds this order). Edits are AUTHORIZED in:
- `scripts/gdnc_m0_*.py`;
- R4's regenerated files under `artifacts/gdnc_m0/`, and the new folder `artifacts/gdnc_m0_f2/`;
- scratch, drivers and fixture copies under `$TMPDIR`, which the lead sets to `/mnt/ForgeRealm/tmp/gdnc_m0` (ENG-GDNC-M0's
  own scratch, with its builds and GRM's archive). If a write there is refused, use `scratch/gdnc_m0_f2/` in the
  worktree and record it under Deviations.

**Read-only:** everything else here, and every other worktree; GRM's archive under `$TMPDIR/grm` (commit `293a0c0a`);
the three packages, which you hash and read through the loader, never copy; the builds under `$TMPDIR`.

**Do not open (they stop Codex seats):**
- `tensor_cuda/tensor_cuda/__init__.py` lines 1630 to 1655, and `tensor_cuda/src/bindings.cpp` lines 820 to 850;
- everything under `tc_signal/`, `tensor_cuda/tests/support/` and `scripts/apa_ds1def_harness/`;
- `tensor_cuda/tests/test_eng6_operand_contracts.py`;
- the lead's dispatch logs under `logs/`, and `scratch/gdnc_d1/screened_unrun.py`;
- any other code file (`*.py`, `*.cpp`, `*.cu`, `*.h`, `*.sh`) in this worktree or in GRM's archive that
  `rg -l 'ctyp[e]s|LD_PRE[L]OAD'` lists (the brackets keep this order itself off that list). Check each code file
  before opening it; never read, copy or edit one. Data files and receipts fall under R5.

**Rules:**
- Read `/mnt/Shared/HOUSE_RULES.md` and `/mnt/ForgeRealm/Project-Tensor/AGENTS.md` first. This order is immutable.
- **Write as if public:**
  - no personal names;
  - home paths as `os.path.expanduser('~/…')` or `$HOME/…`;
  - other projects' code cited as file:line, never copied into receipts.
- No git writes. Read-only git is allowed. No subagents. No background waits. No network.
- **No torch and no transformers,** in any file or command.
- Every command runs with `timeout` and `nice -n 19`: under 30 minutes each.
- **The machine is shared:** one heavy job at a time. Check that `MemAvailable` is at least 12 GB before each host
  proof run.
- **Memory scope:** the lead launches this seat inside a `MemoryMax=14G` scope (`OOMPolicy=continue`). Never call
  `systemd-run` or start any scope; run jobs as direct child processes.
- **GPU:** none. Never remove or override `CUDA_VISIBLE_DEVICES` in a child of yours; run CPU work with it set to `99`.
  Never run `compute-sanitizer` or `nvidia-smi`.
- **Disk:** at sealing, `/` had 256 GB free, the NVMe 266 GB and `/mnt/ForgeRealm/tmp` 28.9 GB. Check
  `df -h / /mnt/ForgeRealm /mnt/ForgeRealm/tmp` before each host proof run; stop below 40 GB free on `/` or the
  NVMe, or 5 GB on `/mnt/ForgeRealm/tmp`. Keep `artifacts/gdnc_m0_f2/` under 5 MB.
- **No deletes.** Claude's delete guard does not cover this seat, so the rule is yours to keep. Never run `rm`,
  `rmdir`, `unlink`, `shred`, `truncate`, `git clean`, `find -delete` or an inline delete call outside `/tmp` and
  `$TMPDIR`. Leave and list.
- Never kill a process you did not start. Never walk `/`, `/mnt` or `/mnt/Shared` recursively.
- **Your final message is the report.**
- **Prior Art Directive:** as in AGENTS.md and ENG-GDNC-M0, with a report heading. Mark them "unverified — lead to
  check".

## Registration checklist (order-lint)

- **L01:** the preflight in F0.
- **L03:** the bars: R1's `--min` >= the line's estimate rounded up to 30 s, timeout = `--min` - 10; G-B1
  `retained <= formula` with each route's own formula, one-sided; mutants killed; dry runs rc 78; lease-side rc 0;
  F0 hashes equal.
- **L04:** n/a (no builder rungs).
- **L06:** n/a (the fixed numbers are R1's rounding and the memory and disk floors).
- **L08:** n/a (no house script is copied this round; the edited files are ENG-GDNC-M0's own, and git holds their
  committed form at `6305dc4a0`).
- **L09:** F0 compares sha256 strings, no mask. The verdict compares readings as Python ints, exactly, no mask. Clock
  files: none compared. Per-run ids: none compared. Null pair n/a (no run is compared to another run).
- **L13:** n/a (no suite comparison).
- **L14:** n/a (no gain gate).
- **L16:** the cheapest passes, and what excludes each:
  - a `--min` raised on L5 only while another line also misses: H1 checks every line;
  - a route D case that runs the default route: R2 reads the route back after the call;
  - a verdict that judges both routes by the dense formula: mV4.
- **L19:** n/a (no gradient or output is checked this round).
- **L20:** the lines, cases and rows are ENG-GDNC-M0's, plus R2's route D cases.
- **L21:** write as if public, as stated.
- **L22:** the 90-minute time limit is a budget, not a rail.
- **L23:** n/a (no RED rail; the word appears only in "a budget, not a rail").
- **L24:** n/a (no new draws; ENG-GDNC-M0's seeded inputs).
- **L25:** n/a (no compared device value this round).
- **L30:** builds B and E are bound by their module sha256s (F0); GRM's archive by commit `293a0c0a` and ENG-GDNC-M0's
  file map in `P0.json`.
- **L41:** mutant markers, as in ENG-GDNC-M0.
- **L44:** every number in the report comes from a receipt line.
- **L47:** the expected values name their receipts: ENG-GDNC-M0's at `6305dc4a0`, F1's at `864076a2d`.
- **L48:** the dry runs run each line exactly as written, as in ENG-GDNC-M0; the fixtures include R2's route classes.
- **L56:** (a) a slip in running your own tools: record it, re-run, and continue. The STOP list is exhaustive: a write
  needed outside the writable set; any need to open a closed code file into your context; any need for GPU work; a module sha256
  that differs from `BUILD_B.json` or `BUILD_E.json`.
- **L58:** `CUDA_VISIBLE_DEVICES=99` in every shell and script.
- **L64:** the reads are this worktree, GRM's archive and the builds under `$TMPDIR`, and the package hashes.
- **L65:** no deletes, as stated.
- **L67:** disk as stated; nothing large is written.
- **L74:** filter risk files not opened: as listed in "Do not open", scoped by R5 (data files read only by programs whose
  output is counts, hashes, sizes and verdicts). A SHIM-DONE exit=69 moves the order to a Claude seat, with no retry
  on Codex.
- **L79:** dry runs only, through `FORGE_GPU_DRY_RUN=1`.
  - L79 budget: every staged line has --min 120 <= --max 600 - margin 120, and its dry-run budget >= min.
  - L79 (run time): each line's --min >= 3 x the CPU-side time of the same steps plus the package-load allowance
    (basis: `HOST_PROOF.json`); retry on rc 75 (lease busy) only: the same argv with the output path suffixed `_r2`.
  - L79 (host proof): every step of every line, for every case and row, prepared on the CPU build E up to the device
    call -> `artifacts/gdnc_m0/HOST_PROOF.json`.
  - L79 (lease side): every lease-side path of every line run from the sealed argv with the device nodes absent ->
    `artifacts/gdnc_m0/LEASE_SIDE.json`.
- **L82:** the writable set above; the write list comes from an observed `git status --porcelain -uall`.
- **L90:** the edited files are ENG-GDNC-M0's own scripts; their readers are each other; treatment: edited only as R1
  to R3 need.
- **L103:** n/a (no build this round).
- **L105:** G-B1 one-sided vs each route's own formula, reference the formula; formula `retained <= formula`.
- **L114:** big jobs: seat launched in a MemoryMax=14G scope; the 4B host proof peaked at 3.2 GB in ENG-GDNC-M0
  (`HOST_PROOF.json`).
- **L117:** no trained operands: no backward runs.
- **L118:** census: the consumers of the edited scripts are ENG-GDNC-M0's own scripts and receipts, all in R4's list.
- **L121:** n/a (no exclusion rests on a ratio).
- **L124:** n/a (no suite this round).
- **L125:** each staged line has `--min`/`--max` and an inner timeout.
- **L127:** Codex seat: the final message is the report. The lead files it at `artifacts/gdnc_m0_f2/REPORT.md`.
- **L128:** n/a (no arm-swapping runner).
- **L146:** n/a (no new readout; ENG-GDNC-M0's G-R1 still calibrates the readout in L1 before any probe line).
- **L164:** the memory and disk floors guard each host proof run; on miss: wait 10 min in 60-second steps, then STOP.
- **L165:** measured by L3 to L5 (residual = `device_total - device_free - pool_reserved_current - weights` at every
  reading, ENG-GDNC-M0's R3) before ruling; this round does not change that.
- **L170:** n/a (no timed lines).
- **L183:** n/a (no speed bar).
- **L189:** n/a (no suite this round).
- **L190:** n/a (no reference runs across lanes).
- **L203:** this order does not match its own closed-file pattern: `rg -l 'ctyp[e]s|LD_PRE[L]OAD' orders/ENG_GDNC_M0_F2.md`,
  0 hits.
- **L02:** every lane, L1 to L5 (and any split half), runs end to end in its dry run (D1), with every host step up to
  the device call (H1).
- **L102:** dry-edit census `git status --porcelain -uall` after the first staging run on the tip: R4's regenerated
  files, `artifacts/gdnc_m0_f2/` and `$TMPDIR` only; drift list: none outside R4's list.
- **L178:** Required outputs -> grants: F0: `artifacts/gdnc_m0_f2/F0.json` (granted at line 107); H1:
  `artifacts/gdnc_m0/HOST_PROOF.json` (granted at line 107); D1: `artifacts/gdnc_m0/DRY_RUNS.json`, `LEASE_SIDE.json`,
  `gpu_dry/*.json` (granted at line 107); V1: `artifacts/gdnc_m0/VERDICT_FIXTURES.json` (granted at line 107); M':
  `artifacts/gdnc_m0/MUTANTS.json` (granted at line 107) and mutant copies under `$TMPDIR` (granted at line 108);
  K9': `artifacts/gdnc_m0/K9.json`, `WRITE_LIST.txt` (granted at line 107); staging: `artifacts/gdnc_m0/GPU_LINES.json`
  (granted at line 107) and drivers under `$TMPDIR` (granted at line 108); tests pinning the changed shape: none
  (`rg -l 'gdnc_m0' tensor_cuda/tests tests`: 0 hits at sealing).
- **ID reuse:** `gdnc_m0_f2` and `ENG-GDNC-M0-F2` are new.
- **All other lessons:** n/a.

## Done

Your final message gives:
- each gate's verdict, with its receipt path;
- every line's new estimate, `--min` and inner timeout;
- the route value each full-block case is staged to run with, and the blend's backward finding;
- the mutant table;
- deviations;
- every file written;
- a `## Changelog` entry;
- a `## Prior art` section.
