# ORDER ENG-GDNC-D1-F1: the design's registration faults fixed, GRM's lengths and adapters in the memory table

Serves GRM's ranked list **line 8, "arm A: tuning on our engine"**. A fix round of ENG-GDNC-D1
(`orders/ENG_GDNC_D1.md`, receipts `artifacts/gdnc_d1/` at `e8cb5a803`). CPU only; no kernel, no card.

## Why

- **ENG-GDNC-D1** met every numerical bar but is RED on three lead registration faults (`artifacts/gdnc_d1/REPORT.md`):
  1. The finite-difference floor stop was one absolute number, 1e-7, for every input. A_neg's gradient sums over
     every token and head, so its step disagreement reached 2.53e-7 (`FLOOR.json`) while every entry met its own
     bar (worst at 4.3% of it).
  2. The "not all zero" rule (L19) fails where the math makes a gradient exactly zero: at L = 1 from a zero state,
     the decay multiplies zero, so the gradients of a, A_neg and dt_bias vanish.
  3. The sealed-before-run proof (L59) needed the shim's start stamp from the dispatch log, which the seat may not
     open. The lead recorded it: order commit 07:33:27Z, shim start 07:33:39Z (run `20261230T073339Z-213523`).
- **GRM's inputs** (mail `20261230-022929`), which the design did not have:
  - **trained operands:** LoRA on `self_attn.{q,k,v,o}_proj`, `linear_attn.{in_proj_qkv, in_proj_z, out_proj}` and
    `mlp.{gate,up,down}_proj`, on every layer; frozen: `in_proj_a`, `in_proj_b`, `A_log`, `dt_bias`, `conv1d`, every
    norm, the embedding and the tied head. The kernel must return gradients for q, k, v, a and b; none for A_neg,
    dt_bias or the initial state (every training row starts from a zero state);
  - **rank:** 16, alpha 32, adapters in fp32, AdamW state on the adapters only;
  - **lengths** of the teacher's rows: median 386 tokens, 95th percentile 600, longest first turn 1,601; later turns
    up to about 600 more (GRM's estimate), so 2,400 covers every row; answers at most 90 tokens; the loss is on the
    answer positions.
- **The serving-route number** is already sealed by GRM: `/mnt/ForgeRealm/GraftRepository/docs/GRM_AB_TUNED_VS_4B.md`
  with `GRM_AB_TUNED_VS_4B_AM1.md` to `_AM4.md`.

## The work (lead rulings)

- **R1, G1 re-registered** (the rest of ENG-GDNC-D1's G1 stands as written there):
  - **Floor, per entry:** before G1d and G1e, on the clean reference, every entry satisfies
    `|fd(1e-5) - fd(2e-5)| <= 0.1 x (1e-5 x |an| + 1e-6)`, a tenth of that entry's own bar; and the rounding bound
    `2.2e-16 x sum(|terms of the loss|) / h` is at most 1e-7 for every input. A miss is a registration fault: report it
    and do not change the bar.
  - **Structural zeros:** at L = 1 with a zero initial state, the gradients of a, A_neg and dt_bias must equal 0
    exactly (every entry, both `recurrent_backward` and `chunked_backward`), and their finite differences must meet
    the G1d bar. Every other gradient on every row, and these three on every other row, keep the "finite and not all
    zero" check.
  - **Draws:** G1a to G1c on seeds 0 to 4, as before. G1d, G1e and the floor on seed 5, a fresh seed for this
    product (ENG-GDNC-D1 used 0 to 4).
  - **Sealed-before-run proof:** the seat records this order's commit time from `git log -1 --format=%cI` on the
    order file. The lead adds the shim's start record at filing. The seat never opens the dispatch log.
- **R2, GRM's lengths in M1.** Add rows at L = 386, 600, 1,601 and 2,400 tokens, for both sizes, at C = 64 and
  C = 128, beside the existing 1,000 and 6,000. Same measurement as ENG-GDNC-D1's R3.
- **R3, GRM's adapters and head in the table.** In `MEMORY.json` and the tables:
  - LoRA rank 16 on exactly GRM's projections above, on every layer, the head excluded; rank 64 stays as a
    sensitivity column, labelled so;
  - the head and the loss only at the answer positions, 90 tokens, as the default; the full-sequence head stays as
    one separate cell per row, labelled "if the head runs over the whole row";
  - DeltaNet backward outputs: q, k, v, a and b only. The design's kernel section says the kernel computes those
    five, and that the reference's A_neg, dt_bias and initial-state gradients stay for checking only.
  - Rows: every length of R2, keep-all and layer-replay, both attention routes, with one verdict line per row as
    before ("fits in 12 GB", "does not fit in 12 GB", or "fits in 12 GB only with X", each with
    "(arithmetic, to be measured)" unless every term is measured).
- **R4, the design updated** as `artifacts/gdnc_d1_f1/DESIGN.md`, ENG-GDNC-D1's eight sections in order, with:
  - section 3 rebuilt from the new `MEMORY.json`;
  - section 5's tolerances unchanged unless a G1 number moves; say so either way;
  - section 6, the serving-route number, written as: "GRM's deciding number, sealed before any tuning:
    `GraftRepository/docs/GRM_AB_TUNED_VS_4B.md` with AM1 to AM4. Measured on the serving route (GRM's engine, from the
    package, on the lean play path, in the compressed format the dev set picks), on Frontier's closed three quarters,
    seeds 1 to 3, the frozen prompt. The tuned arm holds when it meets the bars of B1, E2, A1 and E1; is out of
    character in at most 1 answer in 100 raw and none behind the guard; and is not below the untuned 0.8B in the same
    format in D and C2. Nothing measured on the training route decides anything." Read those five files to check the
    wording, and record any difference under Deviations instead of changing the quote;
  - section 7 updated for what this round closes.
- **R5, files.** You may edit `tensor_cuda/tests/gdnc_reference.py`, `tensor_cuda/tests/test_gdnc_reference.py` and
  `scripts/gdnc_d1_*.py` (all written by ENG-GDNC-D1). New receipts go to `artifacts/gdnc_d1_f1/`;
  `artifacts/gdnc_d1/` stays byte for byte as committed. Lean code, as ENG-GDNC-D1's R6.

## Gates (registered here, before any run)

A failed gate is a result. Report it with its receipt.

- **F0 (CPU):** preflight (L01) as ENG-GDNC-D1's P0; the commit time of this order (R1); `sha256sum` of every file
  in `artifacts/gdnc_d1/` before and after your work, equal.
- **G1' (CPU):** ENG-GDNC-D1's G1a to G1f with R1's rules, every row; receipts `artifacts/gdnc_d1_f1/G1.json` and
  `FLOOR.json`; a repeat run gives the same bytes.
- **G2' (CPU):** ENG-GDNC-D1's G2 bar (`|arith - meas| <= 0.05 x meas` for the DeltaNet saved-state term) on every row
  of R2; receipt `artifacts/gdnc_d1_f1/M1.json`.
- **G3' (CPU):** `MEMORY.json` complete for every row of R3, each cell with a number, a label and a source, one verdict
  line per row; `DESIGN.md`'s tables equal `MEMORY.json` cell for cell; receipt `G3.json`.
- **D' (CPU):** the eight sections in order; section 6 contains R4's quoted text; section 2 names the five gradients;
  receipt `D.json`.
- **G4' (CPU):** ENG-GDNC-D1's five mutants re-run against the edited tests, each killed on its named row; and one
  new mutant, mR6: `chunked_backward` returns a nonzero gradient for `a` at L = 1 from a zero state (adds 1e-3 to
  every entry there): killed by R1's structural-zero rule. Receipt `MUTANTS.json`.
- **K9:** `git status --porcelain -uall --ignored` lists only the writable set, apart from the lead's dispatch logs
  under `logs/` and ENG-GDNC-D1's retained scratch under `scratch/gdnc_d1/`, which are not yours.

## Mechanism & scope

- **Measures:** the same as ENG-GDNC-D1, with the corrected rules, at GRM's lengths, with GRM's adapters and head.
- **Mechanism doc:** none (this round updates the design doc itself, at artifacts/gdnc_d1_f1/DESIGN.md)
- **Exercises:** the reference and its tests on the CPU; the memory script at the new lengths; the table script; the
  mutants.
- **Does not cover:** any kernel, build or card measurement; GRM's port; bf16; any default change, promotion or
  install.
- **Operand census:** the shapes and configs of ENG-GDNC-D1's P0 (`artifacts/gdnc_d1/P0.json`), and the lengths of R2.
- **Baseline isolation:** n/a for a build. The reference is checked against the existing float64 rule as before.
- **Required evidence:** under `artifacts/gdnc_d1_f1/`: `F0.json`, `G1.json`, `FLOOR.json`, `M1.json`, `MEMORY.json`,
  `G3.json`, `D.json`, `MUTANTS.json`, `K9.json`, `DESIGN.md`, `WRITE_LIST.txt` and `SHA256SUMS`.
- **Forbidden configuration:** GPU work or CUDA builds; torch or transformers; edits outside the writable set;
  changes to `artifacts/gdnc_d1/`; git writes; deletes.

## Done when

All of these hold, with receipts under `artifacts/gdnc_d1_f1/`:
1. F0 passes, with `artifacts/gdnc_d1/` unchanged.
2. G1' passes on every row, with the floor and structural-zero rules of R1.
3. G2', G3' and D' pass.
4. All six mutants are killed on their rows.
5. K9 passes.

**Stop then.** Write the report and end.

**Time limit (a budget, not a rail):** report 2 hours after launch, even if gates are left.

## Where to work

**Seat:** Codex `gpt-6.3-astra`, reasoning effort `high`, service tier `default` (fast is OFF).

YOUR WRITABLE TARGET is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_gdnc`
(branch `gdnc-d1`, at the commit that adds this order). Edits are AUTHORIZED in:
- `tensor_cuda/tests/gdnc_reference.py`, `tensor_cuda/tests/test_gdnc_reference.py` and `scripts/gdnc_d1_*.py`;
- new files `scripts/gdnc_d1f1_*.py` if you need them, and the folder `artifacts/gdnc_d1_f1/`;
- scratch and mutant copies under `$TMPDIR`, which the lead sets to `/mnt/ForgeRealm/tmp/gdnc_d1_f1`. If a write
  there is refused, use `scratch/gdnc_d1_f1/` in the worktree and record it under Deviations.

**Read-only:** everything else here, and every other worktree; ENG-GDNC-D1's read set (its order's "Read-only"
list); and the five GRM files named in R4's section 6.

**Do not open (they stop Codex seats):**
- `tensor_cuda/tensor_cuda/__init__.py` lines 1620 to 1645, and `tensor_cuda/src/bindings.cpp` lines 820 to 850;
- everything under `tc_signal/`, `tensor_cuda/tests/support/` and `scripts/apa_ds1def_harness/`;
- the lead's dispatch logs under `logs/`, and `scratch/gdnc_d1/screened_unrun.py`;
- `artifacts/arma_census1/SEARCHES.txt` in the census worktree; `GRM_ARMA_TEACH.md`; the `orders/` folder of GRM's
  `pubmem_wt_arma`;
- any other file that `rg -l 'ctyp[e]s|LD_PRE[L]OAD'` lists (the brackets keep this order itself off that list).
  Check each file before opening it; never read, copy or edit one.

**Rules:**
- Read `/mnt/Shared/HOUSE_RULES.md` and `/mnt/ForgeRealm/Project-Tensor/AGENTS.md` first. This order is immutable.
- **Write as if public:**
  - no personal names;
  - home paths as `os.path.expanduser('~/…')` or `$HOME/…`;
  - other projects' code cited as file:line, never copied into receipts. GRM's sealed wording in R4 is quoted as
    given here, with its path.
- No git writes. Read-only git is allowed. No subagents. No background waits. No network.
- **No torch and no transformers,** in any file or command. NumPy and the standard library only.
- Every command runs with `timeout` and `nice -n 19`: under 30 minutes each.
- **The machine is shared:** one heavy job at a time. Check that `MemAvailable` is at least 12 GB before each M1 row.
- **Memory scope:** the lead launches this seat inside a `MemoryMax=14G` scope (`OOMPolicy=continue`). Never call
  `systemd-run` or start any scope; run jobs as direct child processes.
- **GPU:** none. Run everything with `CUDA_VISIBLE_DEVICES=99`. Never import `tensor_cuda`'s compiled module. Never
  run `nvidia-smi` or `compute-sanitizer`.
- **Disk:** `$TMPDIR` sits on a 49 GB scratch mount with about 14 GB free at sealing; stop below 5 GB free there.
  Check `df -h / /mnt/ForgeRealm /mnt/ForgeRealm/tmp` before each M1 row; stop below 40 GB free on `/` or the NVMe.
  Keep `artifacts/gdnc_d1_f1/` under 20 MB.
- **No deletes.** Claude's delete guard does not cover this seat, so the rule is yours to keep. Never run `rm`,
  `rmdir`, `unlink`, `shred`, `truncate`, `git clean`, `find -delete` or an inline delete call outside `/tmp` and
  `$TMPDIR`. Leave and list.
- Never kill a process you did not start. Never walk `/`, `/mnt` or `/mnt/Shared` recursively.
- **Your final message is the report.**
- **Prior Art Directive:** as in AGENTS.md and ENG-GDNC-D1, with a report heading; add LoRA (Hu et al., 2021) for
  the adapter storage. Mark them "unverified — lead to check".

## Registration checklist (order-lint)

- **L01:** the preflight in F0.
- **L03:** the bars: G1a rel <= 1e-12; G1b rel <= 1e-10; G1c rel <= 1e-9; G1d and G1e
  `|fd - an| <= 1e-5 x |an| + 1e-6` at h = 1e-5 and 2e-5; floor per entry `|fd(1e-5) - fd(2e-5)| <= 0.1 x` the
  entry's bar, rounding bound <= 1e-7; structural zeros exactly 0; G2' `|arith - meas| <= 0.05 x meas`. Each
  one-sided.
- **L06:** n/a (the fixed numbers are the bars above and the memory and disk floors).
- **L08:** n/a (no house script is copied; the edited files are ENG-GDNC-D1's own, and git holds their committed
  form at `e8cb5a803`).
- **L09:** line 68: `artifacts/gdnc_d1/` compared by sha256 strings before and after, every file. Line 77: the repeat
  run's receipts compared to the first run's as bytes (sha256), no mask. G1 arrays compared by the rel metric or the per-entry bound over all entries, no mask; structural zeros
  compared for exact equality with 0, no mask; G3' compares table cells to `MEMORY.json` as strings after the same
  rounding, no mask; F0 compares sha256 strings. Clock files: none compared. Per-run ids: none. Null pair n/a
  (deterministic float64 on fixed seeds; the repeat run must give the same bytes).
- **L13:** n/a (no suite comparison).
- **L14:** n/a (no gain gate).
- **L15:** n/a (no art or shape bar).
- **L16:** the cheapest passes, and what excludes each:
  - a floor rule that passes everything: it is a tenth of each entry's own bar, which mR2 and mR4 exceed by factors
    of 10^4 to 10^5 (`artifacts/gdnc_d1/MUTANTS.json`);
  - a structural-zero rule that hides a real gradient: it applies only at L = 1 from a zero state, and mR6 must be
    killed by it;
  - a table that drops the new rows: G3' checks every R2 length.
- **L19:** finite and not all zero on every gradient, except the structural zeros of R1, which must be exactly zero.
- **L20:** shapes, lengths, chunk lengths and seeds fixed above.
- **L21:** write as if public, as stated.
- **L22:** the 2-hour time limit is a budget, not a rail.
- **L23:** n/a (no RED rail; the word appears only in "a budget, not a rail").
- **L24:** seeded N(0, 1) draws at fixed small shapes; A_neg in [-2, -0.1]; no exclusion needed.
- **L25:** both sides of every compared value are float64 NumPy on the CPU.
- **L30:** n/a (no baseline hash is required to match a build; F0's hashes are of the round-1 receipts, compared
  before and after).
- **L32:** sizing figures: per layer at B = 1 on the CPU (M1) and the census formulas (M2), per size, at every R2
  length; the worst case over the consumer's range is GRM's 2,400 (with 6,000 shown beside it). No bounded buffer.
- **L41:** n/a (CPU mutants only, patched copies, each killed on a named row).
- **L44:** every number in the report and the design comes from a receipt line or a formula named next to it.
- **L47:** the expected values name their receipts: ENG-GDNC-D1's at `e8cb5a803`; GRM's inputs by mail id.
- **L56:** (a) a slip in running your own tools: record it, re-run, and continue. The STOP list is exhaustive: a
  write needed outside the writable set; any need to open a file in "Do not open"; any need for GPU work or torch.
- **L58:** `CUDA_VISIBLE_DEVICES=99` in every shell and script.
- **L59:** sealed-before-run proof: the seat records this order's commit time (`git log -1 --format=%cI`); the lead
  quotes it beside the shim's own `SHIM-RUN` start record (the run id's UTC stamp) in the ledger at filing.
- **L64:** the reads are this worktree, ENG-GDNC-D1's read set and GRM's five sealed files.
- **L65:** no deletes, as stated.
- **L67:** disk as stated; nothing large is written.
- **L70:** n/a (no device computation is compared; every compared value is float64 NumPy on the CPU, and the floor is
  measured by the seat on the clean reference before G1d).
- **L74:** filter risk files not opened: as listed in "Do not open". A SHIM-DONE exit=69 moves the order to a Claude
  seat, with no retry on Codex.
- **L79:** n/a (no GPU lines).
- **L82:** the writable set above; the write list comes from an observed `git status --porcelain -uall`.
- **L87:** seed 5 for the finite-difference rows: checked against ENG-GDNC-D1's receipts (`artifacts/gdnc_d1/G1.json`
  rows use seeds 0 to 4, and the floor and finite-difference rows seed 0); intersects none for this product.
- **L90:** the edited files are ENG-GDNC-D1's own new files; their only readers are each other and
  `scripts/gdnc_d1_check.py`; treatment: edited only as R1 to R3 need.
- **L92:** the checked graph has no piecewise or discrete op (softplus as `numpy.logaddexp(0, x)`, sigmoid, exp, and
  the l2norm with +1e-6 inside the root are smooth). Judge: agreement with the analytic gradient at two steps under
  one bar. L92 floor: measured by the seat before G1d (`artifacts/gdnc_d1_f1/FLOOR.json`), per entry against a tenth
  of its own bar; bar `1e-5 x |an| + 1e-6`; faults mR2 -> input `b`, mR4 -> inputs `q` and `k`, mR6 -> input `a`
  at L = 1 from a zero state.
- **L103:** n/a (no build).
- **L105:** G1 one-sided against float64 references; formulas as in L03.
- **L114:** big jobs: seat launched in a MemoryMax=14G scope; M1's largest row (4B, 6,000 tokens) peaked at 1.64 GB in
  ENG-GDNC-D1 (`artifacts/gdnc_d1/M1.json`).
- **L117:** trained operands: the DeltaNet kernel's gradients for q, k, v, a and b, as GRM named; the adapters on
  GRM's projections (R3). A_neg, dt_bias and the initial state are frozen; their reference gradients stay for checking
  only.
- **L118:** census: the consumers of the edited files are `scripts/gdnc_d1_check.py`, `gdnc_d1_tables.py`,
  `gdnc_d1_memory.py`, `gdnc_d1_mutants.py` and the test file; all are in the writable set.
- **L121:** n/a (no exclusion rests on a ratio this round).
- **L124:** n/a (no timing assertions).
- **L125:** n/a (no staged lines).
- **L127:** Codex seat: the final message is the report. The lead files it at `artifacts/gdnc_d1_f1/REPORT.md`.
- **L128:** n/a (no arm-swapping runner).
- **L132:** the floor bar, redefined per entry: re-measured under the new definition on saved outputs = ENG-GDNC-D1's
  `FLOOR.json` holds the step gaps per input but not per entry's bar, so it is not evidence; the seat measures it on
  seed 5 before G1d (receipt `artifacts/gdnc_d1_f1/FLOOR.json`) vs bar `0.1 x (1e-5 x |an| + 1e-6)`; strata per input,
  because A_neg's and dt_bias's gradients are sums over tokens and heads and the others are per entry.
- **L145:** evaluation point the seed-5 draws, readout differentiable there (a linear readout `sum(out x W) +
  sum(state x V)` of a smooth graph); signal |AD·step| measured per entry by the seat vs floor 1e-7 (the rounding
  bound) and kink term 0 (no kink), >= 10x required per entry; an entry below that is judged by the bar's absolute
  term only, stated per entry in `G1.json`.
- **L146:** calibrated in `artifacts/gdnc_d1_f1/MUTANTS.json` (null moves: the clean reference reads within every bar;
  aligned: mR1 to mR6 each read RED on their named rows).
- **L163:** scripts the seat writes or edits print paths via `str(path)` of the absolute path (never
  `Path.relative_to(ROOT)`); static root guard: none in Project-Tensor; `scripts/gdnc_d1_check.py` on the final tree
  companion -> seat.
- **L164:** floors guard the M1 rows; on miss: wait 10 min in 60-second steps, then STOP.
- **L165:** measured by the build's first card line, the design's section 4 (residual = device total minus device
  free minus the engine pool's reserved bytes minus the weights, at start, end and each length step) before ruling;
  the fit lines stay arithmetic hypotheses until then, labelled so.
- **L170:** n/a (no timed lines).
- **L183:** n/a (no speed bar).
- **L189:** n/a (the tests run in place on the CPU).
- **L190:** n/a (no reference runs across lanes).
- **L196:** clones: 6 at once x under 1 MB (patched copies of the reference) on the scratch mount
  (`$TMPDIR=/mnt/ForgeRealm/tmp/gdnc_d1_f1`); free at dispatch about 14 GB, stop 5 GB; cleared after G4'
  (delete-exempt path).
- **ID reuse:** `gdnc_d1_f1`, `gdnc_d1f1` and `ENG-GDNC-D1-F1` are new.
- **L161:** n/a (no structural revision after first lint; 'dev set' appears only inside GRM's quoted wording).
- **All other lessons:** n/a.

## Done

Your final message gives:
- each gate's verdict, with its receipt path;
- the memory tables for both sizes at every length, with their verdict lines, copied from `DESIGN.md`;
- the mutant table;
- deviations;
- every file written;
- a `## Changelog` entry;
- a `## Prior art` section.
