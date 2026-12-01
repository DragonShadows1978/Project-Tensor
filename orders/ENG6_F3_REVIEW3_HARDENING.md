# ENG6-F3: close the narrow re-review's overflow findings once, proven by the reviewer's own probe under UBSan (Claude; CPU; GPU lines staged)

Follows: ENG6-F2 (`16dc96c2b`, GPU receipts `986ecdb47`) and the narrow Gemini re-review ENG6-REV3 (`2a0a12638`,
receipts `2d03fe7a9`). Read the ENG6 order, the F1 and F2 orders, and the review report
`/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng6rev3/artifacts/eng6rev3/REPORT.md`
with its `findings.json` and `probes/` first. Their rulings, gates and machine rules hold unless this order replaces them.
This file is registered before the round starts and is immutable.

YOUR WRITABLE TARGET is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng6`, the ENG6
order's writable set, unchanged. Edits, builds and dry runs there are AUTHORIZED. No GPU.

## Why

ENG6-REV3 found 0 blocking defects. It confirmed the F2 fixes and the persistent record. It found three more classes of
signed overflow on extreme admitted shapes. Each throws or fails a launch in Release, but each is undefined behaviour,
and the reviewer's probe aborts on every one under UBSan. Under the review-loop guard, this is the single hardening
round. The confirm review that follows covers this round's diff only.

## Lead rulings (binding)

- **ENG6R3-F01, ceiling divisions after narrowing.** Compute `(x + k - 1) / k` style ceilings on extents in `int64_t`, or
  as `x / k + (x % k != 0)`. In `apa_selective_splitk_dispatch` and its callers, refuse before launch any split count
  above the launch limit (65535), naming the entry. Cover the four sites REV3 reclassified (`fused_sdpa_noncausal`,
  `apa_int4_sdpa_noncausal`, `apa_selective_int4`, and the `:4295` site), and correct their census class.
- **ENG6R3-F02, the saturating product.** `saturating_extent_product` becomes zero-first. `rows` in the four
  `apa_selective_*` entries comes from the validated `int64_t` result, never from a re-multiplication in `int`.
- **ENG6R3-F03, unchecked products.** Use zero-first checked products for `intn_packed_bytes` (`K * bits`, plus the
  checked `+ 7`), `kv_int4_pack` (`B * KV * S`), `apa_selective_attention_int4_impl` (`B * H * L`), `axis_split`
  (`outer *= shape[d]`), and `conv.cu`'s `(int64_t)d.C * kh * kw`.
- **ENG6R3-F04:** add a G1 row that reaches the `mxfp4_linear_expert` expert-offset guard (for example
  `zu.reshape([3, 1 << 62, 0, 16])` with `expert_idx = 2`).
- **Census extension:** add the ceiling-division-after-narrowing and re-multiplication patterns to
  `scripts/eng6_narrowscan.py`. Re-run the census as `NARROW_CENSUS_F3.json`, and fix every new `defect` in the files it
  scans.
- **R1 holds:** no input production serves correctly changes result or is refused, except new intended changes listed
  in `INTENDED_CHANGES_F3.json`. A refusal never fires at a value the old code computed correctly.

## Gates

- **G1 (CPU):** every F2 row plus rows for each finding above, where a CPU path reaches the site. Build arm `EF4`.
- **GU, the reviewer's probe:** run
  `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng6rev3/artifacts/eng6rev3/probes/probe_f2_overflow_witnesses.py`
  (copied unchanged into `artifacts/eng6/f3/`, with its sha256 recorded) against an `EF4_ubsan` build
  (`-fsanitize=signed-integer-overflow`, the F2 recipe). **0 UBSan runtime reports** on every witness, and every witness
  ends in a refusal or the empty result Build B gives. Run it on `EF3_ubsan` too, as the control that shows the reports.
- **G4 (CPU):** production's suite per test ID, Build B against EF4. Outcomes match except the listed intended changes.
- **GPU lines (staged):** G2 (bitwise against B) and G4's GPU half on EF4, with new IDs `g2h_*` and `g4h_*`. Dry-run each
  once. G3 and G7 are not re-run: this round does not touch the embedding path. Show that from the diff.
- **G5, mutants** (append only, registered before they run): `m18_ceil_int32` (one F01 ceiling back in `int`) and
  `m19_product_unchecked` (one F03 product unchecked again), each killed under UBSan by GU or G1.
- **G6:** writes only in the writable set; no GPU; no git writes; nothing deleted.

**Registered acceptance:** the seat's part passes when G1, GU, G4's CPU half, the mutants and G6 pass, and the GPU lines
are staged and dry-run clean. The round is accepted when the lead's GPU lines pass and the lead's L160 re-run passes.
Then a confirm review of this round's diff only.

## Mechanism & scope

- **Measures:** whether the narrow re-review's overflow findings are closed, proven by its own probe under UBSan, with
  accepted results unchanged.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng6rev3/artifacts/eng6rev3/REPORT.md`
- **Exercises:** the sites named above, the census scanner and its new patterns, G1, the reviewer's probe, the suite,
  and the staged GPU lines.
- **Does not cover:** the embedding path (unchanged); ENG-NARROW-RESIDUALS (kernel arguments and .cuh headers); promotion.
- **Required evidence:** receipts under `artifacts/eng6/f3/` named `_F3`; `NARROW_CENSUS_F3.json`;
  `INTENDED_CHANGES_F3.json`; the GU receipts for EF4_ubsan and EF3_ubsan; the mutant rows; the staged GPU lines with
  dry-run exits; the report.
- **Operand census:** every call site of the changed functions (grep, file:line).
- **Baseline isolation:** Build B (`7a21f68e`) is the R1 reference. EF3 is the control for GU.
- **Forbidden configuration:** a refusal below a value the old code computed correctly; editing the reviewer's probe; a
  knob that turns any check off.

## Registration checklist (order-lint)

- **L01:** instruments as the F2 order; record versions in `artifacts/eng6/f3/preflight_L01_F3.txt`.
- **L16:** the cheapest pass would fix only the probe's witnesses. Excluded: the census is re-run with the new patterns
  and every new defect is fixed.
- **L17:** n/a (no visual or experiential output).
- **L34:** a Claude seat; the confirm review is Gemini.
- **L41 / L47:** the mutants' expected failures come from this order, written before they run.
- **L48:** every GPU line runs as written from the worktree root through the real `forge-gpu-run`; dry run once each.
- **L56:** the repair allowance is 3.
- **L59:** the registration is this order's commit; the start record is the Agent dispatch time in the lead's ledger.
- **L74:** filter risk off Codex (Claude seat).
- **L76:** the lead writes nothing in the writable set while the seat runs.
- **L114:** Claude seat; builds and jobs over 1 GB in their own `MemoryMax=12G` scope, started with `MemAvailable` at or
  above 12 GB.
- **L118:** list every gate, line and test that reads the changed files, and say whether each is re-run.
- **L127:** Claude seat: the final message is the report; the lead files it as `artifacts/eng6/REPORT_F3.md`.
- **L160:** new files listed by the seat (git status --porcelain -uall); lead re-runs G1 and G4 CPU on git archive of the
  lead's commit.
- **All other lessons:** as answered in the ENG6, F1 and F2 orders, unchanged.

## Rules

As the ENG6 order. Read `/mnt/Shared/HOUSE_RULES.md` and `/mnt/ForgeRealm/Project-Tensor/AGENTS.md` first. NO git
writes. NO subagents. No background waits. No deletes (`/tmp` is exempt). No GPU. RED honesty. Lean code: no
explanatory comments; the CHANGELOG entry goes in your final message. Prior Art Directive applies. Ceiling: 5 hours.

## Done

Your final message is the report: each finding's fix with file:line, the census summary, the gate receipts, GU's
verbatim results on both builds, the mutant table, the staged GPU lines with dry-run exits, the census of consumers,
the file list (L160), deviations, prior art, and the CHANGELOG entry.
