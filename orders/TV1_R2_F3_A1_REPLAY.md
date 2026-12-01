# TV1 round 2 F3 Amendment 1: the reviewer's files are oracles, and their cases are replayed against the exported F3 judges (Codex Astra; no GPU)

Amends: `orders/TV1_R2_F3_JUDGE_FIXES.md` (`595b5a311`). The order stands except where this amendment replaces it. This
file is registered before the round resumes and is immutable.

YOUR WRITABLE TARGET is unchanged: the TV1 order's writable set in
`/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_tv1r2`, plus `/tmp/tv1r2f3_*`. No GPU.

## Why

Round 1 stopped correctly before any edit. GR said "copy the probes unchanged and re-run each against the F3 code",
but that cannot work:
- P4 is a candidate-fix generator that asserts F2's old predicates and patches a scratch copy;
- P5 never adds the off-list origin error that GR requires;
- P1 and P10 are transcripts.
The lead answered L162 without reading the probe sources. That is a lead fault.

## Amendment A1 (replaces GR)

- **A1.1, oracles.** Copy REV3's probe files and transcripts (P1, P4, P5, P10 and their `.txt` outputs) unchanged into
  `artifacts/tv1r2/f3/review_probes/`, with each sha256 recorded. They are the oracles: the inputs, constructions and
  expected outputs. They are not run against the F3 code.
- **A1.2, replay.** Write new replay scripts `scripts/tv1r2_f3_replay_*.py` that call the exported F3 judges directly
  (an export of HEAD with your patch, H0), and write only under `/tmp/tv1r2f3_*` and `artifacts/tv1r2/f3/`. Each case
  reuses the oracle's construction:
  - **P1:** G3 (`tv1r2_compare.py cpu`) on F2's real receipts with the exact P1 arguments must pass.
  - **P4:** the two negative controls P4 builds must each fail under the F3 G3 judge: a baseline root-default ID
    removed from the after default, and a per-directory passing ID dropped from the after shard. Both judges are
    replayed, the CPU compare and the GPU compare (`tv1r2_f1_gpu.py`).
  - **P5:** G4 (`tv1r2_f1_g4.py`) on `G4_F2.json` must pass, and must fail when one origin collection error off Build
    B's registered list is added to a copy.
  - **P10:** a fresh G1 run on the export must score 49 of 49, the 12 LSTM rows killed at the module-level pin.
  Run each case on the F2 judges too, to show each replay reaches its judge: F2 fails P1's real receipts and P5's
  real receipt.
- **Unchanged:** the four fixes, GJ, the judge verdicts, the GPU re-staging, G5 and everything else in the order. The
  repair allowance restarts at 3. Wall: 3 hours from this dispatch.

## Mechanism & scope

- **Measures:** as the order, with the reviewer's files as oracles and the cases replayed on the F3 judges.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_tv1rev3/artifacts/tv1rev3/REPORT.md`
- **Exercises:** the four judge fixes, the replay scripts, the oracle copies, and everything the order exercises.
- **Does not cover:** everything the order excludes.
- **Operand census:** the P1, P4, P5 and P10 cases, and F2's controls (GJ).
- **Baseline isolation:** as the order.
- **Required evidence:** the order's, plus the oracle copies with sha256s and each replay's command and verbatim output
  on both judge versions.
- **Forbidden configuration:** editing an oracle file; a replay that does not call the exported judge; everything the
  order forbids.

## Registration checklist (order-lint)

- **L16:** the cheapest pass would replay only the positive cases. Excluded: P4's two negatives and P5's off-list error
  must fail on F3, and P1 and P5 must fail on F2.
- **L17:** n/a (no visual or experiential output).
- **L40:** replays write only under `/tmp/tv1r2f3_*` and `artifacts/tv1r2/f3/` (P4 as written wrote to
  `/tmp/tv1rev3_scratch/`; the replay must not).
- **L56:** the repair allowance restarts at 3.
- **L59:** the registration is this amendment's commit; the start record is the `SHIM-RUN` line of
  `logs/tv1r2_f3_r2.log`.
- **L74:** filter risk none (as the order).
- **L76:** the lead writes nothing in the writable set while you run.
- **L114:** big jobs seat launched in a MemoryMax=14G scope; none needs systemd in the seat.
- **L160:** new files listed by the seat (git status --porcelain -uall); lead re-runs the replays on git archive of the
  lead's commit.
- **L162:** oracle the reviewer's probe files and transcripts (constructions and expected outputs) for the four judges,
  F2's controls for rejection; adaptations: new replay scripts call the exported judges, and no oracle file is edited;
  refusal order n/a.
- **All other lessons:** as answered in the order, unchanged.

## Rules

As the order. NO git writes. NO subagents. No background waits. No deletes (`/tmp` is exempt). No GPU. RED honesty.
Read the order and your round-1 report first.

## Done

The order's report, with each replay's command and verbatim output on both judge versions.
