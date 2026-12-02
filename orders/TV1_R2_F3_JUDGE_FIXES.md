# TV1 round 2 F3: apply the confirm review's four judge fixes exactly, accepted by the reviewer's own probes (Codex Astra; CPU; GPU lines re-staged)

Follows: TV1 round 2 F2 (`23c324ee5`, lead L160 `80b35221d`) and the confirm review TV1-R2-REV3 (Claude; order
`17b5249a9`, receipts `028590839` on branch `tv1rev3`).
ID reuse: none

YOUR WRITABLE TARGET is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_tv1r2`, the TV1
order's writable set, unchanged, plus scratch under `/tmp/tv1r2f3_*` (point `TMPDIR` at it). No GPU.

**Read-only:** the review's receipts at
`/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_tv1rev3/artifacts/tv1rev3/` (`REPORT.md`,
`findings.json`, `probes/`), F2's scratch inputs under `/tmp/tv1r2f2_scratch/` that the probes name, every other
worktree, and production (read-only git). Never walk `/`, `/mnt` or `/mnt/Shared` recursively.

## Why

REV3 found every REV2 finding fixed in the code and R1 holding on CPU. But four repaired judges now fail a correct
tree (TV1R3-F01, F02, F03, F05), and the reviewer supplied exact fixes and probes showing each fix accepts the real
receipts while still rejecting the bad cases. This is the last fix round under the review-loop guard.

## Lead rulings (binding)

- **F01, G3 inventory:** an ID counts as missing from the default collection only if it was in the baseline's root
  default. Apply the reviewer's fix to `scripts/tv1r2_compare.py:103-104` and the GPU compare
  (`scripts/tv1r2_f1_gpu.py:270-271`), exactly as REV3's probe P4 applies it.
- **F02, rewrite evidence:** require `node in a_ids and node in b_ids and (node in default or node not in baseline)` at
  `scripts/tv1r2_compare.py:107-108`.
- **F03, G4 origins:** `origin_errors = (errors & origins) - allowed`, where `allowed` is Build B's registered root-error
  list, at `scripts/tv1r2_f1_g4.py:53`.
- **F05, G1 scoring:** score as killed a collection failure of a module that ends in its registered assertion (for the
  LSTM rows, the module-level manifest pin `test_lstm.py:170`), with the exit code pytest gives for it, at
  `scripts/tv1r2_f1_mutants.py:127-139`.
- **G2 is narrowed (no code change):** the strace trace stands as the evidence, with every flag classified. The
  audit's verdict logic (F04, F06) and F07 and F08 go to the register. Do not change `tv1r2_f1_audit.py` or the triage.
- **Change nothing else.** No test file changes.
- **H0 holds:** gates run on a `git archive` export of HEAD with your patch applied inside it
  (`artifacts/tv1r2/f3/SOURCE_F3.diff`), recording commit and patch sha256.

## Gates

- **GR, the reviewer's probes.** Copy REV3's probes for P1, P4, P5 and P10 unchanged into
  `artifacts/tv1r2/f3/review_probes/`, with each sha256 recorded. Re-run each against the F3 code:
  - P1 / P4: G3 on F2's real receipts passes;
  - P4: G3 still rejects a removed root-default ID and a dropped per-directory passing ID;
  - P5: G4 on `G4_F2.json` passes, and still fails when an origin error off Build B's list is added;
  - P10: G1 on an export of HEAD with your patch scores the 12 LSTM rows killed (49 of 49).
  Run each on the F2 code too, to show it reaches its judge.
- **GJ:** F2's controls (`artifacts/tv1r2/f2/review_witnesses/`) are still all rejected by the F3 judges.
- **G4 / G3 on the export:** the F3 judges' verdicts on F2's suite receipts (no new suite run is needed; the tree's tests
  are unchanged).
- **GPU lines:** re-stage the 71 lines on F3's export under fresh IDs (`f3-before-NN`, `f3-after-NN`, `f3-lab-01`), bound
  to the final commit form (F08), and dry-run each once (exit 78).
- **G5:** writes only in the writable set or `/tmp/tv1r2f3_*`; no GPU; no git writes; nothing deleted.

**Registered acceptance:** GR, GJ, the judge verdicts and G5 pass, and the 71 lines are staged and dry-run clean. Then
the lead's L160 re-run on the lead's commit, a confirm review of this round's diff only (Claude), and the GPU lines.

## Mechanism & scope

- **Measures:** whether the four judge fixes accept the correct tree and still reject the bad cases, by the reviewer's
  own probes.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_tv1rev3/artifacts/tv1rev3/REPORT.md`
- **Exercises:** the three judge scripts, the GPU compare, the mutant scorer, the copied probes, F2's controls and
  receipts, and the re-staged lines.
- **Does not cover:** the audit's verdict logic (narrowed); tests; promotion.
- **Operand census:** every caller of each changed function (grep, file:line).
- **Baseline isolation:** Build B (`7a21f68e`) as before; `23c324ee5` is the pre-F3 tree.
- **Required evidence:** receipts named `_F3` under `artifacts/tv1r2/f3/`, each naming its export and commit; the patch;
  probe copies and sha256s; the staged plan with dry-run exits; the file list (L160).
- **Forbidden configuration:** editing a probe; any change beyond the four rulings; a gate on the working tree.

## Seat and rules

Codex gpt-6.2-astra, high effort. Read `/mnt/Shared/HOUSE_RULES.md` and `/mnt/ForgeRealm/Project-Tensor/AGENTS.md` first.
This order is immutable. NO git writes, no subagents, no background waits. Every command under a `timeout` (30 minutes;
60 for a mutant run). **No deletes:** never `rm`, `rmdir`, `unlink`, `git clean`, `find -delete` or an inline delete
call; leave and list. **No GPU:** `CUDA_VISIBLE_DEVICES` empty; `forge-gpu-run` only with `FORGE_GPU_DRY_RUN=1
FORGE_GPU_RUN_LOG=/tmp/tv1r2f3_scratch/forge.log`. One CPU-busy job at a time under `nice -n 19`, each over 1 GB started
with `MemAvailable` at or above 12 GB; never start a systemd scope. Stop below 40 GB free on `/mnt/ForgeRealm` or 20 GB
on `/tmp`. Lean code: no explanatory comments; your CHANGELOG entry goes in the final message. **Wall:** 3 hours. The
remote is public: no personal names, no raw quotes, home paths as `$HOME/...`.

## Registration checklist (order-lint)

- **L01:** git (read-only), python3, pytest, patch and `forge-gpu-run` (dry run only); versions in
  `artifacts/tv1r2/f3/INSTRUMENTS_F3.txt`.
- **L03:** n/a (no share is gated).
- **L16:** the cheapest pass would loosen each judge until it passes. Excluded: P4 and P5 also require each judge to
  still reject its bad case, and GJ re-runs F2's controls.
- **L17:** n/a (no visual or experiential output).
- **L21:** `*.json` is git-ignored; the lead force-adds receipts after screening.
- **L34:** Codex fixes Codex's F2 judges; the confirm review is Claude (cross-model).
- **L41 / L47:** expected outcomes come from the reviewer's probe outputs (`probes/*.txt`).
- **L48 / L79:** staged lines run as written through the real `forge-gpu-run`; one dry run each (exit 78).
- **L56:** (a) tool slips go under Deviations: re-run and continue; (b) at most 3 repairs of your own scripts.
- **L58:** every CPU command runs with `CUDA_VISIBLE_DEVICES` empty.
- **L59:** the registration is this order's commit; the start record is the `SHIM-RUN` line of `logs/tv1r2_f3_r1.log`.
- **L64:** reads are this worktree, the tv1rev3 receipts, F2's named scratch inputs, and production (read-only git).
- **L67:** exports under `/tmp/tv1r2f3_*`, about 3 GB; free at sealing about 60 GB on `/`.
- **L74:** filter risk none (test-judge logic; no memory-safety or fault-injection material).
- **L76:** the lead writes nothing in the writable set while you run.
- **L114:** big jobs seat launched in a MemoryMax=14G scope; none needs systemd in the seat.
- **L118:** list every gate, line and test that reads the changed files, and say whether each is re-run.
- **L160:** new files listed by the seat (git status --porcelain -uall); lead re-runs GR and GJ on git archive of the
  lead's commit.
- **L162:** oracle the reviewer's probe outputs for the four judges, F2's controls for rejection; adaptations: none (probes
  copied unchanged); refusal order n/a.
- **All other lessons:** as answered in the F1 and F2 orders, unchanged.

## Done

Your final message is the report: each fix with file:line, GR's results per probe on both trees verbatim, GJ, the judge
verdicts, the staged lines with dry-run exits, deviations, the CHANGELOG entry, the patch path, and every file written
(`git status --porcelain -uall`, marked commit or scratch).
