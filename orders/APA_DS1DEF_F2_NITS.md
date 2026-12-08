# APA-DS1DEF-F2: one fix for REV2's NITs: three CPU witnesses and three comment removals, proven not to change the built module (Codex; no GPU)

Follows: REV2 (order `9b868c7bb`, report `artifacts/apa_ds1def_rev2/REPORT.md`, `346829228`) on F1 (`a3b0a3ac0`, GPU
`833c4745b`). Under the house rule, NITs get one fix and close with no re-review. Registered before the seat starts;
immutable. ID: APA-DS1DEF-F2, on branch `ds1def` from `346829228`.

## Lead rulings on REV2

REV2 found every REV1 finding fixed as ruled, and no BLOCKING, MAJOR or MINOR defect in F1's fix diff.

| REV2 item | ruling |
|---|---|
| NIT-A: `generation` has only a harness reader | no change: it is the publication witness read by the registered GPU lifecycle line (`session_gpu.py:191`) |
| NIT-B: X4, X6 and X9 survive | fix: F2.1 |
| NIT-B: X5 survives | no change: REV2 notes it is unreachable through the public API |
| NIT-C: comments at `test_apa_ds1def_host.py:376`, the second half of `:333-334`, and `packed_launcher.cuh:101` | fix: F2.2 |
| Q-1: session rotation prefetch covers head 0's visible rows only when S < capacity | not a defect for promotion: speed only, no effect on bits or memory, and the consumer-capacity speed cells pass (upper95 at most 1.166). A registered follow-up A/B (all heads' pitched rows against the current behaviour) goes to the register. No change in F2. |

YOUR WRITABLE TARGET is `tensor_cuda/tests/test_apa_ds1def_host.py` and `tensor_cuda/src/apa_spo/packed_launcher.cuh`
(comment removal only); a fresh P rebuild under `tensor_cuda/build-ds1def/r4/P/` (P only); receipts under
`artifacts/apa_ds1def_impl/f2/`; scratch under `/tmp/ds1def_f2_*`. Edits, the build and CPU runs are AUTHORIZED there.
Everything else is read-only.

## Preflight

- creates: /tmp/ds1def_f2_scratch/

## Fixes

- **F2.1, witnesses.** Add CPU tests to `test_apa_ds1def_host.py`, each with an exact message and a zero-call count
  through the production ENG3 counter:
  - heads=5, kv_heads=2 refused by the divisibility clause alone (kills X4);
  - a query that is 8-byte aligned but not 16-byte aligned passes the alignment check and reaches the device query
    (kills X6);
  - on a build without packed EB3, a wrong scale gives the scale refusal, not the packed-build refusal, which matches
    `refusal_order.construction` (kills X9).

  Register X4, X6 and X9 as REV2 described them, before running them, and show each one killed.
- **F2.2, lean code.** Remove the three comments NIT-C names. Do not add any other comment. In `packed_launcher.cuh`,
  replace the comment line with an empty line, so no line number moves.

## Gates (CPU only)

- **G-F2a:** a plain production run of the session test on the export of the r4 P build passes every test, with no
  skips and no caller-set preload.
- **G-F2b:** X4, X6 and X9 are each killed by their new test, and M1 to M13 and the earlier registered mutants stay
  killed (`scripts/apa_ds1def_mutants.py`).
- **G-F2c:** with comments and whitespace stripped (a C/C++ tokenizer such as `cpp -fpreprocessed -dD -E`, or an
  equivalent tokenizer you name), `packed_launcher.cuh` at F2 equals `a3b0a3ac0`'s token for token, and its line count
  is unchanged.
- **G-F2d:** the r4 P module and F1's r3 P module have identical normalized SASS for every function (R9's M4 method),
  and identical disassembly of every host code section (`objdump -d --no-show-raw-insn`, normalized for addresses and
  build paths as R9 does). Any difference is RED: report it, with the differing symbols.

## Mechanism & scope

- **Measures:** whether three NIT fixes land with the product's compiled behaviour unchanged, so F1's GPU evidence still
  covers the module.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1def/orders/APA_DS1DEF_F1_FIXES.md`
- **Exercises:** the session test, the mutation script, one P rebuild, the token comparison and the module comparison.
- **Does not cover:** Q-1's A/B (a later order); GPU runs; any harness change; promotion.
- **Operand census:** the readers of `test_apa_ds1def_host.py` (G7's CPU lane in `scripts/apa_ds1def_cpu.py`, the
  mutation script) and of `packed_launcher.cuh` (`grep -rn "packed_launcher.cuh" tensor_cuda/src tensor_cuda/tests`).
  List them.
- **Baseline isolation:** B is main `6010c96e`; F1 is `a3b0a3ac0`.
- **Required evidence:** under `artifacts/apa_ds1def_impl/f2/`: the patch against `a3b0a3ac0` and its sha256, the
  build record, the four gates' receipts, the mutant receipts, the report, the CHANGELOG entry and every file written.
- **Forbidden configuration:**
  - any change to product logic;
  - any edit to a file outside the writable target;
  - any new comment;
  - GPU use;
  - git writes;
  - deletes.

## Registration checklist (order-lint)

- **L09:** clock files none: the gates compare tokens, SASS text and disassembly, normalized for addresses and build
  paths.
- **L16:** a cheap pass would delete code with the comments. Excluded: G-F2c compares the stripped tokens against
  `a3b0a3ac0`, and G-F2d compares the module.
- **L38:** existing tests stay frozen; only the new session test file changes.
- **L59:** the registration is this file's commit; the start record is the `SHIM-RUN` line of `logs/apa_ds1def_f2.log`.
- **L67:** one P build under `tensor_cuda/build-ds1def/r4/P/`, about 3 GB. Free space: 80 GB on
  `/mnt/ForgeRealm`. The order's 40 GB stop holds.
- **L114:** the build runs in the seat's MemoryMax=14G scope; none needs systemd in the seat.
- **L164:** floors guard the build (12 GB MemAvailable). On a miss: wait 30 min in 60-second steps, then STOP.
- **L167:** the product files and the P build: grep `grep -n "patch_sha256\|module_sha256" scripts/apa_ds1def_*.py`.
  Changed: the patch and the r4 P build record. Unchanged: the F1 seal and its GPU receipts. F2 does not re-seal; the
  GPU evidence carries over only if G-F2d passes.
- **L79:** n/a (no forge-gpu-run lines are staged or run).
- **L56:** (a) tool slips go under Deviations: re-run into a fresh path and continue. (b) At most 2 repairs of your own
  scripts. A gate FAIL stops. The STOP list is the free-space stop, the wall and a gate FAIL.
- **All other lessons:** as answered in the F1 order, unchanged.

## Rules

Codex gpt-6.2-sol, xhigh effort. Read `/mnt/Shared/HOUSE_RULES.md` and `/mnt/ForgeRealm/Project-Tensor/AGENTS.md`
first. NO git writes. NO subagents. No background waits. No deletes (`/tmp` is exempt). No GPU: every command runs
with `CUDA_VISIBLE_DEVICES` empty. Lean code. Prior Art Directive. RED honesty. This order is immutable.
**Ceiling:** 2 hours. Your final message is the report; also write `artifacts/apa_ds1def_impl/f2/REPORT.md`.

## Done

Under `artifacts/apa_ds1def_impl/f2/`: the three tests and three removals with file:line, the four gates with commands
and exits, the mutant kills, deviations, the CHANGELOG entry and every file written.
