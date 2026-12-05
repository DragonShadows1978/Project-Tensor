# DS1PORT-T1: production tests for DS1's entries (REV2 F02; tests only, no product change) (Codex)

Follows: APA-DS1PORT-REV2 (receipts `55f8db686`, lead disposition `artifacts/ds1portrev2/LEAD_DISPOSITION.md`).
Tree: the ds1merge branch at your start (record HEAD); its engine paths equal the promotion tree `49f53e558`.
ID reuse: none

YOUR WRITABLE TARGET is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1merge`, limited to:
- the new test file `tensor_cuda/tests/test_apa_ds1_pitched.py`;
- `tensor_cuda/tests/test_apa_p1f1_cpu.py`, only the R9 loader loop (`:300-310`) and the R9 assertions on its result;
- the new folder `artifacts/ds1t1/` (receipts) and scratch under `/tmp/ds1t1_*`.
Writes there are AUTHORIZED. **Read-only:** everything else, including all product code, every other test, the build
products under `tensor_cuda/build-ds1merge/`, and the ds1port worktree (DS1's mutant builds).
**Searching:** never walk `/`, `/mnt` or `/mnt/Shared` recursively.

## Preflight

- creates: /tmp/ds1t1_scratch/

## What to write

REV2 found that no production test calls any of DS1's entries (DS1PR2-F02). Add these:

1. **R9 stubs.** The R9 loop in `test_apa_p1f1_cpu.py` also calls `apa_eb3_pitched` and `apa_eb4_pitched` on the
   non-packed loader. It asserts the exact R9 message for each, and that neither name is in `__all__`.
2. **`test_apa_ds1_pitched.py`**, collected by the default production run. It skips at module level without a CUDA
   device or without the packed build (`tc._spo2 is None`), in the way existing packed GPU tests do.
   - **Pitched against compact, bitwise:** `apa_eb3` and `apa_eb4` against `apa_eb3_pitched` and `apa_eb4_pitched`,
     both carries (`partition`, `row`). Cover at least the two geometries of REV2's witness w1
     (`artifacts/ds1portrev2/gpu/w1_merged_pitched.py`), plus one case where the K, V, VI, VS and codes allocations
     all have **different capacities**, so every row stride is distinct, with a non-finite or large tail beyond S.
   - **The pitched append:** after `ApaSpq1Workspace.append_pitched`, codes and scales over `[0, S)` equal the
     compact workspace's, bitwise, and K's rows beyond S are untouched. Include S where the last appended row is the
     last row of a chunk.
   - **Refusals on real CUDA operands:** A6.3's three (`valid_rows` omitted, `tq=False`, the old no-rows positional
     form), each with its exact message or type, and each leaving K, codes and scales unchanged (bytes and
     `revision`).
   - Plain operands only: no CUDA-call counters, no hand-built device metadata, no preloaded libraries.
   - Lean code: no comments that explain or justify; a one-line docstring at most.

## Gates

- **G1, CPU.** The default production run of `tensor_cuda/tests` on the after packed module
  (`tensor_cuda/build-ds1merge/products/packed/`, sha256 `4766cc2e54dac4f868d02edea584284c88bafc2ca02111bb7355205871de6d21`)
  and the non-packed module (`.../nonpacked/`, sha256
  `feefab74d637f71f6e4315fae38511c0d7b0b93433b1993367df751dc1fec127`), with CUDA hidden. The changed R9 test passes on
  both. The new file collects and skips at module level.
- **G2, the merged-tree CPU comparison.** TV1's comparison, as DS1PORT-M1 round 2 ran it
  (`artifacts/ds1merge/r2/CPU_COMPARE.command`). The before arm is round 2's (`artifacts/ds1merge/r2/CPU_BEFORE.json`,
  sha256 in `HELD_BACK_M1_R2.tsv`, reused). The after arm is a fresh run on a git archive of your final tree (an
  uncommitted export with your two files laid over HEAD's archive, sha256 listed).
  - **Pass rule:** every error list is empty, except that `unexpected` and `collection_changes` may list only IDs of
    `test_apa_ds1_pitched.py`. Each such ID is after-only and skipped at module level on the CPU.
- **G3, the mutant check (CPU part).** In a scratch copy of the package with the `apa_eb3_pitched` stub line removed,
  the R9 test fails on its assertion. Do the same for `apa_eb4_pitched`.
- **G4, GPU lines staged, not run:**
  - one line runs `test_apa_ds1_pitched.py` on the after packed module; it must pass;
  - five lines run it on DS1's stride mutants `MD1` to `MD5`, from their export trees in the ds1port worktree
    (`tensor_cuda/build-ds1port/MD<n>/export`, modules pinned by the sha256 in that worktree's
    `artifacts/apa_ds1port_impl/BUILD_MD<n>.json`). Each must fail on a bitwise-identity or append-equality assertion,
    not on import, collection or a skip.
  - The new test file must therefore use only entries present in DS1's own build.
  - Form of each line: `forge-gpu-run --min <n> --max 540 --label ds1t1-<id> -- timeout <s> ...` from the worktree root,
    with a `forge-gpu-lease-check --require-held` check before any engine import, and output under its own new folder
    (refusing an existing one).
  - Dry-run each with `FORGE_GPU_DRY_RUN=1 FORGE_GPU_RUN_LOG=/tmp/ds1t1_scratch/forge.log` (exit 78).
  - Prove each line on the host with CUDA hidden: the lease-side code reaches pytest, and the file skips at module
    level. Record the module each line imports (path and sha256).
- **G5, test reads.** Under `strace -f -e trace=openat`, from a git archive with your two files laid over it, the new
  and changed tests read no untracked file.

**Registered acceptance:** your part passes when G1 to G5 pass. The round is accepted when the lead commits it, its L160
passes, and the lead's G4 GPU lines give their registered outcomes (pass on the promotion module; fail on each of MD1 to
MD5 on an identity or equality assertion).

## Mechanism & scope

- **Measures:** whether production's suite now exercises DS1's pitched entries and stubs, and whether the new GPU test
  detects DS1's five registered stride and capacity mutants.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1merge/artifacts/ds1portrev2/REPORT.md`
- **Exercises:** the R9 loader on both builds; the new GPU test file (host collection here; GPU by the lead); TV1's
  CPU comparison on the merged tree with the new tests.
- **Does not cover:** product code (unchanged); DS1's timing (A15); the install.
- **Operand census:** the entries the new tests call: `ApaSpq1Workspace` (and its `append_pitched`), `apa_eb3`,
  `apa_eb4`, `apa_eb3_pitched`, `apa_eb4_pitched`, `apa_eb2b_quantize`, `_spo2.packed_append_pitched`; their
  signatures in `tensor_cuda/tensor_cuda/__init__.py` and `tensor_cuda/src/bindings.cpp` (REV2 Q1 and Q4).
- **Baseline isolation:** before = production main `2ae7d04ff` with its installed engine (round 2's before arm); after =
  your tree with the after packed module.
- **Required evidence:** the test diff; G1 to G5 receipts with commands and exits; the staged GPU lines with dry-run
  exits and host proofs; the final report.
- **Forbidden configuration:** any product edit; any test edit outside the two files; any GPU use; git writes; deleting
  anything.

## Machine rules

At most one CPU-busy process at a time at `nice -n 19`. The lead launches you in a `MemoryMax=14G` scope; start each
suite run (over 1 GB) only with `MemAvailable` at or above 12 GB. Every command under a `timeout` (30 minutes per suite
arm). **Ceiling:** 3 hours.

## Registration checklist (order-lint)

- **L01:** git (read-only), python3, pytest, strace, bwrap and `forge-gpu-run` (dry run only), with versions in
  `artifacts/ds1t1/INSTRUMENTS.log`.
- **L09:** identity here is TV1's per-ID outcome comparison, as round 2. clock files none: durations and run records
  masked by key as TV1's comparator does; G4's GPU identity assertions compare device outputs bitwise, no masks.
- **L16:** the cheapest pass is a GPU test that cannot fail (equal strides everywhere, or a skip that always fires).
  Excluded: the distinct-capacity case, and G4's five mutant lines, which must each fail on an identity or equality
  assertion.
- **L17:** n/a (no visual or experiential output).
- **L21:** `*.json` is git-ignored; the lead force-adds receipts after screening.
- **L34:** seat Codex gpt-6.2-sol (workspace-write: no GPU, no ptrace beyond strace of its own children, no sockets);
  socket cases: none (round 2 ran the suite in this sandbox) -> none.
- **L38:** the R9 test's assertions on the loader's result are the only inherited pins this order changes; census
  every read of that result in the file before editing.
- **L48 / L79:** each staged line runs as written from the worktree root through the real `forge-gpu-run`; dry runs
  exit 78 with no lease. L79 budget: every staged line has --min <= --max 540 - margin 30 (dry-run budget 510 >= min).
  L79 (run time): each line --min covers its run (a pytest of one file, under 2 minutes at w1's sizes; basis: REV2's
  witness at the same sizes) -> the seat sets --min and records the basis; retry on 75/76 only, receipts moved aside
  by the lead. L79 (host proof): G4's host proofs. L79 (lease side): 6 lease-side paths run from the sealed argv with
  CUDA hidden -> G4 receipt; stand-ins: `forge-gpu-lease-check` only.
- **L56:** slips: record, re-run into a fresh path, continue. Harness exceptions before any gate judges data: up to 2
  repairs, each ledgered. A gate FAIL stops. The STOP list (a gate FAIL, the ceiling) is exhaustive.
- **L59:** the registration is this order's commit; the start record is the `SHIM-RUN` line of `logs/ds1t1.log`.
- **L74:** filter risk: plain operands only (no counters, preloads or hand-built device metadata), so none expected.
- **L76:** the lead writes nothing in the writable set while you run.
- **L103:** each GPU line pins its module by sha256 and refuses another; the after module is round 1's
  (`artifacts/ds1merge/PRODUCTS.json`), the mutants are DS1's records.
- **L114:** big jobs seat launched in a MemoryMax=14G scope; none needs systemd in the seat.
- **L160:** the lead replays G2's comparison on a git archive of the committed round.
- **L164:** floors guard suite runs (jobs over 1 GB); on miss: wait in 60-second steps up to 30 minutes, then STOP.
- **L167:** n/a (no sealed record is changed; DS1's mutant records are read only).
- **L174:** TV1's comparator reads after-only IDs of a new file as `unexpected` (ENG7-M1, `4690de97`, did the same with
  ENG7's 12 new IDs) -> G2's pass rule names them.
- **L19:** operands are seeded random draws (as w1, seed recorded), never constant arrays, apart from the tail beyond S.
- **L41:** reach is shown by G4 itself: each mutant line must fail on an identity or equality assertion of the path its
  mutation changes (MD1 to MD4: EB4 pitched strides and capacity; MD5: the pitched pack's last row).
- **L47:** the refusal messages are taken from REV2's receipts (`artifacts/ds1portrev2/REPORT.md`, w1's `want` table)
  and checked by the lead's GPU line.
- **L58 / L125:** G1 to G3 run with CUDA hidden; every staged GPU line checks the lease before importing the engine.
- **L162:** oracle the compact entries on the same module for the pitched EB3/EB4 entries and the pitched append;
  adaptations none (no copied harness); refusal order valid_rows omitted, tq=False, no-rows positional (each checked
  alone).
- **All other lessons:** n/a (no timing, no gain gate, no visual output, no derived expectation beyond the cited
  receipts).

## Rules

Read `/mnt/Shared/HOUSE_RULES.md` and `/mnt/ForgeRealm/Project-Tensor/AGENTS.md` first. NO git writes. NO subagents. No
background waits. No deletes (`/tmp` is exempt). No GPU. Never walk `/` or `/mnt` recursively. Never kill a process you
did not start. Lean code. Prior Art Directive. RED honesty. This order is immutable.

## Done

Your final message: the test diff, G1 to G5 with commands, exits and verbatim summaries, the six staged GPU lines with
dry-run exits and host proofs, the changelog line for `tensor_cuda/CHANGELOG.md` (the lead appends it at merge), and
prior art.
