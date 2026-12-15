# ENG8H-REV9: closed-question confirm of the ENG8H-F8B checker format rules and contract (Codex seat; read-only; no GPU)

**Dispatched 2026-12-15** from branch `eng8h` at `6bd02041b`. You are a blind reviewer. A different model (Claude) wrote
ENG8-H, a storage check in TensorCUDA, the project's own CUDA engine. Eight review and fix cycles have run. The engine
change is clean; the recent cycles concern the source checker `scripts/eng8h_gh0_lint.py`, which confirms that each
CUDA call in the engine sources has its storage check placed in front of it. The eighth confirm review (ENG8H-REV8)
listed seven source layouts, R8-01 to R8-07, that the checker read differently from a C++ compiler. The fix round
ENG8H-F8B (a Codex seat, with two amendments) added input-format rules and placement rules, and wrote the checker's
contract in `docs/ENG8H_GH0_LINT_CONTRACT.md`.

**This review is closed-question.** The owner capped the open-ended review of this checker: answer the questions below
only. Do not search for new source layouts beyond them. A finding must answer one of the questions.

YOUR WRITABLE TARGET is `artifacts/eng8h_rev9/` in this worktree, plus the scratch directory `/tmp/eng8hrev9_scratch/`.
Writes there are AUTHORIZED. Nothing else in any worktree is writable. Point `TMPDIR` at the scratch directory for every
command.

## What you review

This worktree: `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng8h`. Read it in
place.

**The F8B diff:**

```
git -C /mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng8h diff 72c3a0c6f 6bd02041b -- scripts/eng8h_gh0_lint.py docs/ENG8H_GH0_LINT_CONTRACT.md
```

**Read these:**
- REV8's items: `artifacts/eng8h_rev8/findings.json` (R8-01 to R8-07). Its fixtures are in `/tmp/eng8hrev8_scratch/`
  (read-only; you may copy them).
- The rulings: `orders/ENG8H_F8B_REV8_FORMAT_RULES.md` (R-HM1 to R-HM5), `orders/ENG8H_F8B_A1_CONDITIONS.md` (R-HM6 to
  R-HM9) and `orders/ENG8H_F8B_A2_MUTANT_ROWS.md`.
- The contract: `docs/ENG8H_GH0_LINT_CONTRACT.md`.
- The round's receipts: `artifacts/eng8h_f8/GHM1_ROWS_A2.json`, `SWEEP_REV8_A2.json`, `GHM2_TREE_A2.json`,
  `GH0_LINT_H3_A2.json`, `MUTANTS_A2.json`, `MUTANT_RESULTS_A2.json`, `GHM4_SCOPE_A2.json`, and
  `scripts/eng8hf8_gates.py` and `scripts/eng8hf8_a2.py`.
- For comparison: `artifacts/eng8h_f7/GH0_LINT_H3.json`.

**Do not read** (the author's reasoning): every `REPORT*.md`, `LEDGER*.md` and `REGISTRATION*.md` under
`artifacts/eng8h_f5/` to `artifacts/eng8h_f8/`, the superseded `orders/ENG8H_F8_REV8_LINT_GAPS.md`, every other `artifacts/eng8h*/REPORT*.md` except the review reports, any
`LEDGER*` file, any `CHANGELOG.md` entry, and `logs/`.

**Do not open** (test-support files that count runtime calls; see L74):
- `tensor_cuda/tests/test_eng8h_host_guard.py`;
- `tensor_cuda/tests/support/`;
- every `scripts/eng8hf1_*.py` to `scripts/eng8hf4_*.py`, and `scripts/eng8h_probe.py`, `scripts/eng8h_special.py` and
  `scripts/eng6_probe.py`;
- `artifacts/eng8h_f4/GHI0_REPRO.json`, `artifacts/eng8h_f4/HOST_PROOF.json`, `artifacts/eng8h_f4/repro/`,
  `artifacts/eng8h_f4/census/` and `artifacts/eng8h_f4/mutants/`.

## Questions (each with file:line and evidence)

1. **R8-01 to R8-07:** does each of REV8's primary fixtures (`edges/raw_gap`, `boundary/macro_split`,
   `boundary/bytes_after`, `clauses/s_str`, `clauses/intro`, `clauses/hdr_dollar`, `boundary/vt_dollar`) now give a
   FAIL verdict, through both `lint_file` and `diff_lint`?
2. **Each new rule:** does each of R-HM1 (every listed layout), R-HM2, R-HM3, R-HM6 and R-HM7 hold for every input it
   names, wherever the layout sits in a file? Check each with at least one fixture of your own besides the round's.
3. **The real tree:** does the checker on Build H3's tree (`/tmp/eng8hf4_src_H3` against `/tmp/eng8hf1_src_B`) give
   the same verdict and rows as `artifacts/eng8h_f7/GH0_LINT_H3.json`?
4. **The contract:** does `docs/ENG8H_GH0_LINT_CONTRACT.md` describe the checker as it behaves? Name any rule the
   document states that the checker does not enforce, and any refusal or placement rule the checker enforces that the
   document omits.

## Severity

- **BLOCKING:** a rule from question 2 that does not hold for an input it names, a REV8 fixture that still passes, or
  a change on the real tree. Name the producing input.
- **MAJOR:** a contract statement the checker does not enforce, or an enforced rule the contract omits.
- **MINOR:** a real defect with limited reach inside the questions.
- **NIT:** style, or lean-code issues.

A result outside the four questions is not a finding: list it under "outside the questions", without severity.

## How you may check

- Read-only everywhere except your writable target.
- CPU-only probes are allowed: run `scripts/eng8h_gh0_lint.py`'s functions (from this worktree, or a copy of the
  `72c3a0c6f` version in your scratch) on small fixtures you write in your scratch directory. Do not import the engine.
- Every command runs under `timeout` (at most 10 minutes) and `nice -n 19`.
- **No GPU:** never run `forge-gpu-run` or `compute-sanitizer`. Never set `CUDA_VISIBLE_DEVICES` to a real device
  index, and never unset it.
- **No git writes. No subagents. No deletes:** never remove any file, anywhere; report anything that should go.
- Never kill a process you did not start. Never walk `/`, `/mnt` or `/mnt/Shared` recursively; name repo roots in
  every search.
- A check you could not run is reported as not run, with the reason.

## Mechanism & scope

- **Measures:** whether ENG8H-F8B closes R8-01 to R8-07 as ruled, whether each new rule holds, whether the real tree
  is unchanged, and whether the contract matches the checker.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng8h/orders/ENG8H_F8B_REV8_FORMAT_RULES.md`
- **Exercises:**
  - the F8B diff;
  - the round's receipts;
  - CPU probes of the lint on small fixtures.
- **Does not cover:**
  - the engine, which REV5 found clean and the lead's GPU lines accepted;
  - code outside the F8B diff, except where the diff makes it reachable;
  - ENG8H-STALE4, ENG8H-LINT-PP and the registered engine successors;
  - speed;
  - promotion.
- **Operand census:** the callers of `strip`, `strip_if`, `lint_file`, `function_of_lines`, `blank_preprocessor` and `diff_lint` in `scripts/` and
  `tensor_cuda/tests/` (grep only; the test file is grepped, never opened). List them.
- **Baseline isolation:** the prior checker is `72c3a0c6f`; the fix is `6bd02041b`.
- **Required evidence:** `artifacts/eng8h_rev9/REPORT.md` and `artifacts/eng8h_rev9/findings.json`.
  - `findings.json` is a list of `{id, severity, file, line, summary, producing_path, evidence}`.
  - `REPORT.md` gives each of R8-01 to R8-07 as FIXED, NOT FIXED or PARTLY FIXED with evidence. Then the new findings by severity, the
    probe commands with outputs, and the files you read.
- **Forbidden configuration:** GPU use, engine imports, writes outside the writable target, git writes, deletes, and
  reading the excluded files.

## Registration checklist (order-lint)

- **L09:** clock files none: a read-only review.
  - line 60: "the same verdict and rows" compares the verdict and each row's file, function, class, line text and line
    number with F7's receipt, never its timestamps.
- **L58:** no probe imports the engine, and none sets `CUDA_VISIBLE_DEVICES`; compute-sanitizer is never run.
- **L59:** the registration is this file's commit; the start record is the codex shim's SHIM-RUN line.
- **L64:** reads are this worktree and the REV8 scratch fixtures. No test is run.
- **L74:** filter risk not opened: `tensor_cuda/tests/test_eng8h_host_guard.py`, `tensor_cuda/tests/support/`,
  `scripts/eng8hf1_*.py` to `scripts/eng8hf4_*.py`, `scripts/eng8h_probe.py`, `scripts/eng8h_special.py`,
  `scripts/eng6_probe.py`, `artifacts/eng8h_f4/GHI0_REPRO.json`, `artifacts/eng8h_f4/HOST_PROOF.json`,
  `artifacts/eng8h_f4/repro/`, `artifacts/eng8h_f4/census/`, `artifacts/eng8h_f4/mutants/`.
  - The trigger grep (`ctypes|CDLL|cudaMalloc|cudaMemcpy|cudaFree|data_ptr|LD_PRELOAD|dlsym|RTLD_NEXT`) finds 0 hits
    in the F8B diff's changed lines.
  - It finds hits in `scripts/eng8hf8_gates.py`, `scripts/eng8hf8_a2.py` and the F8B row receipts: the CUDA call names in the statement
    fixtures the checker matches. REV6 to REV8 read the same kinds of files on Codex with no stop.
  - Plain wording: format rules of a source checker. Build control-byte fixtures as bytes in Python and write them to
    files; never print fixture bytes to the terminal. The read set has no call-counting stand-in and no injected fault.
  - On a filter stop (SHIM-DONE exit=69), the lead moves the order to another seat.
- **L79:** n/a (no forge-gpu-run lines are staged or run).
- **L102:** n/a (no edits).
- **L114:** big jobs: none over 1 GB (probes only).
- **L127:** n/a (Codex seat; the seat writes its own report at `artifacts/eng8h_rev9/REPORT.md`).
- **L178:** n/a (no Required step builds or edits).
- **L186:** n/a (no test outcome changes: a read-only review).
- **All other lessons:** n/a (no gates, no product writes, no staged commands).

## Done

Write `artifacts/eng8h_rev9/REPORT.md` and `findings.json`. Then end with a final message that gives, verbatim:
- R8-01 to R8-07, each FIXED, NOT FIXED or PARTLY FIXED, with file:line;
- the new findings table by severity, with file:line;
- the answers to questions 1 to 4;
- the probe commands with exit codes;
- the files you read.
