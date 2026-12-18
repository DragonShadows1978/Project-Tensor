# ENG8H-F8B implementation ledger

- Read the local house rules, Project-Tensor AGENTS.md, the named F7 mechanism order, REV8's report and findings, and the inherited registration, mutant table, GHM0 receipt and runner. The replay exercised the source checker named by the mechanism. The superseded F8 order stayed unread.
- `diff --version` gave GNU diffutils 3.10. `python3 -B -P -m pytest --version` gave pytest 9.0.2. The required `CUDA_VISIBLE_DEVICES` grep exited 1 with zero matches. The starting disk check showed 39 GB on ForgeRealm and 58 GB on root. The baseline blob and worktree checker matched by `cmp`.
- Wrote `REGISTRATION_F8B.md` before rerunning GHM0. The inherited `REGISTRATION.md` and `GHM0_REPRO.json` stayed immutable. The rerun extended the evidence from both and used the `repro` and `fixture` functions from the inherited `scripts/eng8hf8_gates.py`. `MUTANTS.json` remains the registered mutation table. Mutation execution did not start.
- `GHM0_REPRO_F8B.json` records seven PASS results and matches the inherited baseline and source hashes, verdicts and complete rows. The baseline replay used only CPU, `CUDA_VISIBLE_DEVICES=99`, `nice -n 19` and a foreground timeout.
- `R_HM4_CONTRACT_BLOCKER.json` matches REV8's complete `edges/else_if` rows. Observed source checker output credits LF 2 for the call on LF 3. Reading the C++ control flow yields the counterexample with `bytes` and `mode` nonzero. The source pair contains no NUL, VT, FF, splice or directive. The diff arm gives `guard_statement` in a unified hunk. R-HM1 to R-HM3 therefore leave that false PASS in place. The L35 stop applies because R-HM4 requires a refusal rule for this limit and R-HM5 disallows adding it.
- Stopped checker work before any edit or after-run. Collected the grep-only operand census and final read-only scope evidence. `CHECKER.diff` is empty. No product, test or build writes, GPU work, git writes or deletes.

## Prior art

McKeeman's *Differential Testing for Software* (1998) supplies the paired comparison pattern inherited from the F8 runner. This seat replayed that comparison and applied the order's refusal clauses to REV8's conditional fixture. ISO C++17 (2017) [stmt.if], [lex.phases], [cpp.pre] and [cpp.include], GNU diffutils binary detection (3.10, 2023), and MISRA C (1998) are leads for the control-flow reasoning and the ordered source subset. No checker code changed, so there are no new code sites to annotate. External references unverified — lead to check “McKeeman 1998 differential testing”, “C++17 stmt.if else branch”, “C++17 translation phases preprocessing directives header name”, “GNU diffutils binary files” and “MISRA C 1998 restricted subset”.

## Deviations

- The first report verification exited 1 with `AssertionError` at line 22. Normal Git status omits the ignored `GHM4_SCOPE.json` receipt. Checked the files and the ignored-path listing, then reran report verification into fresh scratch as `VERIFY_REPORT.txt`. No gate was rerun and no acceptance criterion changed.
