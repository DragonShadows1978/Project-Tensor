# ENG8H-F5 gate registration

Date 2026-12-15. Implement under R-HJ1 and R-HJ2. The immutable plan is
`orders/ENG8H_F5_REV5_LINT_CR.md`. The reference is
`7e04bb67ebd70ad76221ac711295c16c746bffe2`. The pre-edit worktree lint has
the same bytes. The worktree HEAD is `89074cda33a47d8a46bcb8cebc28f6e48d1481a7`.

| Gate | Inputs and acceptance |
|---|---|
| GHJ0 | Before editing, run the reference lint's `diff_lint` on the review's original `cr/{base,new}` trees in `/tmp/eng8hrev5_scratch`. GNU diff -U0 adds lines 2 and 5 in `kernels.cu`. Record both rows and require zero FAIL rows. Also record the exact pre-edit `space` and `ff` rows and the LF statement control for GHJ1. |
| GHJ1 | Require `other_op / FAIL_unclassified` on `  if (other.numel() > 0)` in the original CR fixture. Compare the ordered (function, class, line text) rows exactly for the review's space and form-feed cases against GHJ0. Both must fail on the same conditional. |
| GHJ1 CRLF control | Convert all LF terminators in both sides of the two-function fixture to CRLF, keeping both embedded CRs. Compare both added rows by position, function, class and line text with the LF-arm rows, discounting exactly one terminal CR per CRLF added line. Also compare the space control with and without CRLF terminators using the same rule. |
| GHJ1 statement control | In `tensor_cuda/src/statement.cu`, place a single CUDA copy statement after a line comment. It is an addition at line 3 under GNU diff -U0. Insert a bare CR into that preceding comment and require the fixed lint's call site and statement line to agree with GNU diff. Compare the no-CR row exactly with its pre-edit reference. |
| GHJ2 H3 | Run the fixed lint CLI on the F4 receipt's `/tmp/eng8hf4_src_H3` and `/tmp/eng8hf1_src_B` inputs. Compare the verdict, the ordered diff rows (file, function, class, line text), and all statement rows. |
| GHJ2 F4 rows | Run the lint's parser on all 14 recorded `diff_text` cases and compute each verdict using the registered outputs from F4. Run `diff_lint` on all 7 existing F4 case trees against the F4 base. Each case keeps its F4 verdict. |
| GHJ2 test | Run only `tensor_cuda/tests/test_eng8h_host_guard.py::test_source_every_statement_guarded` with `PYTHONPATH=tensor_cuda/build-eng8h/H3/pkg`, once with `CUDA_VISIBLE_DEVICES=99` and once with it empty. Each must report exactly one pass. Disable pytest cache writes and put any pytest temporary files under scratch. |
| GHJ3 | After the passing fixed run, revert only the source-map read to universal newlines in a copy under `/tmp/eng8hf5_mut`. Write MUTANTS.json before the mutant run. Require the GHJ1 bare-CR assertion to fail and zero FAIL rows in the mutant's bare-CR lint output. |
| GHJ4 | Verify the tracked patch against the reference is exactly the two source-read edits and their code-site citations. Compare before and after HEAD, status entries and `git diff 7e04bb67e -- tensor_cuda`. Account for all writes, no GPU use, no git writes and no deletes outside scratch. |

All gates are exact. Any gate failure is RED. Compare receipt data without
clock fields. Run sequentially at niceness 19, with explicit timeouts, bytecode
writes disabled, and CUDA visibility set to 99 except for the empty test lane.
The disk floors are 25 GB on ForgeRealm and 20 GB on the root disk.
