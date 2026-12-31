# ORDER ENG-DNPF1-REV2: confirm review of the fixes to the blind review's findings

Serves GRM's ranked list **line 1, "the first word"**. A confirm review: it covers only the fix diff and the previous
review's findings. You review; you write no code.

## What to review

- **The fix diff:** `git diff 610ef55ba 62ac17329 -- tensor_cuda/src/kernels.cu tensor_cuda/tensor_cuda/__init__.py
  tensor_cuda/tensor_cuda/quant.py` in this worktree (46 insertions, 14 deletions). Nothing else.
- **The previous review:** `artifacts/dnpf1_rev1/REVIEW.md` (commit `950a933c4`): F1 (minor) operands on different
  CUDA devices reach the launch; F2 (nit) shape refusals do not name the operand; F3 (nit) shapes undocumented and two
  prior-art placeholders; F4 (nit) the memo's lock held across the first scipy import, unsafe across a fork.
- **The lead's rulings for the fixes:**
  - F1: both `gated_delta_step` and `gated_delta_prefill` refuse, before any allocation or launch, two CUDA operands
    whose `device.index` differ, naming the op and the operands. Operands of different device types (host and CUDA)
    are left to the existing host-storage refusal, whose message must stay byte for byte as before
    (`"<op>: <name> must be a CUDA tensor (got host storage)"`).
  - F2: in `gated_delta_prefill` only, each extent and shape refusal names its operand and gives the actual and the
    expected shape. `gated_delta_step`'s messages are unchanged.
  - F3: the wrapper's docstring stays one line and gives the shapes; the two placeholders carry the verified citation.
  - F4: a forked child gets a fresh, unlocked lock and keeps the inherited cache; `_norm_ppf`'s values and its
    once-per-p rule are unchanged.
  - No arithmetic changes anywhere.

## What to report

For each of F1 to F4: fixed, not fixed, or fixed with a new defect, with file:line. Then any new defect the diff
introduces, with file:line, a concrete input that shows it, and a severity (blocking: wrong results, a broken
contract above, memory unsafety, a skippable refusal, or a change to the arithmetic; minor: a real defect with no wrong
result in range; nit). A blocking finding names its producing path. Do not report on code outside the diff, except
where the diff makes an existing line wrong.

## Mechanism & scope

- **Measures:** whether the fix diff closes the four findings without a new defect, by reading.
- **Mechanism doc:** none (a confirm review of a diff; the op is documented at kernels.cu:9625-9646)
- **Exercises:** the fix diff, read against the rulings above.
- **Does not cover:** anything outside the fix diff; GPU runs; GRM's port; promotion and install.
- **Operand census:** the fix diff and the two ops' refusal paths it touches.
- **Baseline isolation:** the diff is against `610ef55ba`, the commit the first review read.
- **Required evidence:** the final message.
- **Forbidden configuration:** any write, build, GPU run or git write.

## Done when

You have read the whole fix diff, and each of F1 to F4 has a verdict.

## Done

Your final message is the review: the four verdicts, any new findings in the form above, then one line, "blocking: N,
minor: N, nit: N".

## Where to work

**Seat:** a Claude Opus seat. Read-only: write nothing anywhere, build nothing, run no GPU work. Read-only `git`
(`diff`, `show`, `log`) in this worktree is allowed. No subagents. Never walk `/`, `/mnt` or `/mnt/Shared`.

The worktree is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_dnpf1`.

**Rules:** write as if public (no personal names; home paths as `$HOME/…`). No deletes. Never kill a process you did
not start.

## Registration checklist (order-lint)

- **L21:** write as if public, as stated.
- **L44:** every finding names file:line in the diff.
- **L56:** the STOP list: any need to write a file or run GPU work.
- **L60:** the review covers the two ops' changed refusal boundary: device type and index, extents, shapes, and the
  order in which the refusals fire.
- **L119:** n/a (the diff is product code; the finding rule is stated under "What to report").
- **L127:** a Claude seat: the final message is the review; the lead files it at `artifacts/dnpf1_rev2/REVIEW.md`.
- **ID reuse:** `dnpf1_rev2` and `ENG-DNPF1-REV2` are new.
- **L01, L04, L16, L25:** n/a (a read-only review: no instruments, rates, gates or identity lines are run).
- **All other lessons:** n/a (a read-only confirm review with no gates, runs or writes).
