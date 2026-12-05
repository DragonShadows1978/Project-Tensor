# TV1 round 2 F3 Amendment 2: the NVMe floor waits instead of stopping (Codex Astra; no GPU)

Amends: `orders/TV1_R2_F3_JUDGE_FIXES.md` (`595b5a311`) and Amendment 1 (`ca79f7afb`). Both stand except where this
amendment replaces them. This file is registered before the round resumes and is immutable.

YOUR WRITABLE TARGET is unchanged: the TV1 order's writable set in
`/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_tv1r2`, plus `/tmp/tv1r2f3_*`. No GPU.

## Why

Round 2 stopped correctly at the registered storage check: `/mnt/ForgeRealm` had 38.70 GB free, under the order's 40 GB.
This round writes little on that disk (scripts and receipts); its exports go to `/tmp` on the root disk, which has
63 GB free. The NVMe is falling while other seats build, and DELETE_ME frees about 144 GB from about midday. A floor in
a running order should wait, not stop (lesson L164). The 40 GB floor was a lead default, not a need of this round.

## Amendment A2

- **A2.1, the NVMe floor (replaces the order's `/mnt/ForgeRealm` stop).** Before each write-heavy step, check free space
  on `/mnt/ForgeRealm`. Below 20 GB, wait: check again every 5 minutes for up to 3 hours, and stop only if it is still
  below 20 GB then. Record each wait in the ledger.
- **A2.2, `/tmp`:** unchanged (20 GB stop).
- **Unchanged:** everything else in the order and Amendment 1. The repair allowance restarts at 3. Wall: 3 hours from
  this dispatch.

## Mechanism & scope

- **Measures:** as the order and Amendment 1.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_tv1rev3/artifacts/tv1rev3/REPORT.md`
- **Exercises:** as the order and Amendment 1.
- **Does not cover:** as the order.
- **Operand census:** as Amendment 1.
- **Baseline isolation:** as the order.
- **Required evidence:** as Amendment 1, plus the disk-wait records.
- **Forbidden configuration:** writing below 20 GB free on either disk; everything the order forbids.

## Registration checklist (order-lint)

- **L16:** n/a beyond Amendment 1 (this amendment changes only the disk rule).
- **L17:** n/a (no visual or experiential output).
- **L56:** the repair allowance restarts at 3.
- **L59:** the registration is this amendment's commit; the start record is the `SHIM-RUN` line of
  `logs/tv1r2_f3_r3.log`.
- **L67:** NVMe floor 20 GB with a wait (L164), `/tmp` 20 GB stop; this round's NVMe writes are scripts and receipts,
  a few MB.
- **L74:** filter risk none (as the order).
- **L76:** the lead writes nothing in the writable set while you run.
- **L114:** big jobs seat launched in a MemoryMax=14G scope; none needs systemd in the seat.
- **L160:** new files listed by the seat (git status --porcelain -uall); lead re-runs the replays on git archive of the
  lead's commit.
- **All other lessons:** as answered in the order and Amendment 1, unchanged.

## Rules

As the order. NO git writes. NO subagents. No background waits (the disk wait is a foreground check loop under a
`timeout`). No deletes (`/tmp` is exempt). No GPU. RED honesty. Read the order, Amendment 1 and your round-2 report
first.

## Done

As Amendment 1.
