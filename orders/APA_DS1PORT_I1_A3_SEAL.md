# APA-DS1PORT-I1 Amendment 3: finish G0 (seal and dry runs) with a waiting disk floor, mask process addresses in one refusal message, and route the harness's row writes through the engine (Codex Astra; no GPU)

Amends: `orders/APA_DS1PORT_I1_IMPLEMENT.md` (`7b74225b4`) with Amendments 1 (`d2304d40d`) and 2 (`fd6b6e3a2`). They stand
except where this amendment replaces them. This file is registered before the round resumes and is immutable.

YOUR WRITABLE TARGET is unchanged: `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1port`
with the order's writable set. No GPU.

## Why

Round 3 ported DS1 and built all nine exports (receipts `197d67aab`). G3, G7 and G8 pass on CPU. It stopped correctly at
the order's 40 GB NVMe floor, before G0's seal and the dry runs. It left two items open:
- the compact workspace dump's expected `TypeError` message carries process-local object addresses, so it differs
  even between two Build B runs;
- the copied model writes each new K row through a torch alias before the engine append, which the C7 binding refuses
  as an external revision.

## Amendment A3

- **A3.1, the NVMe floor (L164).** Before each write-heavy step, check free space on `/mnt/ForgeRealm`. Below 20 GB,
  wait: check again every 5 minutes for up to 3 hours, and stop only if it is still below 20 GB then. Record each wait.
  `/tmp` stays at a 20 GB stop. DELETE_ME frees about 144 GB from about midday.
- **A3.2, the address mask (L09).** For refusal messages only, replace each process-local address (`0x` followed by hex
  digits) with one token on both sides before comparing. The exception type and the rest of the message are compared
  exactly. Record the masked fields and the two-run Build B check that motivated it.
- **A3.3, C7 row writes.** In the copied model's pitched arm, each step's new row goes through the pitched append entry,
  the engine writer, not a torch alias write. That is an Amendment 2 call-shape adaptation: record it in
  `COPY_DEPS.json`. The row bytes, cases and expected values stay unchanged. The compact Build B arm keeps main's flow.
  Stage a device line that exercises a failed enqueue and recovery on the pitched entries, if round 3 has not.
- **A3.4, finish G0.** Complete the source-map cross-check, seal the manifest, and dry-run every staged line once
  (`FORGE_GPU_DRY_RUN=1`, exit 78, stdout recorded). Then report.
- **Unchanged:** everything else in the order and Amendments 1 and 2. The repair allowance restarts at 3. Wall: 7 hours
  from this dispatch.

## Mechanism & scope

- **Measures:** as the order.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1port/artifacts/apa_ds1port_impl/REPORT.md`
- **Exercises:** G0's seal and dry runs, the masked refusal comparison, the harness's pitched row writes, and everything
  the order exercises.
- **Does not cover:** as the order.
- **Operand census:** the refusal comparisons that carry addresses; the copied model's row writes.
- **Baseline isolation:** as the order: main `7a21f68e` is Build B.
- **Required evidence:** the order's, plus the disk-wait records, the mask record and the row-write adaptation.
- **Forbidden configuration:** masking anything but process addresses in refusal messages; changing a case, an
  expected value or B's compact flow; everything the order forbids.

## Registration checklist (order-lint)

- **L09:** the refusal-message mask covers process-local addresses (`0x` and hex digits) only, on both sides; types and
  the remaining text are compared exactly.
- **L16:** the cheapest pass would mask whole messages. Excluded: only addresses are masked.
- **L17:** n/a (no visual or experiential output).
- **L56:** the repair allowance restarts at 3.
- **L59:** the registration is this amendment's commit; the start record is the `SHIM-RUN` line of
  `logs/apa_ds1port_impl_r4.log`.
- **L67:** NVMe floor 20 GB with a wait (L164); `/tmp` 20 GB stop; builds already exist (11 GB), so this round writes
  manifests, receipts and dry-run records.
- **L74:** filter risk none (as the order).
- **L76:** the lead writes nothing in the writable set while you run.
- **L114:** big jobs seat launched in a MemoryMax=14G scope; none needs systemd in the seat.
- **L160:** new files listed by the seat (git status --porcelain -uall); lead re-runs G0's source-map match and G8's CPU
  lane on git archive of the lead's commit.
- **L162:** oracle as Amendment 2 (Build B observed for compact, the stated refusal order for pitched); adaptations as
  Amendment 2 plus A3.3's row-write route; refusal order as Amendment 2.
- **All other lessons:** as answered in the order and Amendments 1 and 2, unchanged.

## Rules

As the order. NO git writes. NO subagents. No background waits (the disk wait is a foreground check loop under a
`timeout`). No deletes (`/tmp` is exempt). No GPU. RED honesty. Read the order, the amendments and your round-3 report
first; continue from round 3's state.

## Done

The order's report, completed: G0 sealed, every staged line with its dry-run exit, the mask and row-write records.
