# APA-DS1PORT-I1 Amendment 4: the pitched append takes the new rows and writes them itself, then re-seal (Codex Astra; no GPU)

Amends: `orders/APA_DS1PORT_I1_IMPLEMENT.md` (`7b74225b4`) with Amendments 1 to 3. They stand except where this
amendment replaces them. This file is registered before the round resumes and is immutable.

YOUR WRITABLE TARGET is unchanged: `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1port`
with the order's writable set. No GPU.

## Why

Round 4 sealed G0 and dry-ran all 348 lines (receipts `d705a48e1`), but C7 is RED. DS1's design has the caller write
each new K row into the capacity buffer, and the engine then packs it in place. C7, as ruled, refuses any revision of
the bound storage that the engine did not produce. And `append_pitched` has no operand for a new row: it copies only
the prefill at offset zero. So the 90 model lines cannot run. The gap comes from the lead's C7 ruling.

## Amendment A4

- **A4.1, the pitched append (completes C7).** Extend the pitched append entry to take the new rows as an operand
  (`rows`, shaped `[B, KVH, n, D]` with the workspace's dtype and the operand device). The engine:
  1. checks them, with refusals in Amendment 2's order: main's operand checks first, then the pitched descriptor
     checks, with `S + n` at most the capacity;
  2. writes them into the backing buffer at rows `[S, S + n)` on the operand device under A1.2's device rule;
  3. packs them;
  4. advances S and the revision only after a successful enqueue, as C2 says.
  An external write to the bound storage stays refused, as C7 says. The prefill binding at offset zero is unchanged.
  The compact entries stay exactly as on main.
- **A4.2, the copied model.** Its pitched arms pass each step's new K row (and V where the route needs it) through
  this operand. A3.3's adaptation stands, now bound against the extended entry. Compact Build B keeps main's flow.
- **A4.3, gates.**
  - Add CPU refusal cases for the new operand: shape, dtype, device, and one row past capacity, each refused before
    any write with zero CUDA calls.
  - Add a staged device case: append n = 1 and n = 3 rows at several S, including S at a tile boundary, compared bitwise
    with Build B's compact flow on the same bytes.
  - Register mutant MD6 (the write lands one row early, at `S - 1`). It must be killed by that case and by G4's logit
    lines.
- **A4.4, rebuild and re-seal.** Rebuild P and every build that includes P's sources, from exports. Re-run G3, G7 and G8
  CPU on P. Re-seal G0, and dry-run every staged line once (exit 78), the 90 model lines included.
- **Unchanged:** everything else in the order and Amendments 1 to 3 (the 20 GB waiting floor, the address mask, the
  device rule). The repair allowance restarts at 3. Wall: 7 hours from this dispatch.

## Mechanism & scope

- **Measures:** as the order; this amendment completes C7's append path.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1port/artifacts/apa_ds1port_impl/REPORT.md`
- **Exercises:** the extended pitched append, its refusals, the copied model's row path, MD6, the rebuilds, the CPU gates
  and the re-sealed lines.
- **Does not cover:** as the order.
- **Operand census:** every caller of the pitched append (grep, file:line); the 90 model lines.
- **Baseline isolation:** as the order: main `7a21f68e` is Build B.
- **Required evidence:** the order's, plus the new refusal cases, the append case, MD6's registration, and the re-seal
  with dry-run exits.
- **Forbidden configuration:** a pitched append that accepts an external write to bound rows; a change to a compact
  entry; everything the order forbids.

## Registration checklist (order-lint)

- **L16:** the cheapest pass would let the caller write rows and skip the revision check. Excluded: external writes stay
  refused, and MD6 must be killed.
- **L17:** n/a (no visual or experiential output).
- **L32:** the capacity buffer fills exactly at `S + n = capacity` and refuses one row past it, before any write.
- **L41:** MD6's reach is shown by the append case and G4's logit lines.
- **L56:** the repair allowance restarts at 3.
- **L59:** the registration is this amendment's commit; the start record is the `SHIM-RUN` line of
  `logs/apa_ds1port_impl_r5.log`.
- **L67:** NVMe floor 20 GB with a wait (L164); `/tmp` 20 GB stop; rebuilds replace existing build trees (about 11 GB).
- **L74:** filter risk none (as the order).
- **L76:** the lead writes nothing in the writable set while you run.
- **L114:** big jobs seat launched in a MemoryMax=14G scope; none needs systemd in the seat.
- **L160:** new files listed by the seat (git status --porcelain -uall); lead re-runs G0's source-map match and G8's CPU
  lane on git archive of the lead's commit.
- **L162:** oracle as Amendment 2; adaptations as Amendment 2 plus A4.2's row operand; refusal order as Amendment 2,
  applied to the new operand.
- **All other lessons:** as answered in the order and Amendments 1 to 3, unchanged.

## Rules

As the order. NO git writes. NO subagents. No background waits. No deletes (`/tmp` is exempt). No GPU. RED honesty. Read
the order, the amendments and your round-4 report first; continue from round 4's state.

## Done

The order's report, completed: the extended entry with file:line, the new CPU cases, MD6, the rebuild receipts, G3, G7
and G8 CPU on the new P, and every staged line with its dry-run exit.
