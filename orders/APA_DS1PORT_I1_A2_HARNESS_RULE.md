# APA-DS1PORT-I1 Amendment 2: one general rule for every copied-harness expectation, implement first, stop only for a product decision (Codex Astra; no GPU)

Amends: `orders/APA_DS1PORT_I1_IMPLEMENT.md` (`7b74225b4`) and Amendment 1 (`d2304d40d`). Both stand except where this
amendment replaces them. This file is registered before the round resumes and is immutable.

YOUR WRITABLE TARGET is unchanged: `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1port`
with the order's writable set. No GPU.

## Why

Round 2 stopped correctly before product edits on three copied-harness cases that Amendment 1 did not settle (report
and `BINDING_A1.json` at the receipts commit): A6's compact EB3/EB4 controls pass DS1-era `valid_rows` and omit G2's
carry; A7's compact dump forms; and the refusal order at A7b's raw append and prepare boundaries. Amendment 1 gave
case-by-case allowances where a general rule was needed. That is a lead fault. This amendment gives the rule, so the
round can proceed without a stop per case.

## Amendment A2

- **A2.1, order of work.** Implement the port first (W1), then build B and P, then adapt the harness under A2.2 and
  bind every copied engine call against Build P (the pitched entries exist only after W1). Do not stop for a harness
  expectation A2.2 settles.
- **A2.2, the general rule for every copied call and its expectation.**
  - **Compact entries:** Build B is the oracle. Adapt each copied call to main's compact contract at `7a21f68e`: drop
    keywords main's signature lacks (`valid_rows` and the like), supply keywords main requires with the values the
    case implies (G2's explicit carry, EB2b's `delta` and `carry`), and pass each form as main accepts it. The expected
    outcome of every compact case (result bits, or refusal type and message, including a `TypeError` on a form main
    does not accept) is Build B's observed outcome, recorded before P runs. P must equal it (G1).
  - **Pitched entries:** the rulings are the oracle. Refusal order on a pitched entry is: (1) main's checks on the
    operands as given (rank, device, operand dtypes and shapes), with main's types and messages; (2) the pitched
    descriptor checks (pitch, alignment, capacity, S at most capacity, `valid_rows`), evaluated against the requested
    logical S and the physical capacity; (3) anything derived from S. So A7b's prepare probe (capacity 2560, start 2560,
    S 2561) expects `S exceeds capacity`. A double-invalid raw append (wrong prepared-row shape and wrong dtype)
    expects main's shape refusal. The dtype-only probe is rebuilt with valid prepared rows of Build B's shape, so that
    only the dtype is invalid, and expects the pitched dtype refusal.
  - **Recording:** every adapted call and every re-registered expectation goes in `COPY_DEPS.json` with the old value,
    the new value, which oracle set it, and why. Cases, geometries and offsets stay unchanged; an assertion changes
    only by this rule.
- **A2.3, when to stop.** Stop only for a decision that changes product behaviour outside C1 to C8 and A1.2, or a gate
  that cannot run at all. Everything else goes under Deviations, and you continue.
- **Unchanged:** the rulings, the gates, the timing estimator, A1.2's device rule and the rules. The repair allowance
  restarts at 3. Wall: 7 hours from this dispatch.

## Mechanism & scope

- **Measures:** as the order; this amendment fixes the oracle for every copied-harness expectation.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1port/artifacts/apa_ds1port_impl/REPORT.md`
- **Exercises:** the port, the copied harness's calls and expectations, and everything the order exercises.
- **Does not cover:** everything the order excludes.
- **Operand census:** every copied engine call (`BINDING_A1.json`, re-run against Build P).
- **Baseline isolation:** as the order: main `7a21f68e` is Build B; DS1 `60f5815d7` is the source of the change.
- **Required evidence:** the order's, plus the re-run binding receipt against Build P and the re-registration list in
  `COPY_DEPS.json`.
- **Forbidden configuration:** a compact expectation not taken from Build B's observed outcome; a change to a case,
  geometry or offset; everything the order forbids.

## Registration checklist (order-lint)

- **L16:** the cheapest pass would re-register every failing expectation to whatever P does. Excluded: compact
  expectations come from Build B before P runs, and pitched ones from the stated order.
- **L17:** n/a (no visual or experiential output).
- **L47:** each re-registered expectation names its oracle: Build B's observed outcome (receipt) or the rule above.
- **L56:** the repair allowance restarts at 3.
- **L59:** the registration is this amendment's commit; the start record is the `SHIM-RUN` line of
  `logs/apa_ds1port_impl_r3.log`.
- **L74:** filter risk none (as the order).
- **L76:** the lead writes nothing in the writable set while you run.
- **L114:** big jobs seat launched in a MemoryMax=14G scope; none needs systemd in the seat.
- **L160:** new files listed by the seat (git status --porcelain -uall); lead re-runs G0's source-map match and G8's CPU
  lane on git archive of the lead's commit.
- **All other lessons:** as answered in the order and Amendment 1, unchanged.

## Rules

As the order. NO git writes. NO subagents. No background waits. No deletes (`/tmp` is exempt). No GPU. RED honesty.
Read the order, Amendment 1 and your round-2 report first.

## Done

The order's report, plus the binding receipt against Build P and the re-registration list.
