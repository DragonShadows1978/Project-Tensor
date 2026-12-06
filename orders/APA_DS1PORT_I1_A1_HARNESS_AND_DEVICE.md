# APA-DS1PORT-I1 Amendment 1: adapt the copied harness to the sealed entries, and one device rule for every pitched entry (Codex Astra; no GPU)

Amends: `orders/APA_DS1PORT_I1_IMPLEMENT.md` (`7b74225b4`). The order stands except where this amendment replaces it. This
file is registered before the round resumes and is immutable.

YOUR WRITABLE TARGET is unchanged: `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1port`
with the order's writable set. No GPU.

## Why

Round 1 stopped correctly at the mechanism check, before any product edit (`artifacts/apa_ds1port_impl/REPORT.md`):
- W2 said "rebind paths only", but ruling C8 keeps the compact signatures. So A7 `IDENTITY_COPY.py:39` (compact `append`
  with `S` and `k_row_stride`) and A7 `COVERAGE.py:32` (EB2b without `delta` and `carry`) cannot bind. The identity
  runner also binds one compact K slice (line 38) and decodes a fresh one (line 49), which main's source-object check
  (`apa_packed.py:216-229`) refuses.
- C4 said "as main's compact path of that entry", but compact `packed_prepare` and `packed_append` neither switch nor
  refuse on a current-device mismatch (`packed_launcher.cuh:56-58`, `:84`, `:88`).
Both are lead faults in the order.

## Amendment A1

- **A1.1, harness adaptation.** Before any gate, bind every copied call into the engine against Build P's signatures
  (`inspect.Signature.bind`, as your round-1 receipt did) and record the result per call. Where a call cannot bind, or
  breaks main's binding contract, adapt it, and only in these ways:
  - pitched cases call the strict pitched entries;
  - EB2b calls supply the `delta` and `carry` keywords that main's compact contract requires;
  - decode uses the same bound operand object that was appended (no fresh slice after binding).
  The cases, geometries, offsets, expected values and assertions stay unchanged. Record each adaptation in
  `artifacts/apa_ds1port_impl/COPY_DEPS.json` as a diff with its reason. Show each adapted call reaches its entry
  (L41) in the CPU binding receipt and, for device paths, in the staged line's own record.
- **A1.2, the device rule (replaces C4's device clause).** Every pitched entry switches to the operand device and
  restores the caller's device, as EB3 (`eb3.cuh:965-966`, `:1123`) and EB4 (`eb4.cuh:724-725`, `:831`) already do. That
  covers pitched EB3, pitched EB4, and the new pitched packed prepare and append. All operands on one device stays a
  refusal, as on main. The compact `packed_prepare` and `packed_append` stay exactly as on main (C8). G3's device witness
  runs each pitched entry with a mismatched current device: the result equals the matched-device run, and the caller's
  device is restored after a result and after a refusal.
- **A1.3, not in scope.** The compact entries' current-device gap is a production defect for a later engine round, not
  this port. The lead registers it.
- **Unchanged:** the rulings C1 to C3 and C5 to C8, the gates, the timing estimator and the rules. The repair allowance
  restarts at 3. Wall: 7 hours from this dispatch.

## Mechanism & scope

- **Measures:** as the order; this amendment makes the copied harness reach the sealed entries and fixes one device rule.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1port/artifacts/apa_ds1port_impl/REPORT.md`
- **Exercises:** the copied harness's engine calls, the pitched entries' device handling, and everything the order
  exercises.
- **Does not cover:** the compact entries' device handling; everything the order excludes.
- **Operand census:** every copied engine call (the binding receipt); every pitched entry for A1.2.
- **Baseline isolation:** as the order: main `7a21f68e` is Build B; DS1 `60f5815d7` is the source of the change.
- **Required evidence:** the order's, plus `artifacts/apa_ds1port_impl/BINDING_A1.json` (every copied engine call with
  its bind result against Build P) and the adaptation diffs in `COPY_DEPS.json`.
- **Forbidden configuration:** an adaptation that changes a case, an expected value or an assertion; a change to a
  compact entry; everything the order forbids.

## Registration checklist (order-lint)

- **L08:** the order's L08 answer holds; A1.1 adds the allowed adaptation kinds, each recorded as a diff.
- **L16:** the cheapest pass would loosen a copied assertion to make it bind. Excluded: only call shape, keywords and
  operand lifetime may change.
- **L17:** n/a (no visual or experiential output).
- **L41:** each adapted call's reach is shown by the binding receipt and the line's own record.
- **L56:** the repair allowance restarts at 3.
- **L59:** the registration is this amendment's commit; the start record is the `SHIM-RUN` line of
  `logs/apa_ds1port_impl_r2.log`.
- **L74:** filter risk none (as the order).
- **L76:** the lead writes nothing in the writable set while you run.
- **L114:** big jobs seat launched in a MemoryMax=14G scope; none needs systemd in the seat.
- **L160:** new files listed by the seat (git status --porcelain -uall); lead re-runs G0's source-map match and G8's CPU
  lane on git archive of the lead's commit.
- **All other lessons:** as answered in the order, unchanged.

## Rules

As the order. NO git writes. NO subagents. No background waits. No deletes (`/tmp` is exempt). No GPU. RED honesty.
Read the order `orders/APA_DS1PORT_I1_IMPLEMENT.md` and your round-1 report first; continue from round 1's preflight.

## Done

The order's report, plus the binding receipt for every copied engine call and the adaptation list.
