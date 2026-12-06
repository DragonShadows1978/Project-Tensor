# APA-DS1PORT-I1 Amendment 13, round 2: lead ruling on round 1's stop (base lines carry; `G0_SOURCES.json` joins the payload); carry out A13 from A13.1 (Codex; no GPU)

Amends: `orders/APA_DS1PORT_I1_A13_MUTANT_REREGISTRATION.md` (`61214bccc`). Round 1 (run
`20261203T130422Z-1705754`) stopped as A13.5 told it to: the live seal ties every runnable base line to the inputs A13
changes. This file records the lead's ruling and is otherwise A13 unchanged. It is registered before the round starts
and is immutable. Round 1's four files in `artifacts/apa_ds1port_impl/r11_staging/` stay as they are; add yours beside
them.

YOUR WRITABLE TARGET is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1port`,
limited as A13 states (`artifacts/apa_ds1port_impl/r11_staging/`, the new folder `tensor_cuda/build-ds1port/r11_staged/`
and scratch under `/tmp`). Edits, scratch exports, the one MD6 rebuild in a scratch export, and dry runs there are
AUTHORIZED. Everything else in A13's opening paragraph holds.

## Round 1's finding (verified by the lead)

- `scripts/apa_ds1port_step.py:138` calls `check_seal()` before the line lookup. `check_seal()` (`:27-49`) checks the
  manifest's `scripts` and `cpu_receipts` sections and every build module through `G0_SOURCES.json`. So every line's
  parent pins `apa_ds1port_step.py`, `apa_ds1port_build.py`, `apa_ds1port_seal.py`, `BUILD_MD6.json` and the MD6
  module (`r11_staging/BASE_SEAL_DEPENDENCIES.tsv`: 469 lines times 5 inputs, every old digest equal to the live
  bytes).
- The MD6 module pin lives in `G0_SOURCES.json` (`builds.MD6.module`), and `apa_ds1port_seal.py:87` asserts that the
  observed build map equals `G0_SOURCES.json`. Updating `BUILD_MD6.json` alone leaves the old pin in place.

## Lead ruling

- **The base lines carry.** These pins are the seal's integrity check, run by every line's parent. They are not inputs
  to the line's computation. No base line imports the MD6 module, runs the distinct worker's mutant branch, calls
  `build.py`, or runs a reseal function. The one changed code a base line would run is the step parent's
  `arm_codes.json` write, which adds a file and changes no computed value.
- **Precedent:** `reseal_r10` (`apa_ds1port_seal.py:312-330`) changed `apa_ds1port_step.py` and `apa_ds1port_seal.py`
  under the same `check_seal()` pins. The r10 seal carried 377 lines, and A12.4 later found every compared r10 receipt
  equal to r7.
- **What changes in A13.5:**
  - the "stop for a lead ruling" clause is answered by this ruling;
  - the r11 seal updates every pin of the changed inputs;
  - `G0_SOURCES.json` joins the payload: in it only `builds.MD6.module` changes, and every other entry stays
    byte-identical;
  - the re-run set stays the 31 mutant lines.
- **G3 and G6 change accordingly.** The payload touches `apa_ds1port_step.py`, `apa_ds1port_build.py`,
  `apa_ds1port_seal.py`, `BUILD_MD6.json` and `G0_SOURCES.json`. `apa_ds1port_seal.py:87`'s comparison keeps its
  meaning: the observed build map equals the sealed source map, which is now r11's.
- **Lead order fault:** A13.5's stop clause fired on the seal's whole-seal integrity pins, which A12 and A11 also changed
  under carried lines. It should have named them. Cost: one 3-minute round.

## Work

Carry out A13 as registered, from A13.1, with this ruling in place of A13.5's stop clause. A13's gates, acceptance,
mechanism and scope, forbidden configuration, registration checklist, rules and Done section apply unchanged, with the
G3 and G6 payload list above. In the report, also give `G0_SOURCES.json`'s before and after sha256, and the key-level
diff showing only `builds.MD6.module` changed.

## Mechanism & scope

- **Measures:** as A13: whether each DS1 mutant is killed by the check it is registered against.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1port/orders/APA_DS1PORT_I1_A13_MUTANT_REREGISTRATION.md`
- **Exercises:** as A13, plus the `G0_SOURCES.json` update in the r11 seal.
- **Does not cover:** as A13.
- **Operand census:** A13.1, as A13.
- **Baseline isolation:** as A13: main `7a21f68e` is Build B; P and MD1 to MD5 build trees are reused unchanged; only
  MD6 is rebuilt, from `baad71f5c`.
- **Required evidence:** A13's list, plus `G0_SOURCES.json`'s before and after sha256 and its key-level diff.
- **Forbidden configuration:** A13's list, plus any change to `G0_SOURCES.json` other than `builds.MD6.module`, and
  re-running or re-sealing a base line.

## Registration checklist (order-lint)

- **L56:** as A13 (the lead's re-registration under A12's closing clause; no repair allowance).
- **L59:** the registration is this file's commit; the start record is the `SHIM-RUN` line of
  `logs/apa_ds1port_impl_a13_r2.log`.
- **L99:** the ruling's premises, each checked by the lead before sealing:
  - `check_seal()` is called at `apa_ds1port_step.py:138` and checks pins only (`:27-49`);
  - `reseal_r10`'s changed set holds `apa_ds1port_step.py` and `apa_ds1port_seal.py` (`apa_ds1port_seal.py:317-322`);
  - r10 carried 377 lines (`r10_staging/CARRIED.tsv`);
  - A12.4 passed on r10 (`artifacts/apa_ds1port_impl/A124_R10.json`, 251 equal).
- **L01:** as A13 (versions appended to `artifacts/apa_ds1port_impl/preflight_L01_A5.txt`).
- **L09:** as A13; one added identity: `G0_SOURCES.json` after equals before on every key except `builds.MD6.module`.
  clock files none: `G0_SOURCES.json` holds no clock value. per-run ids none: excluded; null pair live
  `G0_SOURCES.json` vs itself -> pass (round 1's `STATUS_AUDIT.txt` pins).
- **L16:** as A13, plus: re-seal without updating `G0_SOURCES.json`. Excluded: `apa_ds1port_seal.py:87` and
  `check_seal()` both fail, and G5's dry runs stop.
- **L41:** as A13 (A13.1's reach table).
- **All other lessons:** as answered in A13, unchanged.

## Rules

As A13. NO git writes. NO subagents. No background waits. No deletes (`/tmp` is exempt). No GPU. Ceiling: 4 hours.

## Done

As A13, plus `G0_SOURCES.json`'s before and after sha256 and its key-level diff.
