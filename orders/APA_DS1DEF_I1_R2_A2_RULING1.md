# APA-DS1DEF-I1 round 2 A2, ruling 1: the stale count is 50, as A2.1's rule and A2's own table give; finish A2.3 and A2.4 from the candidate (Codex; no GPU)

Amends: `orders/APA_DS1DEF_I1_R2_A2_SUITE_IDS.md` (`f5d62a5d2`). Every rule, writable limit and STOP of A2 holds unless
this file changes it. Registered before the resume; immutable. ID reuse: A2 of APA-DS1DEF-I1 round 2, resumed.

**A2 run 1** (run `20261207T041651Z-3339855`, SHIM-DONE 0): RED at the SUITE_DIFF check. A2's title and "What
happened" say 49 stale IDs. The seat found 50, as the lead census also did: 49 with the function absent and one with
the parametrization absent (`test_apa_sp3.py::test_protocol2_wrong_stream_sha_red[canonical_bytes]`). Everything else
passed:
- each file's B and P collections agree, and each equals the sealed list minus the removals;
- the 625 line rows, the 230 other suite entries, the 37 other script pins and every other top-level field are
  byte-identical;
- every shard keeps a non-empty selection;
- candidate seal sha256 `15845d06f9f481fbb32e205af9d0415d8a5c46707448bb3d0d8d47b348c70988`;
- candidate register sha256 `dacc08114e6afe77f9f0c8d199146da9d06f53f6c02d88a286267f029d0fc2e5`.

## Lead ruling

- **R1.1, the count.** A2.1's rule governs: remove an ID whose function is absent or whose parametrization is absent.
  The correct count is 50. A2's own per-file table sums to 50, and its text names the fiftieth. The "49" in A2's title
  and "What happened" is the lead's miscount: the census printed "total stale 49" for function-absent IDs only, and
  counted the parametrization-absent one separately. No rule changes.
- **R1.2, resume.** Keep the candidate register and candidate seal exactly as run 1 left them. Re-run the SUITE_DIFF
  check with the exact count 50: 49 function-absent and 1 parametrization-absent, by ID. Then do A2.3 and A2.4 as
  written: the 32 shard collections through the sealed plugins in both exports, publish, carry the amendment over as
  `STAGED_AMENDMENT_03`, 625 dry runs at 78, and the `check_seal()` line. If the re-run check finds any difference
  other than the count, STOP and report.
- **Repairs:** the L56 allowance is 1 for the resume.

## Mechanism & scope

- **Measures:** as A2.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1def/orders/APA_DS1DEF_I1_R2_A2_SUITE_IDS.md`
- **Exercises:** as A2, from A2.3 on, plus the SUITE_DIFF re-check.
- **Does not cover:** as A2.
- **Operand census:** as A2 (readers of `manifest["suite"]` listed in A2 run 1's report).
- **Baseline isolation:** as the order: main `6010c96e` is Build B.
- **Required evidence:** as A2, plus the SUITE_DIFF re-check with the count 50, by ID and reason.
- **Forbidden configuration:** as A2, plus any change to the candidate register or the candidate seal beyond
  publishing them unchanged.

## Registration checklist (order-lint)

- **L09:** clock files none: as A2.
- **L59:** the registration is this file's commit; the start record is the `SHIM-RUN` line of
  `logs/apa_ds1def_impl_r2a2_r2.log`.
- **L79 budget:** as A2 (rails unchanged from A1).
- **L79 (run time):** as A2.
- **L79 (host proof):** A2.3, as written.
- **L79 (lease side):** the lead's, as A2.
- **L167:** as A2: scripts/apa_ds1def_register.py: grep `grep -c "apa_ds1def_register"
  artifacts/apa_ds1def_impl/r2/STAGED_MANIFEST.json` -> 1 record; changed: that pin, `head`, 16 `suite` entries, the
  seal pair and the amendment binding; unchanged: every line row, `receipt_pins`, `patch_sha256`, `tokens_sha256`,
  `builds` and every other script pin.
- **All other lessons:** as answered in A2 and the order, unchanged.

## Rules

As A2. NO git writes. NO subagents. No background waits. No deletes (`/tmp` is exempt). No GPU. **Ceiling:** 1 hour.
Your final message is the report; also update `artifacts/apa_ds1def_impl/r2/a2/REPORT.md` with a "Resume (ruling 1)"
section, keeping run 1's text.

## Done

As A2, under `artifacts/apa_ds1def_impl/r2/a2/`.
