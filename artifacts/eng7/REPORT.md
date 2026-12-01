# ENG7-PX — RED: SCOPE MISMATCH

Six required GW verdicts are unreachable under the registered A04 semantics and frozen PX1 comparator. Stopped at the mechanism check before product edits, builds or gates.

The order at orders/ENG7_PX_CAUSAL_FIXES.md line 42 masks every prebiased key with bulk score at or below −5000. Both legacy fixtures use −10000 for every bulk and ranking score (witness/px1_witness.py lines 212–224). Conversion to bf16 also leaves the score below the threshold. Every key therefore has zero weight. The sink contributes no value, and the fixture's V is finite. Both routes return all-zero value outputs. At line 342 the first self-pair enters compare. At lines 60–61 even one constant operand raises an exception. Verdict assignment starts at line 358.

PX1's actual device receipts classify 19 blockers, 75 clean lines and four detected controls. The six legacy blockers each changed all 32 compared rows. A04_COMPARATOR.json records the CPU comparator replay for both routes in float32, float16 and bfloat16. Each operand contained just the integer word 0. Each call raised `ValueError: constant operand in base_out.npy vs rerun_out.npy`. No device or patched-product outcome was measured here.

A separate lead amendment could preserve the fixture and add a verdict rule specific to these six IDs. Check the complete output against exact zero on the corrected build, retain the positive control and require the A04 mutant to recover the original content differences. A mixed visible/masked host case in G1 can independently test that a visible key survives. The present order permits only module binding and pin changes to the copied witnesses.

## Delivery state

A01–A05 are **not claimed fixed**. G1, G2, G4, G5, G6 and GW have no gate verdict. No cost lines, dry-run exits, product patch, builds, mutant registry or intended-change registration were produced. No GPU, git writes or deletions. The order and the copied executables are unchanged. See LEDGER.md for read-only tool slips.

## File inventory

For lead review/commit under artifacts/eng7: REPORT.md, LEDGER.md, COPY_DEPS.json, A04_COMPARATOR.json, witness/px1_lines.py and witness/px1_witness.py. The two JSON receipts are ignored by git. The copies are byte-identical and unbound. Scratch under /tmp/eng7_scratch/a04_compare contains base_out.npy and rerun_out.npy under each of the six line IDs in A04_COMPARATOR.json. logs/eng7_r1.log is the existing dispatcher's scratch transcript.

## Prior art

PX1-R1 (2026) supplied the comparator, fixture and device baseline. The CPU replay applies the ENG7-PX postcondition to that comparator. No product algorithm was implemented.

## CHANGELOG

No product entry. Execution stopped during mechanism validation.
