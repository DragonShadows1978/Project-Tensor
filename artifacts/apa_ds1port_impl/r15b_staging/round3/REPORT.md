# APA-DS1PORT-I1 A15 round 3

**RED at H1.** R3.1 passed. Both pinned SHA-256 values and all 12 payload digests matched at entry and closeout. H1 ran against those bytes in a fresh scratch overlay. Its unchanged assertion at `apa_ds1port_h1.py:84` failed on the first slice, `CAPACITY.py:19`. H1 exited 1 before reaching the ten compact rows. [R3_1_SHA256.log](R3_1_SHA256.log) · [R3_1_CLOSEOUT.log](R3_1_CLOSEOUT.log) · [H1_RETRY.log](H1_RETRY.log)

| H1 host receipt | Observation |
|---|---|
| CUDA visibility | `CUDA_VISIBLE_DEVICES=''` |
| GPU device nodes | 0 in the dispatch sandbox and 0 in the H1 namespace, which inherited the sandbox's device mount |
| Runtime error | `RuntimeError: CUDA error at slice: OS call failed or operation not supported on this OS` |
| Required barrier text | `CUDA error at slice: no CUDA-capable device is detected` |

The result matches the device-nodes-absent case of the lead's four-module probe. A15's L56 stop held all 462 H2 rows, G8's ten tri cells and one speed cell, and all 462 dry runs. G1, G2, G3, G4, G6 and G7 stand as recorded in round 2. Lead apply, L160 and GPU acceptance remain pending. [H1_SUMMARY.json](H1_SUMMARY.json) · [Lead probe](../../../../lead/r15_queue/H1_HIDING_PROBE.tsv) · [Round 2 report](../REPORT.md)

Used one L56 repair after the first scratch mount stopped at `import torch` with `RuntimeError: Unable to open /dev/urandom`. The fresh attempt bound the dispatch's existing device mount so ordinary devices were usable. The mount still exposed zero GPU nodes. The live r14 manifest and pinned H1 control receipt matched their pre-run hashes after correcting the closeout command's working directory. Scratch remains at `/tmp/ds1port_r15c_scratch`. [DEVIATIONS.md](DEVIATIONS.md) · [LIVE_COMPARE.log](LIVE_COMPARE.log) · [LEDGER_A15R3.md](LEDGER_A15R3.md)

## Prior art

Project-Tensor DS1PORT r14 H1 and the A15 round 2 overlay (2026) supply the host proof and staged inputs. NIST FIPS 180-4 (2015) supplies SHA-256 for the candidate pins. Round 3 applies the lead's visibility ruling to this sandbox. [H1_RETRY_COMMAND.sh](H1_RETRY_COMMAND.sh)

## Changelog entry for lead review

**2026-12-05 · APA-DS1PORT-I1 A15 round 3 · receipts pending lead filing.** Recheck the round 2 candidate pins and run the sealed H1 with empty `CUDA_VISIBLE_DEVICES` and the dispatch's device mount. Hold at the first-slice assertion.
