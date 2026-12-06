# APA-DS1PORT-I1 A15 result

**RED. G4 failed and stopped the round.** The r14 control passed. The G1-compliant r15 candidate then exited 1 with:

```text
ValueError: sealed digest mismatch at /tmp/ds1port_r15_scratch/reseal/artifacts/apa_ds1port_impl/G0_SOURCES.json
```

The replacement bytes for `G0_SOURCES.json`, `BUILD_B.json`, and `BUILD_P.json` differ from all three r14 digests. G1 and L118 require those `cpu_receipts` pins to retain their r14 values, and the sealed checker compares those digests before loading the new provenance. [G4_CHECK_SEAL.log](G4_CHECK_SEAL.log) · [G4_PIN_CONFLICT.json](G4_PIN_CONFLICT.json) · [G4_R14_CONTROL.log](G4_R14_CONTROL.log)

| Check | Result |
| --- | --- |
| Line census | 42 correctness, 60 speed, 360 tri. Prior suffix counts were 92 r10, 6 r7, 4 r9, and 360 r14. |
| G1 | PASS. 462 `out` and 462 `--out` substitutions, 519 carried lines, two script pin changes, zero other changes. The r14 self-diff was zero. |
| G2 | PASS. 39 unchanged instrument and script digests. |
| G3 | PASS. 122 source files per commit matched the respective export. Four module copies matched their source SHA-256 at copy time. Both extensions imported from each export with CUDA hidden. tc_signal reported a no-device warning at interpreter exit. Both processes exited 0. |
| G7 | PASS. `tc/core.h` differed in the dependency lists for all three helpers. The three rebuilt helpers match their original binary SHA-256 values. The 178 frozen B/P test-input copies match their pins. |
| G4 | FAIL on `--check-seal` after successful patch replay and candidate digest checks. The candidate's `--verify-only` and carried receipt check remain pending. |
| Live integrity | 981 sealed and transitive paths match before and after. The full G6 build-tree audit remains pending. |
| Pending after G4 stop | H1, H2, G8, all 462 dry runs, lead L160 and GPU measurement. |

[Preflight](PREFLIGHT.json) · [G1](G1.json) · [G2](G2.json) · [B source map](G3_B_SOURCES.json) · [P source map](G3_P_SOURCES.json) · [B import](G3_B_IMPORT.json) · [P import](G3_P_IMPORT.json) · [G7](G7_HELPERS.json) · [Live hashes](LIVE_HASH_SUMMARY.json)

| Copied module | SHA-256 |
| --- | --- |
| B installed engine | `69328dd5fb83eefd750ee36cffdc360a6b68728ab2f8f8730613efb2fac246a7` |
| P promotion engine | `4766cc2e54dac4f868d02edea584284c88bafc2ca02111bb7355205871de6d21` |
| tc_signal in each arm | `920c2ab65fe6f5c47d7f6a723cf88a071942562a95cd2d8500ce9ebcb6ff195e` |

The candidate and patch are retained for inspection. The live r14 seal remains in place. The pre-gate driver repair is logged. [APPLY_R15.md](APPLY_R15.md) · [PORT_A15.patch](PORT_A15.patch) · [DEVIATIONS.md](DEVIATIONS.md)

## Source findings for the next ruling

- G4's inherited `--verify-only` resolves source paths via the old `B` and `P` directories, and couples P to the historical patch and commit. A ruling limited to the three receipt pins still leaves this verifier tied to the previous arms. [apa_ds1port_seal.py](../../../scripts/apa_ds1port_seal.py#L27)
- H1 compares the new P module digest directly with the former P digest in `BINDING_A1.json`. A ruling needs to specify the binding evidence for the promotion module. [apa_ds1port_h1.py](../../../scripts/apa_ds1port_h1.py#L110)
- G8's tri scorer invokes the seal checker before reading fixtures. With a valid seal, one populated tri cell leaves nine incomplete cells, and the registered `--compact-tri` entry point refuses P/B if any null cell is incomplete. A scratch fixture covering all ten tri cells would match the registered scorer. The speed score reads timing, arm order, and population fields without validating module digests. [apa_ds1port_score.py](../../../scripts/apa_ds1port_score.py#L174)

## Prior art

Project-Tensor DS1PORT `reseal_r14` (2026) supplies the fixed predecessor check and in-place argv update. A15 adds the registered line selection and provenance swap. G3 uses the independent Git blob comparison from DS1PORT G0 and M1 (2026). G7 uses GCC dependency output and the DS1PORT r6 helper build commands. [PORT_A15.patch](PORT_A15.patch) · [LEDGER_A15.md](LEDGER_A15.md)

## Changelog entry for lead review

2026-12-05 · APA-DS1PORT-I1 A15 · Staged the installed and promotion exports, helper rebuilds, and r15 suffix changes for 462 registered lines. G4 failed on unchanged r14 receipt pins. Registration commit `ad1e70ea7`. Candidate apply is on hold.
