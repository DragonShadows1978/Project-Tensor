# APA-DS1PORT-I1 A15 round 2

**RED at H1.** With device nodes absent and the merged P extension loaded, H1 exited 1 on its first slice at `apa_ds1port_harness/CAPACITY.py:19`. The runtime emitted `RuntimeError: CUDA error at slice: OS call failed or operation not supported on this OS`. The assertion at `apa_ds1port_h1.py:84` requires `CUDA error at slice: no CUDA-capable device is detected`. No compact-row comparison was reached. The CUDA return's underlying cause is unverified. [H1.log](H1.log)

| Check | Evidence |
|---|---|
| Binding | The merged P probe passed with 149 bound calls, four argument-forwarding observers and zero refused. The runtime module digest agrees with the new P build record. [BINDING_PROBE.log](BINDING_PROBE.log) · [BINDING_R15.json](BINDING_R15.json) |
| G1 | 42 correctness, 60 speed and 360 tri lines changed only `out` and `--out`. Four script pins and three replacement receipt pins changed, and three CPU receipt pins were added. The other 519 lines and all other manifest JSON values matched. The two renamed records retain the r14 bytes and digests. [G1.json](G1.json) · [CHANGED.tsv](CHANGED.tsv) · [CARRIED.tsv](CARRIED.tsv) |
| G2 | 37 unchanged script SHA-256 values matched, including the scorer and compact timing. [G2.json](G2.json) |
| G3 | Both sets of 122 engine sources matched the registered Git blobs and round 1. The B copy SHA-256 is `69328dd5fb83eefd750ee36cffdc360a6b68728ab2f8f8730613efb2fac246a7` and P is `4766cc2e54dac4f868d02edea584284c88bafc2ca02111bb7355205871de6d21`. Both tc_signal copies match `920c2ab65fe6f5c47d7f6a723cf88a071942562a95cd2d8500ce9ebcb6ff195e`. Both arms reported the intended host import paths. [B map and copies](G3_B_SOURCES.json) · [P map and copies](G3_P_SOURCES.json) · [B import](G3_B_IMPORT.json) · [P import](G3_P_IMPORT.json) |
| G4 | The seal, patched scratch overlay and both verifier lanes passed. The historical lane replayed `PORT_A6.patch` at fuzz zero and checked the historical baseline, hooks, non-packed build and six single-site mutants. The merged lane matched commit blobs and copied-module hashes. [G4_CHECK_SEAL.log](G4_CHECK_SEAL.log) · [G4_VERIFY.log](G4_VERIFY.log) · [PATCH_REPLAY.log](PATCH_REPLAY.log) |
| G6 | All 981 live seal and transitive path digests and the full 11-tree build inventories matched. GPU path metadata and Git state also matched. [G6.json](G6.json) |
| G7 | Three original/rebuilt helper binaries matched byte for byte, and all 178 frozen B/P test-input copies matched their registered hashes. The step uses DS1's original B/P helper folders. [G7_HELPERS.json](G7_HELPERS.json) |
| H2, G8, dry runs | Held at the H1 stop. Source inspection confirms that the speed score reads no module digest. [Speed scorer](../../../scripts/apa_ds1port_score.py#L20) |

The candidate manifest digest is `94f51906cefa5a47124a1f8c587b358a3c50fb6ff8e3ed9ce2a20967ee5f4dcc`. The staging overlay and its hash list are for lead review. No engine was built, no GPU run was started and no live GPU record was opened. Lead application, L160 and GPU acceptance are pending. [APPLY_R15.md](APPLY_R15.md) · [APPLIED.sha256](APPLIED.sha256) · [STAGED_MANIFEST.sha256](STAGED_MANIFEST.sha256)

One pre-gate scratch setup repair verified the absolute token path in place after `shutil.SameFileError`. Scratch remains at `/tmp/ds1port_r15b_scratch`. [DEVIATIONS.md](DEVIATIONS.md) · [LEDGER_A15R2.md](LEDGER_A15R2.md)

## Prior art

DS1PORT I1/G0, r14 reseal and A15 G3 round 1 (Project-Tensor, 2026) supply the historical patch replay, in-place reseal and Git blob comparison. Git (Linus Torvalds, 2005), PEP 362 (2006) and pybind11 (Wenzel Jakob, 2016) supply the existing blob and binding mechanisms. Round 2 applies them to the named historical and merged records. [PORT_A15.patch](PORT_A15.patch)

## Changelog entry for lead review

**2026-12-05 · APA-DS1PORT-I1 A15 round 2 · staged, commit pending.** Register the 462 r15 output paths, retain byte-identical r14 B/P records, verify the merged arms by commit and copied-module digest, and select H1's binding receipt from the P build record. Hold application at the H1 host slice assertion.
