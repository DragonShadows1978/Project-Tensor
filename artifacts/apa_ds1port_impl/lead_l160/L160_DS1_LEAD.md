# APA-DS1PORT-I1: lead L160 re-run on the lead's commit 8ff052fac (2026-12-01 12:2x-12:4x)

Driver `ds1_l160.sh` (lead scratch):
- **G0, source map:** a `git archive 8ff052fac` export, hashed with the build script's own `engine_sources` rule. 48 of
  48 engine files equal the seat's `BUILD_P.json` source map (`G0_SOURCE_MAP_LEAD.json`).
- **Build P:** rebuilt from that export with the seat's recorded cmake commands (Release, sm_89, CUDA 12.6, the
  production pybind11 source, `TC_APA_PACKED=ON`). Exit 0; module sha256 `61f16065…`. That differs from the seat's
  `7a1a6269…` only by build directory.
- **G8, CPU lane:** the seat's `apa_ds1port_pytest.py` recorder and environment, without its read-audit wrapper. Build P
  ran on the export. For a like-for-like comparison, Build B ran on a `/tmp` copy of the seat's sealed B export (the
  original is untouched; GPU lines load it).
  - 6,232 IDs on each build, in the same order, with 13 collection skips each.
  - **0 IDs differ between B and P** (`G8_B_VS_P_LEAD.json`).
  - Without the wrapper, 50 IDs that failed in the seat's wrapped runs pass or skip on both builds alike. Those were
    out-of-tree reads, such as GraftRepository files, that the wrapper refused with `PermissionError`.
  - My export first lacked `tc_signal`'s native module (a lead setup gap). The seat's build of it, from identical
    `tc_signal` sources, was placed in the export.

**Verdict: L160 PASS.**
