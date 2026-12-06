# APA-DS1PORT-I1 A13 stop record

**STOP for lead ruling under A13.5 and L99.** The live seal binds every runnable base line to five inputs named for change by A13.5. Dispatch HEAD is `61214bccc9924600707a725ea4ee2904526f82f1`, with r10 GPU receipts in `f4deee135` and live seal `d149f2e2`.

- Code evidence. `scripts/apa_ds1port_step.py:138` calls `check_seal()` before using the label to look up the job at lines 139–140. The check validates the whole `scripts` and `cpu_receipts` sections at lines 37–39. It then checks every build module through `G0_SOURCES.json` at lines 40–49. Neither loop depends on the line, step, or arm. In particular, `compact` uses B/P arms but its parent checks the MD6 build receipt, module, and exported source map.
- Live data evidence. `BASE_SEAL_DEPENDENCIES.tsv` lists all 469 runnable base lines with their existing folders and expected exits, each paired with the three Python scripts, `BUILD_MD6.json`, and the MD6 module. The listed old digests were verified against the live bytes. The 344 `base_ok` entries are within this set. `device-restore` is excluded in the live manifest for the registered `one device` reason.
- The module pin is in the manifest-pinned `G0_SOURCES.json` under `builds.MD6.module`. Updating the `BUILD_MD6.json` receipt pin by itself leaves the old module pin in the path that every job checks.
- G1 through G6, H1 and H2 were not run. This stop precedes the reach gate, payload edits, the MD6 rebuild, resealing, dry runs, and GPU use. The dispatch tracked diff already contained `artifacts/apa_ds1port_impl/COPY_DEPS.json`, whose live bytes matched the r10 pin. `STATUS_AUDIT.txt` compares entry and exit status and records live seal hashes. The full G6 build-tree hash comparison was not performed after the L99 stop.

## Prior art

The dependency finding follows the existing Project-Tensor DS1PORT r10 seal (2026). This report introduces no new algorithm, rule, or proof technique.
