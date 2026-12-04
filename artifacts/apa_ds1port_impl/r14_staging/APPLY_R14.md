# Apply APA-DS1PORT r14

The staged r14 manifest SHA-256 is `abc42a92c31efa3015231d931e4c890c59f3e67d4d3df6f7d0c856bb12bcd0a6`. This handoff is for the lead. [PORT_A14R5.patch](PORT_A14R5.patch), [APPLIED.sha256](APPLIED.sha256)

## Apply from the live worktree root

```bash
set -euo pipefail
stage=artifacts/apa_ds1port_impl/r14_staging
art=artifacts/apa_ds1port_impl
sha256sum --check --quiet "$stage/LIVE_BEFORE.sha256"
for file in scripts/apa_ds1port_step.py scripts/apa_ds1port_seal.py; do
    cp -p -- "$stage/payload/$file" "$file"
done
cp -p -- "$stage/STAGED_MANIFEST.json" "$stage/STAGED_MANIFEST.sha256" "$art/"
sha256sum --check --quiet "$stage/APPLIED.sha256"
CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 timeout 1200 python3 -B -P scripts/apa_ds1port_seal.py --check-seal
```

Apply and record the resulting commit under the lead's workflow. Keep the committed r13 manifest at `952247376` and its held GPU receipt index at `cb5d5369f`. [HELD_BACK_R13_GPU.tsv](../../../lead/r13_queue/HELD_BACK_R13_GPU.tsv)

## L160 on a fresh export of the applied commit

Use the CPU-held input list from r13 L160 and skip its r13 manifest entry. Use the r14 manifest from the applied commit and verify its SHA-256 above. Bind the live build tree and sibling apa2p worktree read-only and give the export writable `/tmp` scratch. Give the export a private `/dev` with NVIDIA nodes absent and set `CUDA_VISIBLE_DEVICES=` and `PYTHONDONTWRITEBYTECODE=1`. Use the live Git metadata read-only for `--verify-only`. Run `--check-seal` and `--verify-only`. Compare the exported manifest to the r13 manifest at `952247376` against the G1 field counts, and compare the compact timing and scorer hashes to G2. [r13 L160 setup](../../../lead/l160_r13/ds1_l160_r13.sh), [G1.json](G1.json), [G2.json](G2.json)

Run the A13 host observer over the 360 r14 labels with the r13 tri arm planner and the registered lease stand-in. From the export root, with `live` set to the absolute live root and `scratch` set to the absolute scratch parent, use a fresh H2 receipt directory.

```bash
timeout 7200 nice -n 19 python3 -B -P - "$live" "$scratch/h2" <<'PY'
import json
from pathlib import Path
import sys

live, out = sys.argv[1:]
art = Path.cwd() / "artifacts/apa_ds1port_impl"
sys.path[:0] = [str(art / "r11_staging/host"), str(art / "r13_staging/host")]
import check
from h2 import planned

lines = json.loads((art / "STAGED_MANIFEST.json").read_text())["lines"]
labels = [label for label, line in lines.items()
          if label.startswith("compact-tri-") and line["out"].endswith("-r14")]
assert len(labels) == 360
check.planned = planned
sys.argv = [sys.argv[0], "r10", live, out, "--jobs", "8", "--only", *labels]
sys.exit(check.main())
PY
```

Compare every H2 row and its three no-device stops with the seat's table. Check the seal after H2. Run the unchanged H1 from the export with the P build and r13 L160 environment. Run H1 last or use a separate receipt copy because H1 writes three CPU receipts. Compare all ten compact rows with the pinned `HARNESS_HOST_CHECK_A5.json`. [r13 L160 H1 environment](../../../lead/l160_r13/ds1_l160_r13_inner.sh), [H2_ROWS.tsv](H2_ROWS.tsv), [H1_SUMMARY.json](H1_SUMMARY.json)

## GPU run and acceptance

- Configure the lead runner for r14's applied seal, `-r14` outputs and fresh runner and score directories. Run every entry in [CHANGED.tsv](CHANGED.tsv) in manifest order using the sealed argv and the existing block admission and 25 GB floor. A line with an exit other than 0 stops the run under rule 5. Every r14 measurement starts fresh. Keep every r13 P record blind.
- Use round 4's quiet gate. Wait on Tensor seats and lead CPU jobs in 60-second steps for up to 15 minutes. Record seats, units, start and end load, and before and after GPU clocks in the lead runner. Record each arm's CPU and load in the worker. Flag a line with Tensor work still present or start load above 4.0, include it in scoring and report the number flagged. [Round 4 ruling](../../../orders/APA_DS1PORT_I1_A14_R4_QUIET_GATE_RULING.md)
- After all 360 exits are 0, run the sealed scorer's `--compact-tri-null` first. Require both null upper bounds at most 1.05 in each of the ten cells. Verify the mean of the B arms against the registered 0.5–2.0 times r7 B mean sanity band. Stop before reading any r14 P block when a null cell is invalid or the sanity band fails. [A14r2.3](../../../orders/APA_DS1PORT_I1_A14_R2_TRI_ARM_INSTRUMENT.md), [r7 reference](../../../lead/a61_r7/compact-timing.json)
- After all null cells and the sanity band pass, score `--compact-tri`. Close DS1PORT-COMPACT-TIMING only when the P/B upper bound is at most 1.05 in every cell. Any cell above that bar under a valid null is an acknowledged defect for A15. [A6.1](../../../orders/APA_DS1PORT_I1_A6_REVIEW_FINDINGS.md)
