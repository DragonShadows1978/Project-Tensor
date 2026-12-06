# Apply r13

The seat's no-GPU gates passed. The staged manifest SHA-256 is `6a169942e0aa234d1e2a20dacd3b3fdbc961c29dc8b0d736a50b2dd9866d7da3`. The sidecar SHA-256 is `a9831df527bd31fb675d8f0f4c8109b376da55fdc0cfd4d1196f76ded7d64413`. This handoff applies A14 round 3 at `731d872c9f17b402272122ba686dec37ddf7a22f`. [PORT_A14R3.patch](PORT_A14R3.patch), [H2_SUMMARY.tsv](H2_SUMMARY.tsv)

## Apply from the live worktree root

```bash
set -e
stage=artifacts/apa_ds1port_impl/r13_staging
art=artifacts/apa_ds1port_impl
sha256sum --check --quiet "$stage/LIVE_BEFORE.sha256"
for file in scripts/apa_ds1port_harness/compact_timing.py scripts/apa_ds1port_score.py \
            scripts/apa_ds1port_step.py scripts/apa_ds1port_seal.py; do
    cp -p -- "$stage/payload/$file" "$file"
done
cp -p -- "$stage/STAGED_MANIFEST.json" "$stage/STAGED_MANIFEST.sha256" "$art/"
sha256sum --check --quiet "$stage/APPLIED.sha256"
CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 timeout 600 python3 -B -P scripts/apa_ds1port_seal.py --check-seal
```

## L160 host verification

Export the applied commit to fresh scratch as for r12 L160. Verify the held CPU receipts against `lead/l160_r12/ds1r12_held.tsv`. Bind the live build trees and sibling apa2p worktree read-only. Give Bubblewrap a private `/dev`. Run from the export with `CUDA_VISIBLE_DEVICES=` and `PYTHONDONTWRITEBYTECODE=1`.

1. Run the seal script with `--check-seal` and `--verify-only`. Supply the original repository metadata read-only for the baseline blob checks.
2. Export the r12 scorer with `git --no-optional-locks show 040a15b0d:scripts/apa_ds1port_score.py` into a temporary file. From the export, run `timeout 600 env OPENBLAS_NUM_THREADS=1 python3 -B -P "$stage/host/g1.py" "$r12_scorer" "$scratch/g1" --scorer-only` with fresh scratch output. Compare the scorer and estimator rows to the seat receipt. [G1.json](G1.json)
3. Run `timeout 7200 nice -n 19 python3 -B -P "$stage/host/h2.py" "$live" "$scratch/h2" --jobs 8` with the A13 host observer and admitted lease stand-in available. Compare all 360 lines and their three worker outcomes. [H2_ROWS.tsv](H2_ROWS.tsv)
4. Check the seal again. Run the unchanged `scripts/apa_ds1port_h1.py` using the P build and the environment from r12 L160. Compare the ten compact rows to the pinned `HARNESS_HOST_CHECK_A5.json`. H1 writes CPU receipts, so run it last in the export or use a separate writable receipt copy. [H1_SUMMARY.json](H1_SUMMARY.json)

Use an absolute `$live` path and fresh `$scratch` directories outside the export. Set `$stage` to the staging path in the export or use its absolute path from the live tree.

## GPU queue and acceptance

1. Use `NEW.tsv` order, the applied manifest's exact argv, the lead runner's GPU admission gate and its 25 GB free-space stop. Require live exit 0 on all 360 lines. [NEW.tsv](NEW.tsv)
2. Use the staged quiet check before each line and before the GPU lease. It waits up to 15 minutes in 60-second steps. Record start and end load, seats seen and the `quiet` flag in the runner's line receipt. Run every flagged line, include it in scoring, and report the number flagged. Keep the lead runner's block admission in effect across the wait. [quiet_gate.py](lead/quiet_gate.py)
3. In the lead runner, read GPU SM and memory clocks once before and once after each line with `nvidia-smi --query-gpu=clocks.sm,clocks.mem --format=csv,noheader`. Store these readings in the runner's line receipt as diagnostics. Each worker records its CPU and load at start and end. [Round 3 ruling](../../../orders/APA_DS1PORT_I1_A14_R3_DIAGNOSTICS_RULING.md)
4. After all line exits are verified, run `python3 -B -P scripts/apa_ds1port_score.py "$art/gpu" "$null_score_dir" --compact-tri-null`. Require all ten null cells to pass. Check the mean of the 36 A1/A2 block means against r7's `mean_ms.B` in `lead/a61_r7/compact-timing.json`. The sanity band is 0.5 through 2.0 times r7, inclusive. On an invalid null or out-of-band result, stop for the lead before opening P block records. An invalid null leaves r7's defect record in force.
5. After every null cell and the sanity band pass, run `python3 -B -P scripts/apa_ds1port_score.py "$art/gpu" "$timing_score_dir" --compact-tri`. Each block's B value is the arithmetic mean of its two B measurements. Close DS1PORT-COMPACT-TIMING only if all ten P/B upper bounds are at most 1.05. A cell above 1.05 under a valid null is a measured regression and an acknowledged A15 defect.

Use fresh score directories. The staging archive preserves round 2's H2 stop and its supporting files. [ROUND2_MOVED.sha256](ROUND2_MOVED.sha256)
