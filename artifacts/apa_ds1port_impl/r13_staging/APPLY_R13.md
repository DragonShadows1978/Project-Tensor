# Apply r13

**Hold for the lead.** H2 is RED and L56(b) stopped the seat. This document records the staged procedure for review. [H2_SUMMARY.tsv](H2_SUMMARY.tsv)

Lead handoff for APA-DS1PORT-I1 A14 round 2 at `273f1e1b643b52c7e22134beb7bcb04ca0c47a31`. The staged manifest SHA-256 is `bec81287a6419808b4e4fff3017b6815b3f10f066d2860923062764c2c963328`. The sidecar SHA-256 is `849f8f9b1fdbc8873b08503bbd095b6c6ce2ba19fba00eeb16a828e4d988a3cf`. The patch contains the four script changes. [PORT_A14R2.patch](PORT_A14R2.patch)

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

Export the applied commit to a fresh scratch root as in r12 L160. Supply the held CPU receipts from `lead/l160_r12/ds1r12_held.tsv` with SHA-256 verification. Bind the live build trees and the sibling apa2p worktree read-only and give Bubblewrap a private `/dev`. Run in the export with `CUDA_VISIBLE_DEVICES=` and `PYTHONDONTWRITEBYTECODE=1`.

1. Run `--check-seal` and `--verify-only` with the original repository metadata visible read-only for the baseline blob checks.
2. Export the r12 scorer with `git --no-optional-locks show 040a15b0d:scripts/apa_ds1port_score.py` to a temporary file called `$r12_scorer`. Run `timeout 600 env OPENBLAS_NUM_THREADS=1 python3 -B -P "$stage/host/g1.py" "$r12_scorer" "$scratch/g1" --scorer-only` with `$scratch` outside the export. Compare the estimator and scorer rows to the seat receipt. [G1.json](G1.json)
3. Run `timeout 7200 nice -n 19 python3 -B -P "$stage/host/h2.py" "$live" "$scratch/h2" --jobs 8`. The A13 host observer uses the admitted host lease check and launch tracer. Compare all 360 lines and their three worker outcomes. [H2_ROWS.tsv](H2_ROWS.tsv)
4. Check the seal again. Run the unchanged `scripts/apa_ds1port_h1.py` last with the P build and the environment from r12 L160. Compare the ten compact rows to the pinned `HARNESS_HOST_CHECK_A5.json`.

## GPU queue and acceptance

1. Use the lead's runner and the existing GPU block and 25 GB free-space gates. Run all 360 lines in the order given by `NEW.tsv`, using the applied manifest's exact argv. Require live exit 0 for every line and stop on any other exit. [NEW.tsv](NEW.tsv)
2. Immediately before each runnable line, call `wait_for_quiet()` from the staged lead helper in the runner, before the GPU lease. Keep each line in the queue and record the returned boolean as `quiet` in its run receipt. The helper checks the process command lines, running systemd user units and the 1-minute load average. It waits in 60-second steps for up to 15 minutes. At the limit, proceed with the line and record `quiet: false`. Report the count of lines with `quiet: false`. Keep the runner's block admission in effect across the wait. [quiet_gate.py](lead/quiet_gate.py)
3. After all line exits are verified, run `python3 -B -P scripts/apa_ds1port_score.py "$art/gpu" "$null_score_dir" --compact-tri-null`. Require ten passing cells. For each cell, compare the mean of the 36 per-block A1/A2 means in `compact-tri-null.json` to the r7 `mean_ms.B` in `lead/a61_r7/compact-timing.json`. The registered band is 0.5 through 2.0 times the r7 value, inclusive. An out-of-band cell stops for the lead. An invalid null cell returns the instrument to the lead and leaves the r7 defect record in force. In that case, keep every P block file unopened and end the scoring sequence.
4. After every null cell and the sanity band pass, run `python3 -B -P scripts/apa_ds1port_score.py "$art/gpu" "$timing_score_dir" --compact-tri`. Each block's B value is the arithmetic mean of its two B arm measurements. Close DS1PORT-COMPACT-TIMING if all ten P/B upper bounds are at most 1.05. Any above 1.05 under the valid null is a measured regression and remains an acknowledged defect for A15.

Use fresh score directories. Null blocks are stored in A1/A2 order and the P/B report stores triples in A1/A2/P order. The dry receipts contain all 360 exit-78 commands. The carried list includes the 120 r12 null receipts. [DRY_RUNS.jsonl](DRY_RUNS.jsonl), [CARRIED.tsv](CARRIED.tsv), [SUPERSEDED.tsv](SUPERSEDED.tsv)
