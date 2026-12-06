# Apply r12

Lead handoff for APA-DS1PORT-I1 A14 at `428fdabbd0c500660edbd05e0105b65be76327f3`. The r12 manifest SHA-256 is `9b677c35bdf48733efd4f6ded015a90c39445448ffc1b6186d0e79bd8e623f6a`. The sidecar SHA-256 is `3abcb745a7f100bb340728eb88d003e0cee55075747f79a1234e51193004f376`. [PORT_A14.patch](PORT_A14.patch) is the review diff. The copy commands install the bytes tested in the scratch export.

## Apply from the live worktree root

```bash
set -e
stage=artifacts/apa_ds1port_impl/r12_staging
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

Export the applied commit to a fresh scratch root as in r11 L160. Supply the held CPU receipts and copy in the applied r12 manifest with SHA-256 verification. The other held paths follow `lead/l160_r11/ds1r11_held.tsv`. Bind the live build trees and the sibling apa2p worktree read-only and give Bubblewrap a private `/dev`. Run with `CUDA_VISIBLE_DEVICES=`, `PYTHONDONTWRITEBYTECODE=1`, and the export as the working directory.

- Run `--check-seal` and the unchanged `--verify-only`. For `--verify-only`, give Git read access to the repository metadata so its existing baseline blob checks can run.
- Export the r11 scorer with `git --no-optional-locks show 84775e5a4:scripts/apa_ds1port_score.py` to a temporary file called `$r11_scorer`. Run `timeout 600 python3 -B -P "$stage/host/g1.py" "$r11_scorer" "$scratch/g1" --scorer-only` where `$scratch` is outside the export, and preserve stdout as the scorer receipt.
- Run `timeout 7200 nice -n 19 python3 -B -P "$stage/host/h2.py" "$live" "$scratch/h2" --jobs 8`. The observer uses the A13 host lease check and launch tracer with the live r11 build mounts. Check the 240 rows against [H2_ROWS.tsv](H2_ROWS.tsv).
- Check the seal again. Run `scripts/apa_ds1port_h1.py` last, with the P build and the environment from r11 L160. H1 writes its receipts inside the scratch export. Compare its ten `compact-timing` rows with the pinned H1 record.

## GPU queue and acceptance

1. Run the 120 lines in [NEW.tsv](NEW.tsv) in order using the applied manifest's exact argv. Use the existing 25 GB free-space stop and the registered live exit 0 for each line. Stop for the lead on an unexpected exit.
2. Score the null with `python3 -B -P scripts/apa_ds1port_score.py "$art/gpu" "$null_score_dir" --compact-null`. Require ten passing cells and a valid sanity band in all ten cells before proceeding. For each cell, use the mean of the two equally sized Build B arm means, `(mean_ms.A1 + mean_ms.A2) / 2`. The registered band is 0.5 to 2.0 times that cell's `mean_ms.B` in `lead/a61_r7/compact-timing.json`. An invalid null goes back to the lead for instrument re-registration. An out-of-band cell or unexpected exit stops for the lead.
3. After step 2 passes, run the 120 lines in [RERUN.tsv](RERUN.tsv) in order using the applied manifest's exact argv and the same exit and free-space rules. Score with `python3 -B -P scripts/apa_ds1port_score.py "$art/gpu" "$timing_score_dir" --compact`. Use `mean_ms.B` for the sanity band and the registered P/B upper bound of 1.05. Close DS1PORT-COMPACT-TIMING when every cell passes. Any failing P/B cell under a valid instrument remains an acknowledged defect for A15.

The score output directories are fresh paths. Block pairs are in A1/A2 column order in `compact-null.json` and B/P column order in `compact-timing.json`. [CARRIED.tsv](CARRIED.tsv) records the retained folders and exits. [DRY_RUNS.jsonl](DRY_RUNS.jsonl) records the 240 exit-78 dry runs.
