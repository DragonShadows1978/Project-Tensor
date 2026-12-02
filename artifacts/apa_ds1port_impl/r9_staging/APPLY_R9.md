# Apply r9

Run from the live worktree root after the r8 queue finishes. The r9 manifest SHA-256 is `ff68cfdbf3996f3c6c4c227269664034bfa18bfb16c6a1ec5c15416aa3d6609b`. The sidecar SHA-256 is `a8472a86e5c691379f4bd57744196f4c50a748d25a08e1498a73f61ce0e21c1f`.

```bash
stage=artifacts/apa_ds1port_impl/r9_staging
art=artifacts/apa_ds1port_impl
sha256sum -c "$stage/LIVE_BEFORE.sha256" || exit
while IFS= read -r file; do
    target=${file#"$stage/payload/"}
    cp -p -- "$file" "$target" || exit
done < <(rg --files "$stage/payload" | LC_ALL=C sort)
cp -p -- "$stage/STAGED_MANIFEST.json" "$stage/STAGED_MANIFEST.sha256" "$art/" || exit
sha256sum -c "$stage/APPLIED.sha256" || exit
CUDA_VISIBLE_DEVICES= python3 -B -P scripts/apa_ds1port_seal.py --check-seal || exit
```

[PORT_A11.patch](PORT_A11.patch) is the six-file review diff. The copy commands above apply those exact payload bytes. [APPLIED.sha256](APPLIED.sha256) pins the result verified in the scratch export. For L160, check the seal and run H2 with the dispatch build trees mounted read-only and an outer private standard-device `/dev`. Supply the manifest-pinned CPU receipts that are absent from the archive or differ from the tracked receipt. Run H1 last or bind its three output paths to scratch files. H2's only stand-in is the no-device host lease check. The tracer records launches and continues after verified no-device stops.

## Queue

Use the commands from the sealed manifest in the order of [L118.tsv](L118.tsv). The manifest's `a11` contains the same four groups. The quiet-CPU requirements for timing lines continue to apply.

1. Run the four `a11.first` probes. For each receipt compute the last-sample residual minus the arm-start residual, where residual is total bytes minus free bytes minus torch reserved bytes minus the sum of the store bytes. Any rise greater than 300,000,000 bytes stops the queue for diagnosis. If all four rises are at most 300,000,000 bytes and any probe fails, stop for the registered residency ruling. Proceed when all four outcomes are `prefill_complete` and all four rises are at most 300,000,000 bytes.
2. Run the thirteen 32K copy and speed lines in `a11.next`.
3. Run `a11.remaining`. Use the 373 r7/r8 receipts at the carried folders in the manifest.
4. Verify every `base_ok` folder contains its registered exit, then run `a11.mutants`. The step also checks those receipts itself.

After the queue, run the content check against the actual r9 folders.

```bash
python3 -B -P scripts/apa_ds1port_a9_content.py --candidate-suffix r9 > artifacts/apa_ds1port_impl/A116_R9.json
```

The previously incomplete 32K SP-tk8 arms use their sealed per-line checks. [A116_EXITS.txt](A116_EXITS.txt) records the checker controls. [H2_ROWS.tsv](H2_ROWS.tsv) and [DRY_RUNS.jsonl](DRY_RUNS.jsonl) cover all 127 re-run labels.
