# Apply r8C

Apply after the r7 queue finishes and the four [A9.1 diagnostics](DIAGNOSTICS.md) select C. Run from the live r7 worktree root.

```bash
stage=artifacts/apa_ds1port_impl/r8_staging
variant=C
while IFS= read -r file; do
    target=${file#"$stage/$variant/payload/"}
    cp -p -- "$file" "$target" || exit
done < <(rg --files "$stage/$variant/payload" | LC_ALL=C sort)
cp -p -- "$stage/$variant/STAGED_MANIFEST.json" artifacts/apa_ds1port_impl/STAGED_MANIFEST.json || exit
cp -p -- "$stage/$variant/STAGED_MANIFEST.sha256" artifacts/apa_ds1port_impl/STAGED_MANIFEST.sha256 || exit
sha256sum -c "$stage/$variant/APPLIED.sha256" || exit
CUDA_VISIBLE_DEVICES= python3 -B -P scripts/apa_ds1port_seal.py --check-seal
```

`APPLIED.sha256` pins the files verified in the scratch export. [R7_INPUTS.json](R7_INPUTS.json) lists the original r7 build and receipt pins. [A9_ARCHIVE_DIFF.json](A9_ARCHIVE_DIFF.json) records the four inherited archive discrepancies. Include the pinned live receipt copies when preparing the applied archive for L160 and account for the reconciliation separately. Run H1 in scratch since its outputs include a sealed receipt. Run H2 with the real build trees bound read-only and a private standard-device `/dev`, using [host/check.py](host/check.py) from the applied scratch export.

The [C L118 plan](C/L118.tsv) lists carry-over and re-run folders. The four diagnostic receipts precede all other GPU work. Run the remaining r8 nonmutant jobs first and then the mutants. The step script reads each mutant prerequisite from its manifest-selected folder.

Run the content check after the GPU queue.

```bash
python3 -B -P scripts/apa_ds1port_a9_content.py > artifacts/apa_ds1port_impl/A95_R8C.json
```

The 32K copy line is in `base_ok` with expected exit 0. Score the owner's speed bar from the registered cells after live execution.
