# Apply r8R

Apply after the r7 queue finishes and the four [A9.1 diagnostics](DIAGNOSTICS.md) select R. Run from the live r7 worktree root.

The A10 manifest SHA-256 is `8aeb19a64bd3695ca81a8062992ade88ed607504cc9cfa1309dbf12503c16a02`.
Its sidecar SHA-256 is `8d119361377d70367db44bf08b1c772f87a40ee3c54cb94d156043757d90c40c`.
[PORT_A10_SEAL.patch](PORT_A10_SEAL.patch) patches the r7 seal tool to SHA-256
`c43608b000252c7756e30bb03cf8c7069adc6a6252892413f446d2d06b03dc79`.

```bash
stage=artifacts/apa_ds1port_impl/r8_staging
variant=R
patch --batch --forward --fuzz=0 --dry-run -p1 < "$stage/PORT_A10_SEAL.patch" || exit
patch --batch --forward --fuzz=0 -p1 < "$stage/PORT_A10_SEAL.patch" || exit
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

The [R A9 L118 plan](R/L118.tsv) and the [A10 split entry](R/A10_RERUN_DELTA.json)
list carry-over and re-run folders. Schedule all four LSTM lines before mutants.
The 40-ID cap adds `suite-021-04` in `base_ok` with 11 overflow IDs and expected exit 0.
A9 already scheduled `suite-021-01`, `suite-021-02` and `suite-021-03` for r8.
The applied seal tool's `--collection-catalogue` command emits the current full-file IDs for a future seal. The four diagnostic receipts precede all other GPU work. Run the remaining r8 nonmutant jobs first and then the mutants. The step script reads each mutant prerequisite from its manifest-selected folder.

The 32K copy run keeps B and P SP. The 32K speed runs keep FLASH and SP in their original relative order. DS1PORT-SPTK8-32K-CAPACITY is a temporary limitation pending the lead. Report the missing SP-tk8 cell to the owner as a conflict with the every-cell bar. The 17 Qwen3-4B speed lines lacking an accepted r7 exit at sealing have r8 output folders.
