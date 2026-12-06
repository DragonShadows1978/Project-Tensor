# Apply r10

Lead handoff from dispatch `1387e3cf94ed4414b023627a5772c8d22e727ad7`, with r9 GPU receipt commit `016105a0b`. The r10 manifest SHA-256 is `d149f2e2c4073aa4ce238776bf376a5cbedcbc0bd448d6015270a7f3cf8f6550`. The sidecar SHA-256 is `a52dcb607e4116332dc90b8c75d119370ef302a1880289d761a78cf14d59aab4`.

Run the following from the live worktree root when ready to apply r10. [PORT_A12.patch](PORT_A12.patch) is the review diff. The copy commands apply the exact payload bytes verified in the scratch export.

```bash
stage=artifacts/apa_ds1port_impl/r10_staging
art=artifacts/apa_ds1port_impl
sha256sum -c "$stage/LIVE_BEFORE.sha256" || exit
while IFS= read -r file; do
    target=${file#"$stage/payload/"}
    cp -p -- "$file" "$target" || exit
done < <(rg --files "$stage/payload" | LC_ALL=C sort)
cp -p -- "$stage/STAGED_MANIFEST.json" "$stage/STAGED_MANIFEST.sha256" "$art/" || exit
sha256sum -c "$stage/APPLIED.sha256" || exit
CUDA_VISIBLE_DEVICES= timeout 120 python3 -B -P scripts/apa_ds1port_seal.py --check-seal || exit
```

## L160 host verification

Export the lead's applied commit, mount the live dispatch build trees read-only over the export's `tensor_cuda/build-ds1port`, and supply manifest-pinned held files as in r9. Give the outer Bubblewrap mount a private standard `/dev` and confirm the NVIDIA and alternate GPU nodes are absent. Check the seal, run H2 and G2, check the seal again, then run unchanged H1 last. The H2 checker launches the exact worker argv. Its sole stand-in is `forge-gpu-lease-check`. The A7 tracer records the launches and lets the parent continue after a verified no-device stop. H1 writes its three receipt files inside the export.

From the export root, run these H2 and G2 commands. `scratch` is a fresh directory under `/tmp`. `live` is the live worktree root. The G2 regression control uses the dispatch observer exported into scratch. G2 reads the existing r7 receipts from `live`.

```bash
art=artifacts/apa_ds1port_impl
stage=$art/r10_staging
CUDA_VISIBLE_DEVICES= timeout 6600 python3 -B -P "$stage/host/check.py" r10 "$live" "$scratch/h2" --jobs 8
mkdir -p "$scratch/g2-out"
git --no-optional-locks -C "$live" show 1387e3cf94ed4414b023627a5772c8d22e727ad7:scripts/apa_ds1port_harness/append_rows.py > "$scratch/r9_append_rows.py"
root=$PWD
build=$root/tensor_cuda/build-ds1port/P
CUDA_VISIBLE_DEVICES= DS1PORT_ARM=P DS1PORT_OUT="$scratch/g2-out" APA_AB1_OUT="$scratch/g2-out" \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    PYTHONPATH="$build/export/tensor_cuda:$build:$root/scripts/apa_ds1port_harness" \
    timeout 180 python3 -B -P "$stage/host/check_h.py" "$live/$art/gpu" "$scratch/r9_append_rows.py" > "$scratch/G2.json"
```

## GPU queue and content acceptance

Use the sealed manifest argv and the order in [RERUN.tsv](RERUN.tsv). Keep the 377 accepted folders in [CARRIED.tsv](CARRIED.tsv), including the four probes behind A11.4's G_ACTS verdict. `device-restore` remains excluded for the registered one-device reason. The 123 staged commands have verified exit 78 dry-run receipts.

1. Run `a12.first`, the 25 base logit lines.
2. Run `a12.remaining`, including the 14 lead overlap labels. Apply the existing quiet-CPU hold to all speed timing lines.
3. Check all 344 `base_ok` folders for their registered exits, then run `a12.mutants`. Each MD6 logit line counts as killed on exit 1 or on exit 2 with a CUDA error traceback through `append_pitched`. Check every other mutant against its registered exit. The manifest records exit 1 for all 31 mutants.
4. Run A12.4 against the actual r10 receipts. The checker compares completed r7 arms, including the decode append JSON and standalone append-row array content. The 32K copy and speed arms without a completed r7 counterpart use their sealed line checks. The 32K copy-memory diagnostic's r7 arm stopped at the recorded OOM.

```bash
timeout 120 python3 -B -P scripts/apa_ds1port_a9_content.py --candidate-suffix r10 > artifacts/apa_ds1port_impl/A124_R10.json
```
