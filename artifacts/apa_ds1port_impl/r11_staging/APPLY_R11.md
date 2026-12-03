# Apply r11

Lead handoff from dispatch `1d4a50ba0c075b1404ce7628d59ef53881cd0bb7` (A13 `61214bccc`, round-2 ruling `a5ea982de`), r10 GPU receipts `f4deee135`. The r11 manifest SHA-256 is `6819927abf1697684eb51343edb97ed7f609401d74d6e1135e84f9fb78cdf825`; the sidecar SHA-256 is `162b000e317b45a2f932c55d2db6b44c0fec3cf872ebb4d1a9d108160d0bc077`. Do not apply before ruling on the G4 conflict below.

## Open conflict for a lead ruling (G4)

`apa_ds1port_seal.py:84-87` (`verify()`) builds `mutants` from each `BUILD_*.json` `mutation` record and asserts the result equals `G0_SOURCES.json`. A13.2's registered MD6 string therefore changes `mutants.MD6.new` as well as `builds.MD6.module`. The round-2 ruling allows only `builds.MD6.module` to change. The staged `G0_SOURCES.json` follows the ruling, so `--verify-only` on the applied tree stops at line 87 with `G0 source map differs from r6`; the only differing key is `mutants.MD6.new` ([VERIFY_R11_DIAGNOSIS.log](VERIFY_R11_DIAGNOSIS.log)). `check_seal()` does not read `mutants`, so the staged lines, H1, H2, G2 and the dry runs are unaffected. If the ruling admits `mutants.MD6.new`, edit that one value in `payload/artifacts/apa_ds1port_impl/G0_SOURCES.json`, re-run `--reseal-r11` on the r10 manifest in a scratch export, and re-stage the manifest, sidecar and `APPLIED.sha256` (the reseal pins the new `G0_SOURCES.json` digest; nothing else moves).

## Apply

Run from the live worktree root. [PORT_A13.patch](PORT_A13.patch) is the review diff; the copy commands apply the exact payload bytes verified in the scratch export.

```bash
stage=artifacts/apa_ds1port_impl/r11_staging
art=artifacts/apa_ds1port_impl
builds=tensor_cuda/build-ds1port
sha256sum -c --quiet "$stage/LIVE_BEFORE.sha256" || exit
[ -e "$builds/round10/MD6" ] && exit 1
mkdir -p "$builds/round10" || exit
mv -- "$builds/MD6" "$builds/round10/MD6" || exit
mv -- "$builds/r11_staged/MD6" "$builds/MD6" || exit
while IFS= read -r file; do
    target=${file#"$stage/payload/"}
    cp -p -- "$file" "$target" || exit
done < <(rg --files "$stage/payload" | LC_ALL=C sort)
cp -p -- "$stage/STAGED_MANIFEST.json" "$stage/STAGED_MANIFEST.sha256" "$art/" || exit
sha256sum -c --quiet "$stage/APPLIED.sha256" || exit
CUDA_VISIBLE_DEVICES= timeout 600 python3 -B -P scripts/apa_ds1port_seal.py --check-seal || exit
```

The live r10 MD6 tree is moved aside to `tensor_cuda/build-ds1port/round10/MD6`, never deleted. The staged tree's module RUNPATH is `/usr/local/cuda-12.6/targets/x86_64-linux/lib` only.

## L160 host verification

Export the lead's applied commit, bind the live build trees read-only over the export's `tensor_cuda/build-ds1port`, supply the held files (`G8_NATIVE_B.json`, `G8_NATIVE_P.json`, `STAGED_MANIFEST.json`, `TEST_READS_A5.json`, `COPY_DEPS.json`, `G8_CPU_B.json`, `G8_CPU_P.json`, `round4|round5|round6_first/STAGED_MANIFEST.json`), bind (not link) `tensor_fork_apa_wt_apa2p` beside the export root, and give the outer Bubblewrap a private `/dev`. Check the seal, run H2 and G2, check the seal again, then run unchanged H1 last. After apply, `host/check.py r10` and `r11` bind the same MD6 tree (the `r11` variant adds a read-only bind of `r11_staged/MD6`, which no longer exists after the move; use `r10` there, or keep the `r11` variant for a pre-apply check).

```bash
art=artifacts/apa_ds1port_impl
stage=$art/r11_staging
CUDA_VISIBLE_DEVICES= timeout 7200 python3 -B -P "$stage/host/check.py" r10 "$live" "$scratch/h2" --jobs 8
mkdir -p "$scratch/g2/gpu" "$scratch/g2/work"
# one exit.json per base_ok line in $scratch/g2/gpu/<folder>/ with host_prerequisite true, then bind it over $art/gpu
CUDA_VISIBLE_DEVICES= DS1PORT_HOST_ONLY=1 PATH="$PWD/$stage/host:$PATH" \
    timeout 600 python3 -B -P "$stage/host/g2.py" "$live" "$scratch/g2/work" > "$scratch/G2.json"
```

H1 as in r10 (`scripts/apa_ds1port_h1.py`, P build, `DS1PORT_OUT` in scratch), last, because it rewrites `HARNESS_HOST_CHECK_A5.json` in the export.

## GPU queue and acceptance

Use the sealed manifest argv in the order of [RERUN.tsv](RERUN.tsv): `a13.first` (MD1, MD2, MD3, MD4, MD5 and the MD6 `append-rows` line), then `a13.logit` (the 25 MD6 logit lines). The step checks all 344 `base_ok` folders before each mutant line. Every re-run line is registered at exit 1 with its `mutation-mismatch.json`; any other exit fails the line (A12's exit-2 clause is withdrawn). Each line folder now also holds `arm_codes.json` with the raw arm return codes. The 469 runnable carried lines keep their folders ([CARRIED.tsv](CARRIED.tsv)); `device-restore` stays excluded (one device). The 31 staged commands have verified exit-78 dry runs ([DRY_RUNS.jsonl](DRY_RUNS.jsonl)).
