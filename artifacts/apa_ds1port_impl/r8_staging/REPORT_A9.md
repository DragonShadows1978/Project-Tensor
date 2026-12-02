# APA-DS1PORT-I1 A9 seat report

**RED.** Both alternatives are staged. H1, H2, both re-seals, the F CPU check and both content-check controls passed. The `abb8fb69b` archive comparison has four inherited receipt discrepancies. G6 failed when shell expansion during document generation temporarily wrote the live seal and scripts. The original r7 files were restored, the full r7 seal passed, and the two staged alternatives remain independently verified. [Incident ledger](LEDGER_A9.md) · [Recovery receipt](INCIDENT_A9/RESTORED_R7.txt) · [Archive comparison](A9_ARCHIVE_DIFF.json)

- A8.1 adds `--dev-bind /dev /dev` at [apa_ds1port_test_inputs.py:126](C/payload/scripts/apa_ds1port_test_inputs.py#L126).
- A9.1 runs one real copy or speed prefill per build at [apa_ab1_jobs.py:35](C/payload/scripts/apa_ds1port_harness/apa_ab1_jobs.py#L35). Pool sampling is available through an engine profiler that synchronizes and can affect the allocation state. The passive diagnostic records those fields as `not exposed`. It records the first failing slice, requested bytes and pre-allocation sample index without propagating the error to the runner. The four GPU diagnostic receipts determine A9.2. [Diagnostic handoff](DIAGNOSTICS.md)
- F runs at [apa_ab1_arms.py:304](C/payload/scripts/apa_ds1port_harness/apa_ab1_arms.py#L304) before SP prefill allocates. The diagnostic observes the original allocation path. [Caller census](CALLERS_A9.md)
- R filters SP-tk8 from the 32K copy and speed jobs and records DS1PORT-SPTK8-32K-CAPACITY. Applying R creates a missing cell in the owner's speed bar and leaves the conflict for the owner. [R step code](R/payload/scripts/apa_ds1port_step.py#L165)

| Variant | SHA-256 | Carried | Re-run | Dry exit 78 | Patch and apply |
|---|---|---:|---:|---:|---|
| C | `fc1f2682f073723e8e9851182f3fdc0d26112a1e0b4e7a1163ba2a4dede8e0c1` | 341 | 158 | 158/158 | [Patch](PORT_A9_C.patch) · [Apply](APPLY_R8_C.md) |
| R | `cfd938bde4e47c8c2208c1e8c0eb66398d653082b1fde8d462f0210d01dfdd26` | 402 | 97 | 97/97 | [Patch](PORT_A9_R.patch) · [Apply](APPLY_R8_R.md) |

Both replays applied at fuzz zero from the live r7-pinned starting files and matched the scratch checksums. Each re-seal verified 11 engine modules, 48 source pins per build, five auxiliary modules, 356 fixture copies, 36 CPU receipts and the token input. [C manifest](C/STAGED_MANIFEST.json) · [R manifest](R/STAGED_MANIFEST.json) · [C folders and exits](C/L118.tsv) · [R folders and exits](R/L118.tsv) · [C dry journal](C/DRY_RUNS.jsonl) · [R dry journal](R/DRY_RUNS.jsonl) · [Input hashes](R7_INPUTS.json)

R assigns r8 folders to 17 4B speed lines that lacked accepted r7 receipts when sealed. The three LSTM suite shards also re-run. Their live r7 receipts failed `AssertionError: collection differs from sealed file` at 128 collected versus 117 sealed IDs. H2 sees the registered CUDA collection skip for those rows. Their GPU collection mismatch is open. [Suite row receipts](H2_PREVIOUS_FAILURES.tsv)

H1 passed 76/76. The r7 and r8C gate contents match after accounting for the slice source-line locations. F ran on the CPU stand-in in all eight build-label, role and length combinations. Output and resident bytes matched. [H1](C/H1.json) · [F CPU](C/F_CPU.json)

H2 passed 499/499 for C and 499/499 for R with no sealed tool wrapper and real pytest collection or the registered no-device stops. The 29 nested rows and all 32 former r7 failures passed the host proof. The original r7 archive's own `COPY_DEPS.json` differs from its local seal pin, and it omits `G8_NATIVE_B.json`, `G8_NATIVE_P.json` and `TEST_READS_A5.json`. [By step](H2_SUMMARY.tsv) · [C H2](C/H2.json) · [R H2](R/H2.json)

A9.5 compared 247 completed r7 receipt files against themselves (exit 0). A one-byte change to the Kt count in a scratch copy of the 32K B SP receipt produced exit 1 with one mismatch. [Checker](C/payload/scripts/apa_ds1port_a9_content.py) · [Self control](C/A95_SELF.json) · [Edited control](C/A95_EDITED.json)

No GPU job, product edit, build, Git write or deletion was performed. The incidental content-check copy was retained in the incident record after restoring the live path. Used read-only `git check-ignore` outside the allowed Git verb list. Raw attempts, logs and exports remain under `/tmp/ds1port_a9.zQqoqU`. [L160 inventory](L160_FILES_A9.txt)

The lead's GPU diagnostics, chosen r8 queue, C content comparison if selected, A6.1 and owner speed bars, and L160 remain open.

## Prior art

Bubblewrap (2016) and Linux mount namespaces (2002) supply the bind mechanism. PyTorch (Paszke et al., 2019) supplies the allocator counters and `empty_cache()`. Project-Tensor A5.5 and A7 (2026) supply the pre-slice reading and no-device tracing patterns. SHA-256 is NIST FIPS 180-4 (2015). A9 chooses the device-bind placement, sample and release sites, and receipt fields. API and release dates are unverified — lead to check `bubblewrap 2016 initial release`, `Linux 2.4.19 mount namespace` and `PyTorch empty_cache caching allocator memory stats`.

## CHANGELOG

2026-12-02 · APA-DS1PORT-I1 A9 · Stage r8C and r8R for the nested-device bind, four 32K SP-tk8 allocator probes, torch cache-release or residency handling, and the r7 content check. Commit pending lead application.
