# DS1PORT-T1 round 2 report (Claude Opus 5.5 Agent seat)

**G2 to G5 all pass, so my part of the round passes.** G1 stands as round 1 recorded it. The six GPU lines are staged, each dry-runs to exit 78, and each is proven on the host. The round is accepted only when the lead's GPU lines give their registered outcomes.

There were two harness slips and two checker repairs, all recorded below with their receipts. The test files and gate rules were not changed.

- **Seat:** start 17:48:07Z, end 18:14Z. HEAD `5f50c7ca813708cd6f3011a14379e65f3b6039f3`.
- **Writes:** only under `artifacts/ds1t1/r2/` and `/tmp/ds1t1r2_*`.
- **None of:** git writes, deletes outside /tmp, GPU use, or subagents.

## Test files sha256
| file | start | end |
|---|---|---|
| tensor_cuda/tests/test_apa_ds1_pitched.py | 56fa7a0abb78185b75ad95b30091f60ab2eda4c41fc6d15bd0840128c2c5e508 | 56fa7a0abb78185b75ad95b30091f60ab2eda4c41fc6d15bd0840128c2c5e508 |
| tensor_cuda/tests/test_apa_p1f1_cpu.py | cf8fce1209602d2ce68b0f8ed8f16be4d131fdf4edf7741693e932ed99e592ad | cf8fce1209602d2ce68b0f8ed8f16be4d131fdf4edf7741693e932ed99e592ad |

- **Receipts:** `r2/START.log` and `r2/END_TEST_SHA256.txt`.
- **Round 1's files:** all 30 in `artifacts/ds1t1/` have the same sha256 as at start.
- **Test diff:** `r2/TESTS.diff`, sha256 113f98af…, the same as round 1's. Unchanged and read-only.

## G2: merged-tree CPU comparison — PASS

**Export.** Git archive of HEAD, with the two test files laid over it and the four "after" products copied in from `artifacts/ds1merge/PRODUCTS.json` (sha256 checked).
- Source tar sha256: d133761d5359debc6e9df9044d9d4810e791efc83054d65557361a31c1a98816.
- Receipts: `r2/EXPORT.log` and `r2/EXPORT_AFTER.json`.
- Reused before arms checked: CPU_BEFORE.json 104f1fd9… OK, DEFAULT_BEFORE.json 6ce067c5… OK, INTENDED_CHANGES_F1A2.json 84e597d0… OK.

**Slip 1 (L56: recorded, re-run into a fresh path; receipts in `r2/slip1_export_depth/`).**
- **What happened:** my first export sat at `/tmp/ds1t1r2_scratch/after`, one level deeper than M1 round 2's `/tmp/ds1merge_r2_after`. The comparator then reported one `unexpected` row: `tensor_cuda/tests/test_eng1.py::test_e6_terrain_writes_nothing`.
  - It fails in both arms.
  - Only git's message differs: "…up to mount point /tmp" before, "…/tmp/ds1t1r2_scratch" after.
- **Cause:** the test runs `git -C <export root> status`, and git names the parent of the bind-mounted root. So the depth of my harness path caused the row, not the test change.
- **Repair:** I re-ran all three after arms on `/tmp/ds1t1r2_after`, a direct child of /tmp as in M1 round 2.

**Arms.** Each ran in its own `systemd-run --user --scope -p MemoryMax=12G -p OOMPolicy=continue -p CPUWeight=50 --unit=ds1t1r2-<job>` scope, after a MemAvailable check of at least 12 GB (`*.floor`, e.g. 26,147,760 KiB). Commands are in `r2/G2B_*.command`.

| arm | exit | summary (verbatim) |
|---|---|---|
| G2B_DEFAULT (`--collect`) | 1 | `6782 tests collected, 93 errors in 132.47s (0:02:12)` |
| G2B_LAB (14 lab targets, importlib) | 0 | `51 tests collected in 3.14s` |
| G2B_CPU (`tensor_cuda/tests tc_signal/tests`) | 1 | `2140 failed, 3357 passed, 865 skipped, 2 warnings, 1 error in 342.91s (0:05:42)` |

- Before arm, for reference: `2140 failed, 3357 passed, 864 skipped`.
- Max RSS of G2B_CPU: 4.36 GB.
- G2B_CPU is longer than the 10-minute tool limit. I started its runner as a tool task and waited on its `.exit` file in the foreground; the turn did not end while it ran.

**Comparison.**
- Command (`r2/G2B_COMPARE.command`): `/tmp/ds1t1r2_after/scripts/tv1r2_compare.py cpu --before artifacts/ds1merge/r2/CPU_BEFORE.json --after …/G2B_CPU/outcomes.json --lab …/G2B_LAB/outcomes.json --before-default artifacts/ds1merge/r2/DEFAULT_BEFORE.json --default-collection …/G2B_DEFAULT/outcomes.json --intended …/INTENDED_CHANGES_F1A2.json`
- Exit 1. Raw verdict, verbatim:
  `{"passed": false, "unexpected": 0, … "collection_changes": 1, "excused_product_skips": 0, "counts": {"before_ids": 6348, "after_ids": 6348, "compared_phases": 18745}, …}`
- The only non-empty list is `collection_changes = ['tensor_cuda/tests/test_apa_ds1_pitched.py']`.

**Registered rule** (`r2/check_g2.py` → `r2/G2_VERDICT.txt`, exit 0): `G2 PASS under the registered DS1PORT-T1 pass rule`.
- The new file skips at module level on the CPU in both after arms: `Skipped: CUDA device required`.
- The new file is absent from both before arms.
- The R9 non-packed test passes.
- The R9 rows equal the before arm's.

**Checker repair.** My first checker also demanded that the packed R9 test pass in the suite arm. It skips in both arms (`APA_P1F1_PACKED_MODULE (Build F) not given`), so that requirement was mine, not the order's. It is kept as `check_g2_check1.py` with its output in `G2_VERDICT_check1.*`.

## G3: stub-removal mutants — PASS
- **Command:** `artifacts/ds1t1/r2/g3_mutants.sh`.
  - Each arm uses a scratch copy of the export's package, with exactly one line deleted (`G3_<arm>.diff`: `1924d1923`, then `1927d1926`).
  - It runs the R9 non-packed test with `APA_P1F1_SRC` pointing at the copy and CUDA hidden.
- **Result:** control exit 0, `1 passed`. `apa_eb3_pitched` exit 1, `1 failed`. `apa_eb4_pitched` exit 1, `1 failed`.
- **Verdict** (`G3_VERDICT.txt`, exit 0). Each mutant crashes at `tensor_cuda/tests/test_apa_p1f1_cpu.py:338: AssertionError`, verbatim: `assert "KeyError: 'apa_eb3_pitched'" == 'RuntimeError...TC_APA_PACKED'`, and the same for eb4.
- **Checker repair:** my first judging snippet tested `reason.startswith("AssertionError")`, but pytest reports a rewritten assert as "assert …". It is kept as `G3_VERDICT_check1.*`. The run outcomes are the same.

## G4: six GPU lines, staged and not run
- **Step script:** `artifacts/ds1t1/r2/ds1t1_gpu.py`, sha256 bb87bed6a13b4f58976bf381dea04447e7dc4e373060f148144b730d02d144b8.
- **Registry:** `r2/GPU_LINES.json` and `r2/GPU_LINES.tsv`. Run each line from the worktree root:

| line | argv | dry-run exit |
|---|---|---|
| ds1t1-after | `forge-gpu-run --min 480 --max 540 --label ds1t1-after -- timeout 460s python3 -B -P artifacts/ds1t1/r2/ds1t1_gpu.py step after` | 78 |
| ds1t1-md1 … md5 | same, with `--label ds1t1-md<n>` and `step md<n>` | 78 each |

| line | module imported | sha256 (equals the record) |
|---|---|---|
| after | `<ds1merge wt>/tensor_cuda/build-ds1merge/products/packed/_tensor_cuda.cpython-312-x86_64-linux-gnu.so`, via PYTHONPATH `<wt>/tensor_cuda:<that dir>` | 4766cc2e54dac4f868d02edea584284c88bafc2ca02111bb7355205871de6d21 (PRODUCTS.json after.engine) |
| md1 | `<ds1port wt>/tensor_cuda/build-ds1port/MD1/export/tensor_cuda/tensor_cuda/_tensor_cuda…so` | 09f8064d16281e89974ea6b456a1ef1838ea0052dc039826a1070836e905c9cf (BUILD_MD1.json) |
| md2 | …/MD2/… | 73701b60cacff518c61be8b80a237b34da6b88ed79ff3bcf30407870ceeef362 |
| md3 | …/MD3/… | 94bb5ede7dbf6eda66d149a772b7731058001f30059bfeadc8516295eeea9aa5 |
| md4 | …/MD4/… | 55a37f1d831d491af5f2852e3c4d5ff2291971eebc1a0a35c8df4bab90e54dc0 |
| md5 | …/MD5/… | 3b3f090e4ae692d19741c5f08b53fab0cf3325d7fcf8de6c79c34fce75514bc0 |

**What `step` does, in order:**
1. It runs `forge-gpu-lease-check --require-held` before any engine import or write, and refuses on a non-zero exit.
2. It creates the new output folder `artifacts/ds1t1/r2/gpu/ds1t1-<id>/` (`exist_ok=False`).
3. It checks these pins and refuses on any mismatch:
   - the module sha256 against the literal pin and against the source record;
   - `__init__.py`: dfc92989… for the merged package, d3960af1… for DS1's;
   - `apa_packed.py`: 0577524c…;
   - the test file: 56fa7a0a…;
   - TV1's `scripts/tv1r2_suite.py`: 8844b04e…
4. It runs the test file through `scripts/tv1r2_suite.py`.

**Judging, after each line, on the CPU:** `python3 -B -P artifacts/ds1t1/r2/ds1t1_gpu.py judge <id>`. Exit 0 means the registered outcome.
- **after:** all six IDs pass, exit 0, and the engine path is the pinned one.
- **md1–md4:** a call fails with `EB4 partition bits differ` or `EB4 row bits differ`.
- **md5:** a call fails with `append codes differ`, `append scales differ`, `append K prefix differs` or `append K tail changed`.
- **md1–md5, also:** the six IDs are collected, there is no collection skip or error, the engine path is pinned, and the exit is 1.

**Time budget.** 480 ≤ 540 − 30, with an inner timeout of 460 s. The basis is REV2's w1 line at the same sizes, which registered 480/500.

**Prediction (reasoning, unverified):** the mutants differ only where capacities differ, so the kills should come from `distinct-full-chunk`. The w1 cases use equal capacities and may pass on a mutant.

**Host proofs** (CUDA hidden; only `forge-gpu-lease-check` stood in, via PATH; output redirected to `/tmp/ds1t1r2_scratch/host`; `r2/host/HOST_EXITS.tsv`):
- **All six lines:** step exit 5 (pytest found no tests to run). `engine` is the pinned path above. The collection outcome is `('tensor_cuda/tests/test_apa_ds1_pitched.py', 'skipped', 'Skipped: CUDA device required')`, which means `tc._spo2` is present on all six builds. `lease_rc` is 0.
- **No-lease run:** exit 1, `refused: forge-gpu-lease-check --require-held rc=3 forge-gpu-lease-check: FORGE_GPU_LEASE is not set`, and no folder was created.
- **Existing folder:** exit 1, `FileExistsError: [Errno 17] File exists: '/tmp/ds1t1r2_scratch/host/ds1t1-after'`.
- **Judge self-test:**
  - On the host's skip outputs, all six judges refuse (`JUDGE_ON_HOST.tsv`, each 1).
  - On synthetic outcomes built from a real pytest report (`JUDGE_SELFTEST.tsv`): an EB4 kill gives md1 0 and md5 1; all-pass gives after 0 and md1 1.

**Known nit, not fixed:** the `pins` display action prints the module sha256 under the `"module"` key, which overwrites the path. It is not on the line's path, and I left the script as it is so that the dry runs and host proofs cover the staged bytes. GPU_LINES.json carries the module paths.

## G5: test reads under strace — PASS
- **Preflight:** strace 6.8 traces on the host (probe rc 0).
- **Command** (`r2/G5_STRACE.command`, run by `g5_strace.sh`): `strace -f -qq -e trace=openat,open,openat2,execve` over `tv1r2_suite.py`.
  - It runs from `/tmp/ds1t1r2_after`: the git archive with the two test files laid over and the declared products copied in.
  - It runs without bwrap, with CUDA hidden and both P1F1 module paths set.
  - It covers the new file and both R9 tests.
- **Result:** strace exit 0. pytest, verbatim: `2 passed, 1 skipped in 2.63s`. The new file skips at module level with "CUDA device required".
- **Classifier** (`g5_classify.py` → `G5_VERDICT.json`, exit 0): `passed: true`, `flagged: {}`.
- **Counts:** 12 tracked files, 6 tracked directories, 2 laid-over test files, 2 declared products (packed and non-packed .so), 1 export identity file, 3 pytest scratch paths, 1,919 system or Python runtime paths.
- **Failed probes, listed and not reads:**
  - 124 are torch's search of each sys.path entry for `nvidia/*/lib`;
  - 11 are bytecode probes;
  - 4 are probes in the home directory.
- **Zero** untracked reads, live-worktree reads or unclassified reads.
- **Residual:** the new file's test bodies run only on a GPU, so their reads are not traced. The traced paths cover its import and module skip.

## Changed files (all new, under `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1merge/artifacts/ds1t1/r2/`)
- `LEDGER.md`, `START.log`, `END_TEST_SHA256.txt`, `TESTS.diff`, `EXPORT.log`, `EXPORT_AFTER.json`
- `prepare_export.sh`, `run_cpu.sh`
- `G2B_*` (command, exit, floor, resources, sha256, summary, json.gz), `G2B_COMPARE.*`, `check_g2.py`, `check_g2_check1.py`, `G2_VERDICT*`
- `g3_mutants.sh`, `G3_*`
- `ds1t1_gpu.py`, `GPU_LINES.json`, `GPU_LINES.tsv`, `dryrun/`, `host/`
- `g5_strace.sh`, `g5_classify.py`, `G5_*`
- `slip1_export_depth/`

The lead's GPU output folders will be `r2/gpu/ds1t1-<id>/`. Scratch left in `/tmp/ds1t1r2_scratch/` and `/tmp/ds1t1r2_after/` (+ `.export.json`) is exempt from the no-delete rule.

## Changelog line for `tensor_cuda/CHANGELOG.md`
`2026-12-05 DS1PORT-T1 (r1 Codex, r2 Claude Opus 5.5): tests only. The R9 non-packed loader test also requires apa_eb3_pitched/apa_eb4_pitched to raise the exact R9 message and stay out of __all__. New test_apa_ds1_pitched.py: pitched against compact EB3/EB4, bitwise, both carries, on REV2 w1's two geometries and one distinct-capacity full-chunk case; the pitched append against the compact workspace; A6.3's three refusals leave bytes and revision unchanged. Requirement: REV2 DS1PR2-F02 (no production test called DS1's entries). Commit: <lead>.`

## Prior art
- **Mutation analysis** (DeMillo, Lipton and Sayward, "Hints on Test Data Selection", IEEE Computer 1978): the G3 stub deletions and G4's MD1–MD5 kill rule judge the tests by whether they kill seeded faults. The mutants are DS1PORT's own (Project-Tensor 2026); the stub-deletion operator and the per-line kill predicate are mine. Unverified; lead to check "DeMillo Lipton Sayward 1978 Hints on Test Data Selection". A comment at the code site cites it in `ds1t1_gpu.py` (judge).
- **Differential testing** (McKeeman, "Differential Testing for Software", 1998), as round 1 cited: pitched against compact on the same module. Unverified; lead to check.
- **Per-ID suite comparison and products export:** Project-Tensor TV1 and ENG7-M1 and DS1PORT-M1 round 2 (2026). I reused their tools unchanged; I added only the export at a matched path depth.
- **System-call tracing of file reads:** strace (open source, strace.io). The tracked/product classification follows ENG7-M1's M3 classes. The strace-to-class mapping in `g5_classify.py` is mine. No prior art known to me for that mapping beyond ENG7-M1.
- **Lease and pin guard:** REV2's w1 pattern (lease check first, new output folder, sha256 pins), Project-Tensor 2026. I added the source-record cross-check and the judge.