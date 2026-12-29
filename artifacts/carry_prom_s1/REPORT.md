# CARRY-PROM-S1 — PASS

**K0–K4 passed.** The promotion module was built from `carry-prom` tip `49a8a03f7ed5abee764ec32aac232cfc935bd33a`. All 106 CPU tests passed, all 14 dry runs returned 78, and all 28 wrong-engine checks refused before launch.

The build is retained for the lead’s candidate installation. No GPU work or production installation was performed.

## 1. Build

**Module**

`/mnt/ForgeRealm/tmp/carryprom/build/source/tensor_cuda/tensor_cuda/_tensor_cuda.cpython-312-x86_64-linux-gnu.so`

**Module SHA-256**

`4a839892c005b31b291ae69de5a030d1422e31a358baaf2a9159d1e50aea8809`

**Build-input archive SHA-256**

`df4471fef41ae582d927a28401d6b37e569b8b3009210b373db9e7b6b7f9aa7f`

The build used CARRY-I1’s four archived source paths, without overlays or additional compiler flags.

### Commands

Configure — **exit 0**

```bash
timeout 300s nice -n 19 cmake \
  -S /mnt/ForgeRealm/tmp/carryprom/build/source/tensor_cuda \
  -B /mnt/ForgeRealm/tmp/carryprom/build/obj \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=89 \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.6/bin/nvcc \
  -DFETCHCONTENT_SOURCE_DIR_PYBIND11=/mnt/ForgeRealm/Project-Tensor/tensor_cuda/build/_deps/pybind11-src \
  -DFETCHCONTENT_FULLY_DISCONNECTED=ON
```

Build — **exit 0**

```bash
timeout 1700s nice -n 19 cmake \
  --build /mnt/ForgeRealm/tmp/carryprom/build/obj -j 4
```

CPU import with `CUDA_VISIBLE_DEVICES=99` passed. The loaded module matched the build path and digest. `ApaDecodeSession`, `packed_run`, `packed_append`, `packed_prefill`, `_session_decode`, `_session_allocate` and `_session_require_device` were present.

Receipts — [BUILD.json](artifacts/carry_prom_s1/BUILD.json), [K1.json](artifacts/carry_prom_s1/K1.json).

## 2. Gate verdicts

All receipt paths in this table are under `artifacts/carry_prom_s1/`.

| Gate | Verdict | Evidence | Receipt |
|---|---|---|---|
| K0 | PASS | 13 source pins, two helpers and both module pins inventoried. Exactly three changes. | [K0.json](artifacts/carry_prom_s1/K0.json) |
| K1 | PASS | Configure 0, build 0, CPU import passed. | [K1.json](artifacts/carry_prom_s1/K1.json) |
| K2 | PASS | 106 passed, zero skipped or failed, clean export. | [K2.json](artifacts/carry_prom_s1/K2.json) |
| K3 | PASS | 14/14 exits 78, matching argv and budgets. 28/28 refusals. | [K3_CLEAN_EXPORT.json](artifacts/carry_prom_s1/K3_CLEAN_EXPORT.json) |
| K4 | PASS | Exact authorized write set plus six pre-existing ignored logs. | [K4.json](artifacts/carry_prom_s1/K4.json) |

### K2 CPU suite

| Test file | Passed |
|---|---:|
| `test_carry_prom_f1.py` | 14 |
| `test_carry_prom_default.py` | 8 |
| `test_carry_i1_dispatch.py` | 26 |
| `test_carry_i1_rule.py` | 18 |
| `test_apa_p1d_policy.py` | 40 |
| **Total** | **106** |

The full clean-export archive SHA-256 was `caabadf6c2e7469a8981438d15d971f2cad99e55bc20214ecad5a1d820278508`. Its installed engine matched R-B1.

## 3. K0 pin census

SHA-256 values below use 12-character prefixes. [K0.json](artifacts/carry_prom_s1/K0.json) records every full old and new digest.

| Pin | Old | New | Changed |
|---|---|---|---|
| `artifacts/apa_p1d/packed_e_q_table.json` | `1897fedd2a8d` | `1897fedd2a8d` | No |
| `docs/APA.md` | `0c1c6170d6c8` | `0c1c6170d6c8` | No |
| `scripts/carry_i1_build.py` | `7efada6fd857` | `7efada6fd857` | No |
| `scripts/carry_i1_gpu_rows.py` | `b17fc9cb8300` | `b17fc9cb8300` | No |
| `scripts/carry_i1_suite.py` | `b0b3a09830db` | `b0b3a09830db` | No |
| `tensor_cuda/tensor_cuda/apa_packed.py` | `873f9d366a34` | `ba9d09200dbf` | **Yes** |
| `tensor_cuda/tensor_cuda/apa_sp2.py` | `003928ccfb9d` | `85ed9884edc1` | **Yes** |
| `tensor_cuda/tests/apa_sp1_1_reference.py` | `3c20289a6de0` | `3c20289a6de0` | No |
| `tensor_cuda/tests/apa_sp1_reference.py` | `aadbaaa1ff83` | `aadbaaa1ff83` | No |
| `tensor_cuda/tests/carry_i1_reference.py` | `a59acdffd073` | `a59acdffd073` | No |
| `tensor_cuda/tests/test_apa_p1d_policy.py` | `5bc63c75c7c7` | `5bc63c75c7c7` | No |
| `tensor_cuda/tests/test_carry_i1_dispatch.py` | `19e871d11328` | `19e871d11328` | No |
| `tensor_cuda/tests/test_carry_prom_default.py` | `9285131dfb4b` | `9285131dfb4b` | No |
| Helper `gpu_line.py` | `9a1224732424` | `9a1224732424` | No |
| Helper `gpu_step.py` | `a51319e1b69f` | `a51319e1b69f` | No |
| `cpu_sha256` | `f839953f84cc` | `4a839892c005` | **Yes** |
| `signal_sha256` | `b86f2807f3bf` | `b86f2807f3bf` | No |

All source and helper pins matched the worktree and clean export. The signal pin was preserved. Its live binary was outside CPU scope.

## 4. Re-staged plan

[GPU_LINES.json](artifacts/carry_prom/GPU_LINES.json)

**Old SHA-256**

`480e4179839e2b7e6d39e1070e512c65a9100f82b6e843330dc22b37d2549ba1`

**New SHA-256**

`b4c59a5c38213b29909cd2aecbf2879e4705eabc188291196b70366c8b154917`

The old plan matched `4b687ad7a` byte-for-byte. The new plan differs only at the three hash values listed above. Line contents, ordering, budgets, helpers and inner timeouts are unchanged.

Receipt — [RESTAGE.json](artifacts/carry_prom_s1/RESTAGE.json).

**Lead-run dependency:** The unchanged launcher uses `cpu_sha256` during dry runs. Live execution requires `CARRYPROM_ENGINE_SHA256` from the candidate installation receipt and the new sealed-plan digest. The installed engine must match R-B1.

## 5. K3 dry runs and refusals

All lines retained `--min 540 --max 600 --margin 60` and the 520-second inner timeout.

| Line, in registered order | Dry exit | Wrong-engine checks |
|---|---:|---:|
| `K45_2047` | 78 | 2/2 refused |
| `K45_2048` | 78 | 2/2 refused |
| `K45_2049` | 78 | 2/2 refused |
| `K45_2050` | 78 | 2/2 refused |
| `K45_4096` | 78 | 2/2 refused |
| `K45_4097` | 78 | 2/2 refused |
| `K45_8192` | 78 | 2/2 refused |
| `K45_witness` | 78 | 2/2 refused |
| `APA_DS1` | 78 | 2/2 refused |
| `APA_P1_PF2` | 78 | 2/2 refused |
| `terrain_parent` | 78 | 2/2 refused |
| `signal2` | 78 | 2/2 refused |
| `signal3` | 78 | 2/2 refused |
| `dlpack` | 78 | 2/2 refused |

The negative control used the actual CARRY-I1 E binary, SHA-256 `f839953f84cc505a394ca8c8e2b12e3a06ba817ad820edc4283a7851fb73739d`.

Every line produced both expected pre-launch refusals under the respective supplied digest.

```text
ValueError: engine sha256 mismatch
ValueError: CPU module pin
```

Bubblewrap started with devices hidden. The standalone lease prerequisite returned exit 3 with the following first unmet requirement.

```text
forge-gpu-lease-check: FORGE_GPU_LEASE is not set
```

Receipts — [DRY_RUNS.json](artifacts/carry_prom/DRY_RUNS.json), [HOST_PROOF.json](artifacts/carry_prom/HOST_PROOF.json), [LEASE_SIDE.json](artifacts/carry_prom/LEASE_SIDE.json).

## 6. Write audit

Observed `git status --porcelain --ignored -uall` contained the following eleven deliverables and the six pre-existing logs. No other paths appeared. `git diff --check` passed. `artifacts/carry_prom/` remained at 1,238,396 bytes.

### Modified files

Paths relative to `artifacts/carry_prom/`.

| File | Before SHA-256 prefix | After SHA-256 prefix |
|---|---|---|
| `GPU_LINES.json` | `480e4179839e` | `b4c59a5c3821` |
| `DRY_RUNS.json` | `5139bf26285c` | `fb9be3d8203f` |
| `HOST_PROOF.json` | `82e9276a7295` | `7bf44baae28b` |
| `LEASE_SIDE.json` | `8c20322a7af7` | `dd3f00c006f8` |

### New files

Paths relative to `artifacts/carry_prom_s1/`. These files are ignored by git.

| File | SHA-256 prefix |
|---|---|
| `BUILD.json` | `7efd5d8e6646` |
| `RESTAGE.json` | `71c024a029c3` |
| `K0.json` | `96bb807ec171` |
| `K1.json` | `d5ee08586307` |
| `K2.json` | `abe7bd67cd9e` |
| `K3_CLEAN_EXPORT.json` | `b167b5fe139e` |
| `K4.json` | `a370a05eec60` |

[K4.json](artifacts/carry_prom_s1/K4.json) contains the full before/after hashes for the other ten files. Its own SHA-256 is `a370a05eec60235b5b83f6a380770514ab79cb72712832fe288c42de1c9746ce`.

### Retained scratch

Under `/mnt/ForgeRealm/tmp/carryprom/`:

- `build/source/`, `build/obj/`, `build/tmp/` — archived build inputs, module, CMake outputs and compiler scratch.
- `build/common.py`, `start.py`, `build.py`, `import_check.py`, `cpu.py`, `k2.py`, `restage.py`, `stage.py` — seat helpers.
- `build/before.json`, `init.json`, `export.json`, `configure.log`, `build.log` — intermediate receipts and logs.
- `build/k2/`, `build/wrong/` — pytest scratch and negative-control links.
- `build/scratch_paths.txt` — scratch file inventory.
- `s1_export/` — full tracked tip export and installed R-B1 module.

Both temporary archive files were dropped after unpacking as ordered. No files were moved to `DELETE_ME`.

## 7. Deviations and boundaries

- **Mechanism-document read restricted.** The mandatory L74 screen flagged `orders/CARRY_PROM_DEFAULT.md`. I left it unopened and checked scope against the supplied S1 order, the admitted CARRY-PROM report, the plan and both helpers. The direct mechanism-document read remains unfulfilled.
- The build wrapper used 1700 seconds in place of CARRY-I1’s 3050 seconds to satisfy S1’s under-30-minute command limit. The CMake arguments matched the recipe apart from paths.
- The bubblewrap probe exercised the standalone lease prerequisite. No inner GPU command was launched directly.
- No gate failure, test retry, source edit, test edit, documentation edit or git write occurred.

GPU correctness, identity, performance, live signal loading and production deployment remain outside this seat’s evidence.

## 8. Prior art

- **Project-Tensor CARRY-I1 and CARRY-PROM (2026).** Reused the registered build recipe, clean-export practice, launcher preflight and staging structure. S1 contributed the three pin replacements, tip-specific build receipts and previous-engine negative control.
- **NIST FIPS 180-4 (2015).** SHA-256 file and archive identification.
- **pytest (2004).** Test report hooks for per-file outcome collection.
- **bubblewrap (2016).** Device-hidden prerequisite probe.

External references are **unverified — lead to check**. Search terms are `NIST FIPS 180-4 SHA-256`, `pytest runtest_logreport history` and `bubblewrap 2016 --dev`.

No new product algorithm or optimization was introduced.

### Changelog entry

2026-12-29 — CARRY-PROM-S1 — Built the default promotion engine from `49a8a03f7`, refreshed the two F1 source pins and engine pin under R-B1/R-B2, and refreshed the CPU staging receipts under R-B3. K0–K4 passed. GPU execution remains lead-owned.

**Stopped at the registered completion point.**
