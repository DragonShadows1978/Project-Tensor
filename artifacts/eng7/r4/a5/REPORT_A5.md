**ENG7-PX A5: my part passes.** H2, the A5 diff check, the stage and G6 all pass. The round is not accepted yet: that needs the lead's device run of `eng7-a5-G2-gemm_bfloat16` to read `BELOW_CAP_BAR`.

(Filed verbatim by the lead from the seat's final message. Seat: Claude Opus 5.5 Agent seat, re-routed after the Codex dispatch stopped on the provider's content filter, SHIM-DONE exit=69.)

## A5.1, the fix
- **The fault:** at `a4/paired.py:53`, `selected[0].any(axis=-1).T` is a transposed view: shape (n,2), strides (1,n), only F-contiguous. It reaches `witnesses.digest` (`a4/witnesses.py:21`, `memoryview(a).cast("B")`), and the cast refuses it. It is also saved with an npy header of `fortran_order: True`.
- **The fix**, at `artifacts/eng7/r4/a5/paired.py:53`, makes the array C-contiguous where it is formed:
```
-        arrays["selected_rows"] = selected[0].any(axis=-1).T
+        arrays["selected_rows"] = np.ascontiguousarray(selected[0].any(axis=-1).T)
```
- **Other hunk in the `paired.py` copy:** `paired.py:10`, `from a4 import` becomes `from a5 import`. This is the module binding.
- **`a5/witnesses.py`** is a byte-identical copy (sha `4b63f027…a445`). A5.2 found nothing to fix in it.
- **`a5/a5.py`** is a copy of `a4.py` with binding hunks only (full diff in `a5/A5_COPIES.diff`):
  - the `a4/` directory is put on the path so `build_a4` and the A4 build receipts are reused;
  - `DEVICE` is `a5/device`, and `LINE` is `eng7-a5-G2-gemm_bfloat16`;
  - `DRY` takes `FORGE_GPU_RUN_LOG=/tmp/eng7_scratch/a5/forge.log`;
  - `pins()` and `run()` read `PINS_A5.json`;
  - `pin()` now pins only the A5 harness, after re-checking A4's tool pins;
  - `lines()` returns only the G2 sparse line, with its A4 description unchanged (cases, sizes, census checks and the `BELOW_CAP_BAR` bar);
  - `stage()` checks the A5 dry-run environment and writes `GPU_LINES_A5.json`.
- **sha256** (also in `a5/A5_COPIES.json`):

| File | sha256 | A4 original sha256 |
|---|---|---|
| `a5/a5.py` | `22476047…58b0b6` | `a4.py` `f19788cf…e423` |
| `a5/paired.py` | `96e61507…66c8` | `e8164029…be70c` |
| `a5/h2.py` (new) | `66c09771…5269` | none |

## A5.2, census
The full table is in `a5/CENSUS_A5.tsv`.

**`digest(` calls:**

| Site | Array and layout at the call | After a GPU call | Result |
|---|---|---|---|
| `paired.py:55`, `out` | `output()` makes a `.copy()`, so C | yes | OK |
| `paired.py:55`, `selected_rows` | F-only | yes | **the fault; fixed at `a5/paired.py:53`** |
| `witnesses.py:148` | `raw()[0,1,target]`, a 1-D view of the last axis, C | yes | OK |
| `witnesses.py:230`, `q`/`k` | `astype`, C | no (host operands) | OK |
| `witnesses.py:230`, `out` | `np.empty` filled from the device, C | yes | OK |
| `witnesses.py:240`, `expected` | `np.empty`, C | yes (W2) | OK |
| `host_checks.py:43,44,80,90` | C | no (H1 only) | not in the A5 copies |

**Post-GPU saves:**
- `paired.py:54` saves through `px1_witness.py:81` (`np.save`): `out` is C; `selected_rows` was F, the same fix covers it.
- The sealed `px1_witness.py:339-353` and `eng7_a3.py:180` save C copies and never digest them.
- The JSON receipt writes save no arrays.

No other array can reach the cast without being C-contiguous, so A5.2 adds no further fix.

## H2: `a5/HOST_POSTGPU_A5.json`, verdict PASS, 11 rows
**Method:** each row runs the real `step(line)` on the CPU. Only the device calls are swapped for a stand-in engine that does attention on the CPU and returns outputs with the real shape, dtype and C layout; the stand-in probe uses A4's `refine_host.so`. Lease checks are skipped. The B and P samples run as separate processes, as on device. Scratch is at `/tmp/eng7_scratch/a5/h2/HOST_POSTGPU_A5`.

| # | Kind | Code | Lines run | Stop observed | Result |
|---|---|---|---|---|---|
| 0 | gw | a4 | positive, gemm, queue, gemm-nonfinite | completed: CONTROL_DETECTED, then NO_CONTENT_DIFFERENCE ×3, all accepted | pass |
| 1 | mixed | a4 | M04-positive, M04-mixed-legacy_bfloat16 | completed: CONTROL_DETECTED, BLOCKER (matches B's baseline) | pass |
| 2 | g2_sparse | **a4** | G2-gemm_bfloat16 | **raised** `TypeError: memoryview: casts are restricted to C-contiguous views` (see below) | pass (fails as on device) |
| 3 | g2_sparse | **a5** | G2-gemm_bfloat16 | **completed: BELOW_CAP_BAR, accepted** (see below) | pass |
| 4 | g2_dense | a4 | G2-gemm-dense | completed: BITWISE_EQUAL | pass |
| 5 | suite | a4 | G4-B, G4-P | completed; parity PASS | pass |
| 6 | cost | a4 | all 8 cost lines | completed: MEASURE ×8 | pass |
| 7 | w1_engine | a4 | W1-engine | completed: PLACEMENT_INVARIANT | pass |
| 8 | w1_kernel | a4 | W1-kernel | completed: PLACEMENT_INVARIANT | pass |
| 9 | w2 | a4 | W2 | completed: PASS | pass |
| 10 | w3 | a4 | W3 | completed: PASS | pass |

- **Row 2, A4 code:** the frames are `paired.py:101 → paired.py:55 → witnesses.py:21`. The B sample stops after saving only `0_B/37_out.npy` and `0_B/37_selected_rows.npy`. Both npy headers equal the device's retained arrays in `…lead_rerun1/0_B`: `(37,2,64)` uint16 C, and `(37,2)` bool with `fortran_order: True`. That is the same stop as on device.
- **Row 3, A5 code:** `below_cap` ran on both samples, B and P, at sizes 37 and 74. The P stand-in carries a 1-ULP change in one refined row, so the bar is exercised: changed 1, over the bar 0. All 8 saved arrays are C (`fortran_order: False`), and each digest equals the sha256 of its saved bytes.
- **Row 5, suite:** the stand-in `progress.json` is the bytes of A4's `device/B/G4.json` and `device/P/G4.json`, read only.

## A5 diff check
- `git diff --quiet f830d5826 -- artifacts/eng7/r4/a4 tensor_cuda` finds no difference, and all 53 tracked `a4` files are byte-equal to `f830d5826`.
- Against Codex's snapshot `a4.before.json`: none of the 478 files changed or went missing.
- Two files were added under `a4/`: `device/P/G4.json` and `device/G4_COMPARE.json`. Both have mtime 22:49:13.95, before my first command at 22:49:14, so they come from your running G4 P line, not from me.
- No untracked files under the product.

## Stage
- Line `eng7-a5-G2-gemm_bfloat16` (g2_sparse, arms B and P, expected `BELOW_CAP_BAR`, no prerequisites) is staged in `a5/GPU_LINES_A5.json`. Its result goes to `a5/device/lines/eng7-a5-G2-gemm_bfloat16/receipt.json`.
- Entry: `timeout 570 nice -n 19 python3.12 -B -P artifacts/eng7/r4/a5/a5.py run eng7-a5-G2-gemm_bfloat16`.
- **Dry-run exit 78** (`forge-gpu-run: DRY RUN … "would_start": true`). Stage summary: `1 staged; 1 exit 78`.
- Pins are in `a5/PINS_A5.json` (sha `1e4c1fc2…d42b`); the dry run passed its pre-lease pin checks.

## G6
- Writes went only to `artifacts/eng7/r4/a5/` and `/tmp/eng7_scratch/a5/`.
- The status diff against `status.before.txt` shows only the new `a5` files.
- No GPU (`CUDA_VISIBLE_DEVICES` empty), no git writes, nothing deleted.

## Deviations
1. **`a5.py` binding hunks:** they are A5.4's (new ID, its own pins file and device folder, the dry-run log path), not A5.1 or A5.2 fixes. The A5 diff gate reads "only by A5.1 and A5.2's fixes", so you need to accept these hunks as A5.4's. The comments copied from A4 in `a5.py` and `paired.py` are kept so the diff stays minimal.
2. **No forge log:** with `FORGE_GPU_DRY_RUN=1`, `forge-gpu-run` returns 78 before writing its log, so `/tmp/eng7_scratch/a5/forge.log` does not exist.
3. **H2 coverage:** it ran 4 of 31 gw lines, 1 of 6 mixed and 8 of 8 cost lines. It did not run M05R-W1-kernel: the stand-in probe has no lane permutation, so it would not show that line's PLACEMENT_DEPENDENT reading.
4. **H2 verdicts:** they reflect stand-in content, not device results.
5. **Repairs:** one repair round on `h2.py` after draft 1 failed, out of an allowance of 2. It fixed two defects: a NumPy header-reader API call, and the P-sample bump wrongly applied to the dense route. The draft receipts are in `/tmp/eng7_scratch/a5/H2_draft{1,2}.json`.
6. **Codex scratch:** its files `a4.before.json` and `status.before.txt` were kept and used.

## Prior art
- **Contiguity fix:** this is the NumPy / PEP 3118 buffer rule that `memoryview.cast` needs C-contiguous data, which is an outside fact rather than an algorithm. No prior art known to me for the fix itself.
- **H2 stand-in engine:** the "Fake Object" test double from Meszaros (2007), *xUnit Test Patterns*. It is cited at the code site, `a5/h2.py`, above `class Engine`.
- **Old code must fail:** using the old code as a negative control that has to fail is the same idea as a killed mutant in mutation testing (DeMillo, Lipton and Sayward, 1978). Unverified, lead to check: "DeMillo Lipton Sayward 1978 hints on test data selection".

## CHANGELOG entry
2026-12-01, ENG7-PX Amendment A5 (registered at 08c1785a7): The G2 sparse sample now saves and digests a C-contiguous selected-rows array (`np.ascontiguousarray` at `a5/paired.py:53`), because the order requires the digest and the saved bytes to describe one layout. The A4 harness stays byte-identical; A5 copies of `a4.py` (as `a5.py`, with binding to the new line ID, its own pins file and its own device folder), `paired.py` and `witnesses.py` (unchanged) live under `artifacts/eng7/r4/a5/`. A new H2 host proof (`a5/h2.py`) runs every A4 line kind's post-GPU host code on CPU stand-in outputs, as A5.3 requires. The line `eng7-a5-G2-gemm_bfloat16` is staged alone, with registered reading `BELOW_CAP_BAR`. Commit: lead to fill.
