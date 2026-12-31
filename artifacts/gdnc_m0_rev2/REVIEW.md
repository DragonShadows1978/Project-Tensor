# ENG-GDNC-M0-REV2B confirm review (filed by the lead, verbatim from the seat's final message)

Order `565a4e08c`. Reviewer: Claude Opus 5.6 Agent seat (every served message `claude-opus-5-6`), standing in for the
Gemini seat the agy shim refused at its usage floor. Same family as the fix's author (a Claude seat): this is not a
cross-family review. Diff `ccad5ba46..e91761d3c` (kernels.cu readout, new test).

---

# ENG-GDNC-M0-REV2B: confirm of `ccad5ba46..e91761d3c -- tensor_cuda`

**Verdict: PASS.** REV1's F01 (blocking) and F02 (nit) are fixed as ruled.
- The 13 fault rows pass on the fixed build (E4) and all 13 fail on the pre-fix build (E3); I ran both.
- I found no new blocking, major or minor defect, and one optional nit.
- The device test was not run (no GPU). I judged it by reading and from its host-model receipt.

`tensor_cuda/` at the current tip is identical to `e91761d3c`, so the line numbers below hold for both.

## Findings

| Severity | Count | Finding |
|---|---|---|
| BLOCKING | 0 | none |
| MAJOR | 0 | none |
| MINOR | 0 | none |
| NIT | 1 | N1 |

**N1, nit: `tensor_cuda/src/kernels.cu:248-249`.** The new citation gives a section number but no guide version or year. NVIDIA can renumber its sections, and the Prior Art Directive asks for a year. The number is correct in the guide as currently published. This is comment text only, with no failure scenario.

## Question 1 (R1): fixed

**Every CUDA call goes through `check_cuda_status`:**

| Call | `kernels.cu` line |
|---|---|
| `cudaDeviceSynchronize` | 251 |
| `cudaGetDevice` | 254 |
| `cudaDeviceGetDefaultMemPool` | 255 |
| `cudaMemGetInfo` | 262 |
| `cudaMemPoolGetAttribute` (four reads, 266-269) | 264 |
| `cudaMemPoolSetAttribute` (two resets, loop at 276) | 277 |

- **Failure path:** `check_cuda_status` (166-174) builds the report from the returned status, calls `cudaGetLastError()`, then throws. No throwing path in the two functions or their helper skips that.
- **Success path:** it returns at once on status 0 and never touches the slot, so an earlier, unrelated error is not swallowed.
- **Old helper:** `memory_check` is gone, and no use of it is left in `tensor_cuda/src` or `tensor_cuda/include/tc`.
- **Messages:** the prefix is kept. An example is `memory_stats: cudaGetDevice failed: cudaErrorInvalidValue: invalid argument`. The text after the prefix gains "failed" and the error name, which R1 allows. The existing test matches only the prefix.

## Question 2 (R2): fixed

- **Comment-only:** yes. The R2 edit replaces two comment lines, and the open "Unverified" note is gone.
- **Citation matches the code:** I checked NVIDIA's published guide. Section 4.3.4.3 is "Resource Usage Statistics".
  - It documents the four attributes read at 266-269.
  - It documents the reset of both high marks through `cudaMemPoolSetAttribute` with a 64-bit zero, after which they take the current value. Lines 275-277 do that.

## Question 3 (R3): the tests can fail for the right reasons

**Stand-in rows**
- **Right call:** each row arms the named call and its occurrence. The recorded call counts stop exactly at that position: 1 to 8 for `memory_stats`, 1 to 5 for `reset_memory_high`. All 13 calls have a row.
- **A new call would be noticed:** `test_every_call_has_a_row` pins the total number of intercepted calls. It also checks the six returned values, which are all different, so a swapped attribute fails there.
- **Pre-fix code:** on E3, whose `kernels.cu` equals `ccad5ba46`'s by sha256, every fault row leaves the slot at 1. The next upload then raises `CUDA error at from_host: invalid argument`. This agrees with `MUTANT.json` (13 rows killed, 13 marked) and is REV1's exact path.
- **Fixed code:** on E4, the slot is 0 and the later upload and `a + a` succeed in all 13 rows.

**Device test (`test_gdnc_m0f3_slot.py:123-153`), by reading**

| Fault | Where it fails |
|---|---|
| Flat `pool_used_current` | line 136 |
| Flat `pool_used_high` | line 141, or the equality at line 130 |
| Flat reserved counter | line 130 or 150, because the reserved size changes by at least 64 MiB between the two resets |
| Used-mark reset does nothing | line 130, from the first `reset()` |
| Reserved-mark reset does nothing | line 130, from the second `reset()`; line 150 first requires a gap of at least 64 MiB |

`POOL_DOUBLE.json` shows the all-flat fault and both ignored resets failing at those lines, with the fault-free model passing. That is a host model, not a device result.

## Question 4: no new defects in the diff

- **Readings and behaviour:** the attributes, their order, the types and the success path are unchanged. Only the failure path and its message text differ.
- **Device code:** `SASS.json` lists 855 functions. I recomputed 0 differing hashes from its table, and it records none present on one side only. Two earlier attempts are filed as RED (`SASS_r1.json`, `SASS_r2.json`). In r2 no paired function differed, and 14 names per side were unpaired. The final run changes the name-pairing rule and pairs them all.
- **Suite:** `S1.json` shows 7,730 tests before and 7,746 after. The 16 additions are all in the new file, with 0 differences.
- **Build under test:** E4's `kernels.cu` and the test file match this worktree by sha256.

**Observations, not findings**
- **Possible false failure:** the device test takes its `before` reading (line 134) without a `gc.collect()` first. Pooled garbage left by an earlier test could make it fail wrongly. It could not make it pass wrongly.
- **Untested success path:** no row checks that a successful readout leaves an earlier error in the slot. The code does this correctly by reading, and R3 did not ask for it.
- **Remaining open note:** `test_gdnc_m0_memory_stats.py:2` still has an "Unverified — lead to check" note on the same subject. It is outside this diff and R2's scope.

## Commands and exit codes

All tests ran with `CUDA_VISIBLE_DEVICES=99`, `PYTHONDONTWRITEBYTECODE=1`, `TMPDIR` in scratch, `timeout 600 nice -n 19 python3 -B -P -m pytest -p no:cacheprovider --basetemp=<scratch>`, by node ID. The package came from the read-only keep copies.

| Command | Exit | Result |
|---|---|---|
| `git diff ccad5ba46 e91761d3c -- tensor_cuda` | 0 | two files changed |
| `git diff --quiet e91761d3c HEAD -- tensor_cuda` | 0 | tip equals the fix |
| `grep -n CUDA_VISIBLE_DEVICES` on the test file, before the first test | not captured | one hit, line 19 |
| `grep -n "memory_check("` in `tensor_cuda/src/*.cu` and `include/tc/*.h` | 1 | no hits |
| pytest on E4 (`ef8f53f9…`), 12 node IDs | 0 | 11 passed, 1 skipped (device test) |
| pytest on E3 (`93e3d27c…`), the same 12 | 1 | 9 failed as expected, 2 passed, 1 skipped |
| pytest on E4, the other 4 fault rows | 0 | 4 passed |
| pytest on E3, the same 4 | 1 | 4 failed as expected |
| `git status --porcelain`, tracked files only | 1 from the filter | no tracked file modified |

- **Read-only git and network:** I read one file blob, `git show ccad5ba46:tensor_cuda/src/kernels.cu`, to hash it. I fetched one public NVIDIA page to check the citation.
- **Command wrappers:** the grep, git and hash commands ran without the `timeout`/`nice` wrapper the order asks for. The tests had it.
- **Not run:** the device test and line G (GPU, run by the lead), the full suite, and `scripts/gdnc_m0f3_line.py`.

## Files read

Paths are under `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_gdnc/` unless absolute.

- **Rules and orders:**
  - `/mnt/Shared/HOUSE_RULES.md`
  - `/mnt/ForgeRealm/Project-Tensor/AGENTS.md`
  - `orders/ENG_GDNC_M0_REV2B.md`
  - `orders/ENG_GDNC_M0_F3.md`
  - `artifacts/gdnc_m0_rev1/REVIEW.md`
- **Code (relevant parts):**
  - `tensor_cuda/src/kernels.cu`, `tensor_cuda/src/bindings.cpp`
  - `tensor_cuda/include/tc/core.h` (grep), `tensor_cuda/include/tc/bp_op_timing.h`
  - `/usr/local/cuda-12.6/include/driver_types.h` (grep)
- **Tests:**
  - `tensor_cuda/tests/test_gdnc_m0f3_slot.py`
  - `tensor_cuda/tests/test_gdnc_m0_memory_stats.py`
  - `tensor_cuda/tests/test_eng8a_stand_in.py` (part)
  - `tensor_cuda/tests/support/eng8_fakert.c`
- **Receipts in `artifacts/gdnc_m0_f3/`:** `MUTANT.json`, `SASS.json`, `SASS_r1.json` and `SASS_r2.json` (summary fields), `T1.json`, `S1.json`, `K1.json`, `BUILD_E4.json` (part), `POOL_DOUBLE.json`, `GPU_LINE.json` (part).
- **Script:** `scripts/gdnc_m0f3_double.py`. It has a two-line header comment by the author, and it is not on the order's do-not-read list.
- **Not opened:** `artifacts/gdnc_m0_f3/REPORT.md`, `logs/` and commit messages. The session's start-up context did show recent commit messages from the production `main` branch, none of them about this fix.

Scratch left in place: `/tmp/gdncm0rev2b_scratch/`.

## Prior art

- **R1:** the CUDA Runtime error model (`cudaGetLastError` returns and resets the last error) and this engine's own ENG8-A R-A2 rule.
- **Counters and reset:** NVIDIA CUDA Programming Guide, section 4.3.4.3, checked for this review.
- **Fault rows:** library-level fault injection (LFI, Marinescu and Candea, 2009), as the test file cites it. Unverified — lead to check; search terms "LFI library-level fault injector Marinescu Candea DSN 2009".
- Nothing here is mine.

blocking: 0, major: 0, minor: 0, nit: 1