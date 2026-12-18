# ENG8 S0: report (Claude Opus 5.5, high effort)

Filed verbatim by the lead from the seat's final message (order 0f9cf0390).

# ENG8 S0 report: all seven open engine defects are still live at 6b5c257a5

None of the seven items is fixed. Two have changed since they were recorded:
- **Item 1 (host operands):** the count is now **125** public compute entries (ENG5 counted 132, ENG3 172).
- **Item 4 (mask-passed causality):** GRM's sliding band masks with -1e4, not -inf, so the proposed -inf rule alone would not fix it there.

I built the base once on the CPU (module `5803ab44…a70c7`) and ran every probe with the GPU hidden (`CUDA_VISIBLE_DEVICES=99`). Items 2 and 3 are shown live by CPU probes under a new host-memory stand-in for the CUDA runtime (`support/eng8s0_fakert.c`). No product code was changed.

## Survey document
- Path: `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/docs/ENG8_S0_SURVEY.md`
- sha256: `4b7a6b21233ec1a426b152090a604f2f9efaef067aa025e0ac3e86be80499a86`

## Per item

**1. HOST-COMPUTE-HMM: live.**
- **Count:** 125 compute, 59 refuse host operands already, 12 host paths, 65 do no device work (261 rows: 257 bound names, 2 class objects, 2 implicit constructors). Receipt: `CENSUS_ITEM1.json`.
- **Measured:** 123 of the 125 reach `cudaLaunchKernel`, or cuBLAS for `matmul`/`__matmul__`, with every operand on the host. The other two reach one only on a GPU: `_apa_int4_profile_stages` and `apa_selective_attention_int4_workspace`.
- **Change since ENG5:** `write_rows` now refuses host operands.
- **Example:** `T.relu` (`bindings.cpp:1986`) leads to the `ew_unary` launch at `kernels.cu:1385-1386`.
- **Producing path:** no product or consumer site passes host engine tensors. Six BWD/ENG4 CPU-lane test files use host launches as their passing controls.
- **Witness:** CPU. All-host rows run with the GPU hidden and the call counters. Mixed rows run under the stand-in, so Build B never launches on host memory. GPU confirmation runs on the fixed build only.
- **Ruling:** R-H1 to R-H9. The core proposal is a guard placed directly before each CUDA call that receives a non-empty host tensor's storage. It cannot refuse a call Build B serves with no CUDA call, and it avoids every BLOCKER class from ENG5's three reviews.
- **Launch-site constraint:** nvcc expands a launch so its arguments are evaluated after the configuration push (`LAUNCH_EXPANSION.txt`). A guard that throws inside a launch's argument list would therefore leave the configuration stack unbalanced, so guards must be separate statements before the launch.

**2. PACKED-CURRENT-DEVICE: live, and it also covers `packed_rotate`.**
- **Measured under the stand-in, with device 1 current and cuda:0 operands:**
  - compact rotate, prepare and append allocate and launch on device 1, with 0 `cudaSetDevice` calls;
  - the pitched control switches to device 0 and restores.
- **Producing path:** needs two or more GPUs plus a device switch by another library; unreachable on this one-GPU machine. No consumer use and no multi-device consumer code found. In-repo callers: `ApaSpq1Workspace`, the `apa_spq1_rotate` alias, and the eb2b/spq6 internal rotates.
- **Witness:** CPU, under the stand-in.
- **Ruling R-A1:** add the existing device guard to the three compact entries (recommended), or refuse on a device mismatch. An engine-wide rule would be a separate successor.

**3. ENG-STALE-LAST-ERROR: live.**
- **Measured under the stand-in:**
  1. `a.expand([2**38])` raised "cudaMalloc failed: out of memory" and left the error slot at 2.
  2. The next, unrelated `tc._C.tensor(...,"cuda")` raised **"CUDA error at from_host: out of memory"**.
  - Controls pass: a fresh op, the `tc.empty` route (which consumes the slot), and a harness-consumed slot.
- **Census (`SLOT_CENSUS.json`):** 85 raise sites keep the failure in the slot, and 12 sites ignore failures.
- **Producing path:** GRM `scripts/grm_r1_replay.py:1240-1255` catches engine OOM and continues. Its next cell would then be misclassified NON_FIT. This is source reading plus the stand-in result, not run on a GPU.
- **Witness:** CPU under the stand-in with slot-setting injection, plus one GPU line that triggers a real OOM.
- **Ruling R-A2:** consume the slot after building the report, which extends the P1T-FIX8 rule already used in production (recommended), or keep ENG4-F3 and document it. R-A3 covers the 12 ignored sites.

**4. ENG7REV-F04: live** (`functional.py:213-214,229`). The `is_causal=True` plus mask path also leaks.
- **Producing path:** `nn.MultiheadAttention` / TransformerEncoderLayer, and GRM `gemma4_tc.py:752-755`.
- **Witness:** GPU.
- **Ruling R-A4:** exclude a non-finite V only where the mask is -inf, and tell GRM to change its band (`gemma4_tc.py:422`) from -1e4 to -inf.

**5. ENG7REV-F05: live.** C++ `causal_pv` exists (`matmul.cu:355`) but has no binding.
- **Producing path:** GRM `gpt_oss20b_tc.py:492-495`, GRM `gemma4_tc.py:739-743`, and GRAPA `grapa/attention.py:82-115`.
- **Witness:** GPU for the numerics; CPU for argument refusals.
- **Ruling R-A5:** a Python version with autograd (recommended), or a native inference-only binding.

**6. ENG6-TEST-FIXED-TMP: live.** `scripts/eng6_probe.py:19,34-38` builds the counter into `/tmp/eng6_shim`, and `:93` defaults TMPDIR to `/tmp/eng6_tmp`.
- **Producing path:** `tests/test_eng6_operand_contracts.py:51-63`, plus two harness scripts.
- **Witness:** CPU, a strace write audit, which is also the L46 answer.
- **Ruling:** none needed.

**7. ENG7REV2 items F01 to F06: all six live**, with cites in survey §7.
- **Witness:** CPU text and compile checks, plus one GPU witness with several pairs per block (F05).
- **Ruling R-A6:** F02 gets a text and name fix only, with no routing change; F03 is deferred to a measured round.

## Draft orders in brief

**ENG8-A (items 2 to 7).** The lead may split it into A1 (items 2, 3, 6, 7) and A2 (items 4, 5).
- Gates: GA1 to GA11.
- Mutants: mA1 to mA10, each with its killing assertion and an executed-line marker.
- Cost forecast: 4 to 6 seat hours; 6 to 8 builds at about 4 minutes each; CPU suite on two arms at about 1 hour each (estimate, lead to check); about 8 short GPU lines; GPU suite at about 2.7 hours; one blind review plus one confirm.

**ENG8-H (item 1).**
- Gates: GH0 to GH9. GH0 is a placement lint over all 201 launch statements. GH3 checks the empty-operand rows that ENG5 failed on.
- Mutants: mH1 to mH6. Guard-dropping mutants never run on a GPU.
- Cost forecast: 1 to 2 seat days; about 10 builds; GPU suite at about 2.7 hours; 2 to 3 blind review rounds.

## Deviations
1. **GRM path:** the order names `/mnt/ForgeRealm/GraftRepositoryMemory`, which does not exist. I grepped `/mnt/ForgeRealm/GraftRepository` (HEAD 1dea9f5) instead.
2. **GPU-hiding value:** the Rules say "run probes with it empty" and L58 says `=99`. I used 99; both hide the GPU. The copied probe's `CUDA_VISIBLE_DEVICES=""` literal is changed to `"99"` (listed).
3. **Tool slips under L56(a), each re-run:**
   - `git hash-object` was denied by the git-write hook; replaced with `git show HEAD:path | sha256sum`.
   - A `python3 -I` import missed numpy; re-run with `-B -P`.
   - `timeout command rg` returned rc 127, which read as no hits; re-run as `timeout rg`.
4. **Script repairs under L56(b), each 1 of 3:**
   - `eng8s0_catalogue.py`: placeholder classes and a missing call fix.
   - `eng8s0_slot_census.py`: string literals were matched as calls.
   - `eng8s0_fakert_probe.py`: the first child stopped on the defect itself, outside a recorded step; every step is now recorded.
5. **Build floor:** the copied build script's free-disk floor moved from 40 GB to the order's 35 GB.
6. **New instrument:** the runtime stand-in is new. Its results show how the engine handles the error slot and the current device; they say nothing about driver behaviour.
7. **Unopened receipt:** ENG7-A2's cost figures come from the CHANGELOG text only; I did not open the timing receipt.
8. **Census rules:** the slot and launch censuses are static text rules, and their limits are stated in each docstring.
9. **Instrument coverage:** the counters do not wrap three imports at this base: `cudaMemcpy2DAsync`, `cudaMemcpyAsync` and `...WithFlags`.

## Files written
All paths are under `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/`.
- `docs/ENG8_S0_SURVEY.md`
- `artifacts/eng8_s0/`:
  - `preflight_L01.txt`, `LEDGER.txt`, `COPIED_SCRIPTS.json`
  - `CENSUS_ITEM1.json`, `SLOT_CENSUS.json`, `LAUNCH_CENSUS.json`
  - `probe/{BASE_host_probe.json, FAKERT_PROBES.json, LAUNCH_EXPANSION.txt}`
  - `build/{BUILD_B.json, build_receipts.json, build_receipts_configure_B.log, build_receipts_build_B.log}`
  - `orig/{eng5_build.py, eng5_catalogue.py, eng5_census.py, eng5_probe.py, eng5_cuda_shim.c}` (byte-for-byte copies)
  - `scripts/{eng5_build.py, eng5_catalogue.py, eng5_census.py, eng5_probe.py, eng8s0_catalogue.py, eng8s0_census.py, eng8s0_slot_census.py, eng8s0_launch_census.py, eng8s0_fakert_probe.py}`
  - `support/{eng5_cuda_shim.c, eng8s0_fakert.c}`
- `tensor_cuda/build-eng8s0/{B, pkg}` (65 MB)
- Scratch, left in place: `/tmp/eng8s0_src`, `/tmp/eng8s0_tmp`, `/tmp/eng8s0_shim`, `/tmp/eng8s0_helpers`.

There is no git write, GPU use or deletion, and no CHANGELOG entry (no product change).

## Prior art
- **Item 1:** PyTorch ATen device checks (TensorIterator / `check_same_device`); unverified, lead to check. The ENG3/ENG5 LD_PRELOAD counters. LFI-style interposition (Marinescu and Candea, 2009); unverified. New: the guard placement rule and the runtime stand-in as a whole. For the stand-in, lead to check "CUDA runtime mock LD_PRELOAD fake device".
- **Item 2:** c10 `CUDAGuard`, CuPy `Device`, and this repo's P1-S3 `CheckedDeviceGuard`. Nothing new.
- **Item 3:** the CUDA Runtime error model, `C10_CUDA_CHECK_WARN`, and this repo's P1T-FIX8. Nothing new.
- **Item 4:** FlashAttention-2 predicate masking (Dao, 2023), PyTorch float-mask semantics, and the ENG7 grouping. New: grouping rows by their visible set of non-finite keys under a general mask (no prior art known to me).
- **Item 5:** the ENG7 grouping and the `gemm_apa.cu:732` mapping. Nothing new.
- **Item 6:** pytest `tmp_path` and POSIX `rename`. Nothing new.
- **Item 7:** Harris (2007), Luitjens (2014), Merrill and Garland (2016). Nothing new.
- **Census scripts:** ENG5's scripts (copied) and grep-style inventories. No other prior art known to me.

## Lead notes

- sha256 of `docs/ENG8_S0_SURVEY.md` (4b7a6b21…) re-computed by the lead: equal to the report.
- Deviation 1 (GRM path): the order's `/mnt/ForgeRealm/GraftRepositoryMemory` was a lead error; GRM's repository is `/mnt/ForgeRealm/GraftRepository`, which the seat grepped. Corrected in later orders.
- Held back from git: the seat's `*.log` build logs under `artifacts/eng8_s0/build/` and the build tree `tensor_cuda/build-eng8s0/` (65 MB); both stay in this worktree.
