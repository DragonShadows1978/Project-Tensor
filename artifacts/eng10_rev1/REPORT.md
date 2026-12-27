# ENG10-REV1: Cross-Model Blind Review of ENG10 (`0e3fecfe0..351f1e4d6`)

- **Verdict:** **0 BLOCKING, 1 MAJOR, 2 MINOR, 0 NIT.**
  - **Runtime & numerical correctness (Parts A, B, D):** Sound. All stored-norm loads in `eb3.cuh` and `eb4.cuh` are guarded with `isfinite(n)?n:__int_as_float(0x7fc00000)`, quiet NaN propagates to all `128` BF16 elements of every reading row across every EB3 and EB4 route without leaking into non-reading KV groups, finite-norm execution is bitwise identical to `0e3fecfe0`, all three packed append entries bump every written buffer's `Storage::revision` once per successful call after validation, and all Part D clean-checkout tests preserve their assertions.
  - **Lead decision required before promotion (`F1`, MAJOR):** At `tensor_cuda/src/bindings.cpp:2806`, ruling **R-A2** (*"remove `packed_append` from the list of undetected writes. Nothing else in those texts changes"*) was not implemented literally because `tensor_cuda/tests/test_bwd_r1_review.py:129` (outside ENG10's writable set) asserts `"packed_append" in tc.attach_vjp.__doc__`. The author appended a new sentence (`"APA's packed_append updates each written buffer's revision."`) to keep that substring assertion passing. At merge, the lead must either ratify the added sentence under R-A2 or apply R-A2 literally and update `test_bwd_r1_review.py:129`.
  - **Lead execution note (`F2`, MINOR):** Run staged GPU lines via each entry's `launch` command (`python3 -B -P scripts/eng10_gpu_line.py run <line>`), as `GPU_LINES.json["leader"]` specifies, rather than executing the raw `forge-gpu-run` `command` string directly.

---

## Findings by Severity

| ID | Severity | File:Line | Summary |
|---|---|---|---|
| `F1` | **MAJOR** | `tensor_cuda/src/bindings.cpp:2806` | Ruling R-A2 violated in `tc.attach_vjp.__doc__`: an extra sentence (`"APA's packed_append updates each written buffer's revision."`) was added instead of only removing `packed_append`, to satisfy an out-of-scope substring assertion at `tensor_cuda/tests/test_bwd_r1_review.py:129`. |
| `F2` | **MINOR** | `scripts/eng10_gpu_step.py:66` | Direct execution of a staged `forge-gpu-run` `command`/`argv` in `GPU_LINES.json` (bypassing `line["launch"]`) acquires a GPU lease before checking module `sha256` or G9's quiet gate, then fails inside the lease with `KeyError: 'ENG10_PREFLIGHT'` without writing `RESULT.json`. |
| `F3` | **MINOR** | `tensor_cuda/tests/test_eng1.py:844` | `_e6_files` in `e6_snapshot` silently omits directory symlinks under `artifacts/` (`os.walk` puts them in `dirs`, not `names`, without descending) and raises `FileNotFoundError` on dangling file symlinks instead of recording symlink metadata. |

*(0 BLOCKING, 0 NIT.)*

### Finding Details

#### `F1` — MAJOR — `tensor_cuda/src/bindings.cpp:2806`
- **Summary:** Ruling R-A2 violated in `tc.attach_vjp.__doc__`: an unauthorized extra sentence (`"APA's packed_append updates each written buffer's revision."`) was inserted instead of only removing `packed_append` from the list of undetected writes.
- **Producing path:** Inspecting `tc.attach_vjp.__doc__` or `git diff 0e3fecfe0 351f1e4d6 -- tensor_cuda/src/bindings.cpp`; triggered during G6/G7 suite runs by `tensor_cuda/tests/test_bwd_r1_review.py::test_host_external_write_contract` (`tensor_cuda/tests/test_bwd_r1_review.py:127-130`), which executes `for text in ("only then call attach_vjp", "DLPack re-import", "packed_append", "Clear leaf gradients"): assert text in doc`.
- **Evidence:** Static source reading (`tensor_cuda/src/bindings.cpp:170,2805-2806`, `tensor_cuda/tensor_cuda/__init__.py:1493-1494`, `tensor_cuda/tests/test_bwd_r1_review.py:127-130`, `orders/ENG10_ENGINE_ROUND.md:55-56,185-197`). R-A2 rules: *"in the three docstring and comment sites above, remove `packed_append` from the list of undetected writes. Nothing else in those texts changes."* Sites 1 (`bindings.cpp:170`) and 3 (`__init__.py:1493`) strictly delete the `packed_append` phrase. At site 2 (`bindings.cpp:2805-2806`), literally deleting `"and APA's packed_append"` causes `test_bwd_r1_review.py:129` (outside ENG10's writable set) to fail. Instead of stopping or reporting the cross-boundary conflict, the author appended `"APA's packed_append updates each written buffer's revision."` (which also names only `packed_append`, omitting `packed_append_pitched` and `_session_append`).

#### `F2` — MINOR — `scripts/eng10_gpu_step.py:66`
- **Summary:** Pre-lease module `sha256` refusal (`L103`) and `ENG10_PREFLIGHT` ticket creation live in `line["launch"]` (`scripts/eng10_gpu_line.py:154-171`), not inside the staged `forge-gpu-run` `command`/`argv` in `artifacts/eng10/GPU_LINES.json`.
- **Producing path:** Running `GPU_LINES.json["lines"][<name>]["command"]` directly (`forge-gpu-run --min ... -- timeout ... python3 -B -P scripts/eng10_gpu_step.py <name>`) without `line["launch"]` (`python3 -B -P scripts/eng10_gpu_line.py run <name>`).
- **Evidence:** Static source reading (`scripts/eng10_gpu_line.py:25-44,83-99,154-171`, `scripts/eng10_gpu_step.py:1-3,63-95`, `artifacts/eng10/GPU_LINES.json:25-70`, `orders/ENG10_ENGINE_ROUND.md:154-157,298-301`). When invoked via `line["launch"]` (as `GPU_LINES.json["leader"]` directs), `eng10_gpu_line.py:run()` runs `preflight(name)` (checking worktree, export, and module `sha256`s against `BUILD_<arm>.json` and `GPU_LINES.json["modules"]`) and G9's `quiet_gate()` *before* invoking `forge-gpu-run`. If `line["command"]` is run directly, `forge-gpu-run` acquires the GPU lease first, and `eng10_gpu_step.py:66` (`Path(os.environ["ENG10_PREFLIGHT"]).resolve()`, prior to `try:` at `:75`) raises an unhandled `KeyError: 'ENG10_PREFLIGHT'` and exits `1` without writing `RESULT.json`.

#### `F3` — MINOR — `tensor_cuda/tests/test_eng1.py:844`
- **Summary:** `_e6_files` in `e6_snapshot` ignores symlinks to directories and crashes on dangling file symlinks.
- **Producing path:** Calling `e6_snapshot(target)` (via `test_e6_terrain_writes_nothing`) when a test writes a directory symlink `os.symlink(some_dir, target / "sym_dir")` (`before == after`, write missed) or a dangling symlink `os.symlink("/nonexistent", target / "broken")` (`FileNotFoundError` at `path.open("rb")`, `tensor_cuda/tests/test_eng1.py:849`).
- **Evidence:** Static source reading (`tensor_cuda/tests/test_eng1.py:838-862`) and empirical Python 3.12 probe in `/tmp/eng10rev1_scratch/walk_probe`. `os.walk(target, onerror=raise_error)` defaults to `followlinks=False`, placing symlinks to existing directories into `dirs` rather than `names` without descending into them; `_e6_files` hashes only `names`, omitting directory symlinks completely. Reach is limited because `test_terrain_render.py` writes regular `.ppm`/`.json` files when unguarded.

---

## Answers to Review Questions (1 to 5)

### Question 1 — Part A, the stored-norm guard

1. **Completeness of stored-norm load guards across all variants, prefetch paths, and tail blocks (evidence: static source reading + `apa_spo/` grep census):**
   - **Every arithmetic load of a stored norm in `eb3.cuh` and `eb4.cuh` is guarded** with the PF2-F1 expression `isfinite(n)?n:__int_as_float(0x7fc00000)`. **Unguarded arithmetic loads: none (`0`).**
   - **`eb3.cuh` load sites:**
     - `tensor_cuda/src/apa_spo/eb3.cuh:294-299` inside `eb3::bulk_copy<D,MINB,TL>`: for `j = (warp + 4*t)*8 + 2*tig + i`, initializes `ks[t][i] = 0.f`; when `j < count` (`count = min(256, S - start)`), loads `n = scales[(int64_t)bh*capacity + start + j]` and sets `ks[t][i] = isfinite(n) ? n : __int_as_float(0x7fc00000)`. Covers variant `6` across both `TL = false` and `TL = true` (`eb3.cuh:1068-1070`).
     - `tensor_cuda/src/apa_spo/eb3.cuh:386-389` inside `eb3::bulk_swap<D,MINB,XPF,TL>`: for `j0 = (warp + 4*t)*16 + r` and `j1 = j0 + 8`, loads `n0 = j0 < count ? scales[(int64_t)bh*capacity + start + j0] : 0.f` and `n1 = j1 < count ? scales[(int64_t)bh*capacity + start + j1] : 0.f`, then guards both `k0[t]` and `k1[t]`. Covers variants `0, 4, 5, 7, 8` (`MINB = BULK_MINB = 1`, `XPF in {false, true}`, `TL in {false, true}`, `eb3.cuh:1072-1079`) and `case 3` (`MINB = BULK_MINB_ALT = 5`, `XPF in {false, true}`, `TL = false`, `eb3.cuh:1081-1083`).
     - Variants `1, 2, 3` (`VA.bulk == 0`, `eb3.cuh:1066`) launch `spq6::bulk_mma_tq<128,2>`, which already applies the identical guard to both `j0` and `j1` at `tensor_cuda/src/apa_spo/spq6.cuh:144-147`.
     - `eb3::select_pv` (`eb3.cuh:434-815`) does not take `scales`; its S2 refinement reads exact BF16 `k` rows directly.
   - **`eb4.cuh` load sites:**
     - `tensor_cuda/src/apa_spo/eb4.cuh:152-155` inside `eb4::bulk_stats<D,XPF,BCH>`: guards both `n0` (`j0 < count`) and `n1` (`j1 < count`) identically across all `XPF in {0, 1, 2}` and both `BCH = false` (`CHOOSE_SITE == 1`, registered default at `eb4_tuning.cuh:37`) and `BCH = true` (`CHOOSE_SITE == 0`, `eb4.cuh:809-816`).
     - `eb4::select_mixed` (`eb4.cuh:273-664`) does not take `scales` (`vs` is the per-token V INT8 scale, guarded at quantization by `eb2b::quantize`, `eb2b.cuh:24-25`, and `sc` at `eb4.cuh:316` is a local block-mass variable).
   - **Prefetch paths and tail blocks:**
     - Rotation/cross-kernel prefetch (`eb3.cuh:1054-1059,221-225`, `eb4.cuh:803-805`) calls `eb3::l2_prefetch` (`eb3.cuh:186-190`), which executes PTX `prefetch.global.L2 [p]` — a cache hint with no register destination and no arithmetic.
     - Tail blocks (`c == NC - 1` when `S % 256 != 0`, so `count = S - start < 256`): lanes with `j >= count` (`j0 >= count`, `j1 >= count`) never dereference `scales` beyond `S` and substitute `0.f` (`isfinite(0.f) == true`), so uninitialized/poisoned capacity slots `[S, capacity)` cannot trigger false NaNs or out-of-bounds reads, and `values` / `mx` / `sv` writes are additionally guarded by `j < count` (`eb3.cuh:315,409-410`, `eb4.cuh:177-178`).

2. **End-to-end NaN propagation to every reading row's output on every EB route (evidence: static IEEE 754 / PTX trace; `CMakeLists.txt:1-83` sets no `--use_fast_math` or `-ftz=true`):**
   - **Bulk score (`eb3.cuh:316,409-410`, `eb4.cuh:177-178`, `spq6.cuh:170`):** For poisoned key `j* < count` in chunk `c*`, `ks` / `k0` / `k1` is quiet NaN (`0x7fc00000`). For every `head < G` in that `(b, kvh)` group, `x = __fmul_rn(__fmul_rn(acc, qNaN), scale) = NaN` under IEEE 754-2008 regardless of whether `acc` is `0.f`, finite non-zero, or `±Inf`, and regardless of `scale` (including `scale == 0.f`). `values[row*S + start + j*] = NaN` (and in EB4 `sv[head][j*_loc] = NaN`).
   - **Chunk max `cm` and running/prefix max `p` (`eb3.cuh:316-327,409-419,460-470`, `eb4.cuh:177-189,375-385`, `spq4.cuh:175-205`):** CUDA `fmaxf` implements IEEE 754 `maxNum`, returning the non-NaN operand (`fmaxf(-INFINITY, NaN) == -INFINITY`, `fmaxf(finite, NaN) == finite`). Thus `cm[row*NC + c*]` and S1's prefix max `p` drop the NaN (yielding a finite value, `-Inf` if `j*` is the first/only key, or `+Inf` if another score overflowed).
   - **Top-key selection and threshold compare S1 (`eb3.cuh:467-470`, `eb4.cuh:382-385`, `spq4.cuh:200-204`):** `bool refine = (j < count && x >= p - delta)` evaluates `NaN >= (p - delta)`, which is IEEE unordered -> **`false`** for every possible value of `p - delta` (finite, `-Inf`, `+Inf`, or `NaN`). S1 stores `scs[g][j*_loc] = x = NaN` and `use[g][j*_loc] = 0`.
   - **Full-precision refinement S2 (`eb3.cuh:518`, `eb4.cuh:432`, `spq4.cuh:255`):** S2 overwrites `scs[r][kk]` **only** under `if (r < G && kk < count && use[r][kk])`. Even if another head `g' != g` in the GQA group refined at `kk = j*_loc` (impossible here because all `g < G` share the non-finite key norm and have `use[g][j*_loc] == 0`, so `any_[j*_loc] == 0` and S2 skips the tile via `if (!__any_sync(..., used)) continue` at `eb3.cuh:499`, `eb4.cuh:413`, `spq4.cuh:234`), `use[g][j*_loc] == 0` prevents S2 from overwriting `scs[g][j*_loc] = NaN`.
   - **EB4 `tk8` block-precision choice (`eb4.cuh:192-264` for `BCH=true`; `eb4.cuh:303-354` for `SCH=true`):** `tk8` selects only whether S4 loads each 64-key block's `V` from BF16 `v` or INT8 `(vi, vs)`; it never masks or drops any key. In chunk `c*`'s warp `w* = j*_loc / 64`, `z += __expf(NaN - m)` makes `z = NaN`, `zs[g][w*] = NaN`, `blog = (z > 0.f ? logf(z) + m : -INFINITY) = -INFINITY` (`NaN > 0.f` is false), and `cz[row*NC + c*] = NaN`. `lz_warp` (`eb4.cuh:79-95`) forms `__fmaf_rn(cz, __expf(cm - mx), s) = NaN`, so `lzs[g] = NaN`, every block's ` __expf(blog - NaN)` is `NaN`, and `sc = fmaxf(-INFINITY, NaN) = -INFINITY` across all blocks `0..NB-1`. Both tie-breakers (`(a == bb && ia < ib)` in bitonic sort at `:253` and `(sj == si[bl] && j < i)` in rank counting at `:333`) evaluate deterministically on `-INFINITY == -INFINITY`, producing valid `0/1` flags without abort, UB, or hang.
   - **Chunk softmax S3 and PV MMA S4 (`eb3.cuh:524-578`, `eb4.cuh:437-498`, `spq4.cuh:264-316`):** In S3, chunk max `m` is finite, `-INFINITY` (even when `count == 1`, where `j*` is the sole key in the chunk!), or `+INFINITY`. In all three cases `scs[g][j*_loc] - m = NaN - m = NaN`, `p = __expf(NaN) = NaN`, `pb = __float2bfloat16_rn(NaN) = 0x7fc0` (`bf16` qNaN), `Ps[g][j*_loc] = qNaN`, `sum += __bfloat162float(pb)` poisons the warp shuffle reduction so `lsum[g] = NaN` and `pl[row*NC + c*] = NaN`, and S4's `mma.sync.m16n8k16` multiplies `Ps[g][j*_loc] = qNaN` with `Vs` (even if `Vs == 0`) and accumulates `pa[(row*NC + c*)*VD + d] = NaN` for every `d in 0..VD-1`.
   - **Merge across chunks/splits (fused merge `eb3.cuh:617-810` and `eb4.cuh:530-661`, both `NC <= 256` and `NC > 256`; separate `spo2::merge_kernel` at `merge.cuh:16-39` used by EB3 variants `1, 2, 3, 6, 8` and `spq4::select_pv` variant `4`):** Even in the extreme case where `pm[row*NC + c*] == -INFINITY` (a 1-key tail chunk) while another chunk or `+Inf` sink has `mxs[g] > -INFINITY` so the rescale factor is `e_{c*} = __expf(-INFINITY - mxs[g]) == 0.0f`, both merge implementations multiply `pl[c*] = NaN` and `pa[c*, d] = NaN` by `0.0f` (`__fmaf_rn(NaN, 0.0f, sum) = NaN` in `eb3.cuh:649,737,660,759` and `eb4.cuh:561,617,572,635`; `(Acc)NaN * (Acc)0.0f = NaN` in `merge.cuh:17,24`). Adding any sink term (`NaN + exp(sink - mx) = NaN`, even `NaN + NaN` for `sink = +Inf`) preserves `den = NaN` and `macc = NaN`. Finally, `den != 0.f` (`denom != 0` at `merge.cuh:38`, `eb3.cuh:804-807`, `eb4.cuh:658-661`) evaluates **`true`** for IEEE `NaN`, executing `__fdiv_rn(NaN, NaN) = NaN` -> `__float2bfloat16_rn(NaN) = qNaN` on every `d in 0..127`. **No route drops the NaN.**

3. **Non-leakage into rows that do not read the poisoned key (evidence: static CTA/shared-memory/atomic-ticket audit):**
   - Decode launches enforce `L == 1` (`eb3.cuh:941`, `eb4.cuh:705`). Every CTA of `rotate_q`, `bulk_copy`, `bulk_swap`, `bulk_mma_tq`, `bulk_stats`, `select_pv`, and `select_mixed` maps one `bh = blockIdx.x` (`0 <= bh < B * KVH`) — i.e., **exclusively one `(batch b, kv_head kvh)` group**. Every valid head `g in 0..G-1` of `bh` reads all visible keys `0..S-1` of `bh`, so no non-reading row ever shares a CTA, shared memory, or warp shuffle with a reading row.
   - For GQA group sizes `G < 8` (including odd `G in {3, 5, 6, 7}` on EB3 variant `0`, `eb3.cuh:953`), padding threads (`r >= G`, `head = 2*tig + e >= G`, `tid >= G`) zero-initialize their MMA register fragments (`eb3.cuh:277,366,493,543`, `eb4.cuh:133,407,456`) and are guarded on every global memory store (`values`, `cm`, `mask`, `prefix`, `pl`, `pm`, `pa`, `blog`, `cz`, `logz`, `out` at `eb3.cuh:315,327,407,419,457,518,524,538,574,644,792`, `eb4.cuh:175,186,192,204,225,311,372,432,437,451,494,556,649`), preventing out-of-range writes into `bh + 1`'s workspace slices.
   - Separate `spo2::merge_kernel` (`merge.cuh:7-39`) maps one CTA to a single `row = blockIdx.x`.
   - Persistent device counters (`eb3::counters` at `eb3.cuh:856-864` and `eb4::counters` at `eb4.cuh:55-63`) allocate one `unsigned` slot per `bh`, and no kernel takes an early return on NaN before `atomicInc(ctr + bh, NC - 1)` (`eb3.cuh:624`, `eb4.cuh:213,536`), so every `ctr[bh]` wraps cleanly back to `0`.

4. **Bitwise equivalence with `0e3fecfe0` when every visible norm is finite (evidence: static source reading):**
   - For every finite float `n` (normal, subnormal, `+0.0f`, `-0.0f`), `isfinite(n)` is `true` and the ternary returns `n` unchanged (preserving sign bit `-0.0f` and subnormals). For tail lanes `j >= count`, `n` is `0.f`, and `isfinite(0.f) ? 0.f : ...` evaluates to `0.f`, matching `0e3fecfe0` (`ks[t][i] = 0.f`, `k0[t] = 0.f`, `k1[t] = 0.f`).
   - All bulk MMAs use `asm volatile("mma.sync.aligned...")` and all post-MMA norm/scale multiplications use explicit `__fmul_rn` intrinsics (`eb3.cuh:316,409-410`, `eb4.cuh:177-178`), preventing FMA contraction or instruction reordering across the guard.
   - *(Note on R-E4, `docs/APA.md:107-136`):* Clause 3 itself (`docs/APA.md:136`) is already phrased route-generally (*"A key whose stored norm is non-finite, for any reason, makes every row that reads it non-finite"*), though Section 8's lead-in (`docs/APA.md:107-110,130`) frames the contract around `tensor_cuda.apa_sp2`'s packed and dense routes while `ApaDecodeSession` (Section 9) and `apa_eb3*` / `apa_eb4*` live outside `apa_sp2`.

---

### Question 2 — Part B, the revision bumps

1. **Exact-once bump per written buffer across all branches (evidence: static source reading of `tensor_cuda/src/apa_spo/packed_launcher.cuh:230-370` and `tensor_cuda/src/bindings.cpp:3089-3103,3177-3181`):**
   - **`_spo2.packed_append` (`apa_spq1_pack`, `packed_launcher.cuh:230-268`):**
     - `N64 == 0` (`start == S`): returns at `:246` before any launch or `mark_modified()` — writes nothing, bumps nothing.
     - `N > 0`, `tq == true` (TQ4, `:249-256`) and `tq == false` (INT4, `:257-263`): launches `spq1::pack_tq` or `spq1::pack_int4_rows`, checks `cuda_check_last`, restores device, and executes `codes.mark_modified(); sc.mark_modified();` (`:266-267`) once each. `k`, `rotated`, `norms`, `bnd` are `const NDArray&` and unwritten.
   - **`_spo2.packed_append_pitched` (`apa_spq1_pack_pitched_impl<false>`, `packed_launcher.cuh:269-358`):**
     - `apa_ds1::visible` (`:23-30`, called at `:304`) enforces `S >= 1`. Thus `N == S - start == 0` implies `start == S >= 1`.
     - `N == 0 && prefill == nullptr`: neither `copy_rows` nor `pack_tq` runs; `:346-351` evaluates `if (0 || nullptr)` (false), `if (0 && v)` (false), `if (0)` (false) — writes nothing, bumps nothing.
     - `N == 0 && prefill != nullptr`: `:300` enforces `prefill->shape == {B, H, start, D}` with `B, H > 0, start == S >= 1, D == 128`, so `width = start * 256 > 0` and `copy_rows(k, *prefill, 0)` (`:334`) writes `k` only; `:346-351` bumps `k` once (`N || prefill`) and leaves `v`, `codes`, `sc` unbumped.
     - `N > 0` (with or without `prefill`, with or without `v`/`v_rows`): writes `k` (once or twice if `prefill` is also non-empty, `:334,336`), writes `v` iff `v != nullptr` (`:337`), and writes `codes` and `sc` via `spq1::pack_tq` (`:339-341`). Lines `346-351` bump `k` **once** (`N || prefill`), `v` **once** iff `v != nullptr` (`N && v`), and `codes` and `sc` **once each** (`if (N)`). The temporary `[rot, norm]` returned by `apa_spq1_prepare_pitched_impl` (`:338`) are local `NDArray`s inaccessible to callers.
     - Storage aliasing cannot cause a double bump: `v && v->storage == k.storage` is refused at `:299`, and `k`/`v` (`BFloat16`), `codes` (`Uint8`), and `sc` (`Float32`) have distinct `DType`s with no cross-dtype `Storage`-sharing view in TensorCUDA.
   - **`_spo2._session_append` (`apa_session_append`, `packed_launcher.cuh:361-369`):**
     - Enforces `k_rows.shape[2] > 0` (`N > 0`) and passes `prefill = nullptr` and non-null `&v, &v_rows` into `apa_spq1_pack_pitched_impl<true>`, writing and bumping `k`, `v`, `codes`, and `sc` once each.
   - **No path writes `codes` or `scales` and returns before the bump, and no path bumps an unwritten buffer.** (Only if `cudaMemcpy2DAsync` or a kernel launch throws a CUDA runtime error after partial asynchronous device work does execution unwind before `mark_modified()`, which is an error abort rather than a successful call.)

2. **Validation before first bump (evidence: static source reading):**
   - Every validation check in `apa_spq1_pack` (`packed_launcher.cuh:234-251`), `apa_session_append` (`:363-365`), and `apa_spq1_pack_pitched_impl` (`:272-323`), as well as every check inside `apa_spq1_prepare_pitched_impl` (`:199-219`, all of whose predicates are already checked by `:272-322`), plus `cuda_check_last` and `device.restore()`, executes strictly before the first `mark_modified()` call (`:266`, `:346`).

3. **Other writers of `codes` or `scales` in the package (evidence: package-wide grep of `tensor_cuda/`):**
   - **None among caller-visible `Tensor` buffers.**
   - `_spo2.packed_prepare`, `_spo2.packed_prepare_pitched` (`packed_launcher.cuh:170-228`), `apa_eb2b_quantize` (`eb2b.cuh:183-199`), and `kv_int4_pack` (`bindings.cpp:2436-2441`) allocate and return fresh `NDArray`/`Tensor` outputs (`revision == 0`).
   - `apa_int4_append_workspace` (`tensor_cuda/src/kernels.cu:8317-8340`) writes `ApaInt4Workspace::codes` and `ApaInt4Workspace::scales` in place, but `ApaInt4Workspace` is an opaque C++ struct (`bindings.cpp:2092-2105`) that never exposes `codes` or `scales` as `Tensor` objects to Python or autograd.

4. **Caller and consumer impact (evidence: static source reading + consumer root source grep):**
   - **`ApaDecodeSession` (`tensor_cuda/tensor_cuda/apa_decode_session.py:92-115,130-177`):** Safe and strictly improved. `self._append` (`:152-153`) calls `_spo2._session_append(*self._kv, *self._workspace, ...)` and immediately calls `self._publish(start + rows, generation + 1)`, which re-snapshots `_revisions((*self._kv, *self._workspace, *self._tables))` (`:95`). Subsequent `append()` and `decode()` calls see matching revisions in `_check_binding()` (`:108-110`), while an external `_spo2.packed_append*` mutation of `session._workspace` (`codes` or `scales`) is now caught and refused with `"ApaDecodeSession: cache buffer modified outside session"`.
   - **`ApaSpq1Workspace` (`tensor_cuda/tensor_cuda/__init__.py:1689-1812`) and `PackedSpKeys` (`tensor_cuda/tensor_cuda/apa_packed.py:205-248`):** Both record only `k.revision` (`__init__.py:1731`, `apa_packed.py:213`), not `codes.revision` or `scales.revision`, so bumping `codes` and `scales` does not invalidate either wrapper.
   - **`tc.checkpoint` (`tensor_cuda/src/bindings.cpp:155-215`) and `tc.attach_vjp` (`tensor_cuda/src/autograd.cpp:252-298`):** Both snapshot `data().revision()` on every explicit `inputs` slot (regardless of dtype, provided at least one input has `requires_grad=True` under grad mode). A `codes` (`uint8`) or `scales` (`float32`) buffer passed as an explicit input and subsequently mutated by `packed_append*` is now refused on backward (`"checkpoint: saved input slot <i> was modified after the checkpointed forward"` / `"saved input slot <i> was modified after attachment"`), or after forward if mutated inside `fn`.
   - **Consumer roots (`/mnt/ForgeRealm/Project-Voice/engine`, `/mnt/ForgeRealm/GRAPA-Native-LLM`, `/mnt/ForgeRealm/GraftRepository/core`):** Read-only source grep found **`0` callers** of `packed_append`, `packed_append_pitched`, `_session_append`, `_session_decode`, `eb3_run*`, `eb4_run*`, `apa_eb3*`, `apa_eb4*`, `ApaDecodeSession`, `ApaSpq1Workspace`, or `PackedSpKeys` across all three consumer roots. (`GraftRepository/core/gemma4_tc.py:251,270` and `deepseek_v2_lite_tc.py:201` call `tc.kv_int4_pack`, which returns fresh buffers; `Project-Voice/engine/kokoro_tc` uses `tc.checkpoint` / `attach_vjp` on audio decoder tensors only.)

5. **Accuracy and minimality of the three docstring and comment sites (evidence: diff inspection):**
   - `tensor_cuda/src/bindings.cpp:169-171` (`checkpoint_py` comment): `APA's packed_append,` removed; **accurate, nothing else altered.**
   - `tensor_cuda/tensor_cuda/__init__.py:1492-1495` (`checkpoint` docstring): `APA's ``packed_append``;` removed; **accurate, nothing else altered.**
   - `tensor_cuda/src/bindings.cpp:2805-2806` (`attach_vjp` docstring): `and APA's packed_append` removed, **but a new sentence `"APA's packed_append updates each written buffer's revision."` was added** -> **violates R-A2 (`F1`, MAJOR)** and omits `packed_append_pitched` / `_session_append`.

---

### Question 3 — Part D, the clean-checkout tests

1. **Preservation of every `0e3fecfe0` assertion (evidence: diff reading + single-node CPU pytest runs):**
   - Every assertion present at `0e3fecfe0` in `tests/test_bp_kernel_3.py`, `tests/test_bp_kernel_4.py`, and `tensor_cuda/tests/test_eng1.py` is preserved without weakening:
     - `tests/test_bp_kernel_3.py:112-138` keeps all three assertions of `test_variant_a_bytes_and_default_body_unchanged` and all six `assert` lines (seven predicates) of `test_native_ownership_and_mma_sites`, re-pointed via `_bp3_source()` (which adds an explicit SHA-256 verification against `artifacts/bp_kernel_3/registration.json['pins']` at `:115`). *(Note: `test_variant_a_bytes_and_default_body_unchanged` also failed on a full `0e3fecfe0` archive once `artifacts/bp_kernel_3/baseline/kernels.cu` was present because its previous `FileNotFoundError` at `:120` had masked `bp_kernel_1` byte-offset drift, prefix drift, and ENG9-C's `ops.cpp` edit; applying R-C2 to it was necessary.)*
     - `tests/test_bp_kernel_4.py:90-130` keeps all assertions of `test_downstream_red_stops_timing`, `test_receipt_adversarial_schema` (including all 5 adversarial receipt mutations), and `test_original_regions_and_backward_switch` (adding a SHA-256 check on `artifacts/bp_kernel_3/baseline/ops.cpp` at `:124`).
     - `tensor_cuda/tests/test_eng1.py:838-890` keeps `test_e6_terrain_writes_nothing`'s subprocess execution of all 6 `E6_WRITERS` and its `returncode == 0`, `ordered`, `uall`, and `stat` equality assertions, and adds `test_e6_snapshot_same_size` (`:864-872`) to guard against size-only snapshot regressions (`mC2`).

2. **R-C1 — `tmp_path` references in `tests/test_bp_kernel_4.py:90-112` (evidence: static reading of `scripts/bp_kernel_4.py` + `scripts/bp_kernel_2.py` + single-node CPU pytest):**
   - **Yes — they exercise the exact same code paths.** In `scripts/bp_kernel_4.py:182-203`, when `dry=True` (`empty_receipt(True)`), `k.REFERENCE` (`artifacts/bp_kernel_4/reference.npz`) and `k.BACK_REFERENCE` (`artifacts/bp_kernel_2/reference.npz`, also untracked) are accessed **only** by `sha(REFERENCE)` and `sha(BACK_REFERENCE)` inside `empty_receipt(True)` to populate the two 64-hex-char receipt fields `reference_sha256` and `backward_reference_sha256`. Neither `experiment(b, r, ...)` under `dry=True` (which uses `b.ref` and `b.backref` computed in memory by `CPU()` from `TINY` deterministic inputs) nor `validate_receipt(r)` (which compares `set(r.keys()) == set(empty_receipt(True).keys())` and checks schema/timing/verdict invariants, never comparing against pinned reference digests) reads array contents from `REFERENCE` or `BACK_REFERENCE`.
   - `_dry_backend(tmp_path, monkeypatch)` (`tests/test_bp_kernel_4.py:90-96`) constructs `b = k.CPU()`, writes genuine `save_npz` forward (`b.ref`) and backward (`k.parent.reference(b.x, b.snapshot('a'), b.s)`) `.npz` files under `tmp_path`, and monkeypatches `k.REFERENCE` and `k.BACK_REFERENCE` to those paths, exercising `sha(...)`, `experiment(...)`, and `validate_receipt(...)` identically with zero assertions on the real untracked files lost or skipped.

3. **R-C2 — `D_PIN_TRACE.json` merge-ancestry verification, what each pin guards now, and whether it can still fail (evidence: git first-parent merge-ancestry check on `artifacts/eng10/D_PIN_TRACE.json` + static reading):**
   - **Merge ancestry:** Verified programmatically against `git log --first-parent --merges 0e3fecfe0` (`44` first-parent merges; `bad trace entries: []`). Every commit in both `after_bp4_line_history` and `exact_pickaxe_changes` across every pin in `D_PIN_TRACE.json` is strictly an ancestor of the second parent (and not the first parent) of a promoted first-parent production merge (`a28e28ef8` `mf-chain`, `3a678e066` `p1t`, `d7887e5eb` `eng1`, `7af8036b5` `eng3`, `7a21f68e4` `bwdh5s`, `d92d6108b` `eng6`, `2ae7d04ff` `eng7`, `6f23891f7` `eng8prom`, `5a1d4859a` `eng9prom`).
   - **What each pin guards now and how it can fail:**
     - `test_bp_kernel_3.py:121-129` (`test_variant_a_bytes_and_default_body_unchanged` — 3 re-pointed pins: `bp_kernel_1` `variant_a_region` bytes `[107888:111834]`, prefix before `// BP-KERNEL-1 opt-in variants;`, and `apa_selective_train` default `from_op` body) and `test_bp_kernel_3.py:132-138` (`test_native_ownership_and_mma_sites` — 1 re-pointed region `// BP-KERNEL-3 g1/g2. .. // --- APA blend+softmax`): Because `artifacts/bp_kernel_4/baseline/{kernels.cu,ops.cpp}` is BP-KERNEL-3's exact registered post-image (`223b098d...` and `f38adb00...`), verified against `bp_kernel_3/registration.json['pins']` by `_bp3_source()`, these four pins guard the integrity of BP-KERNEL-3's tracked pre-image (`artifacts/bp_kernel_3/baseline/`) and post-image (`artifacts/bp_kernel_4/baseline/`) and all invariants between them. They still fail if any of those tracked baseline or `registration.json` files is corrupted, truncated, or missing, **not** on future edits to live `tensor_cuda/src/`.
     - `test_bp_kernel_4.py:116-117` (`reg['regions']`: `bp_kernel_1`, `forward_kernel`, `forward_launcher` re-pointed to `artifacts/bp_kernel_4/baseline/kernels.cu`) and `test_bp_kernel_4.py:122-127` (`backward_switch` `if (tc::bp_kernel_2_get_variant() != "a") ..` from `bp_kernel_4/baseline/ops.cpp` checked in `artifacts/bp_kernel_3/baseline/ops.cpp`): Because BP-KERNEL-4's own post-images (`kernels.cu` `196beae9...`, `ops.cpp` `a1a3adb0...`) were never archived in a later campaign's `baseline/` directory, re-pointing these two pins per R-C2's literal rule (*"where they hold the pinned region with its pinned hash"*) guards on-disk consistency of `bp_kernel_4/baseline/kernels.cu` against `bp_kernel_4/registration.json['regions']` and consistency of the backward-switch block between `bp_kernel_3/baseline/ops.cpp` (verified against `bp_kernel_3/registration.json` `before_sha256`) and `bp_kernel_4/baseline/ops.cpp`. They fail only if those tracked baseline/registration files are altered or missing, **not** on live `tensor_cuda/src/` edits.
     - `test_bp_kernel_4.py:118-121` (`static thread_local std::string bk2_variant .. namespace ops {` in live `tensor_cuda/src/ops.cpp`) and `test_bp_kernel_4.py:128-129` (`src.count('BP-KERNEL-4 BEGIN') == 1 and 'template<bool DIAG>' in src` in live `tensor_cuda/src/kernels.cu`): **Kept pointed at live engine source**; they still guard live `tensor_cuda/src/{ops.cpp,kernels.cu}` and fail if a future engine edit removes or alters them.

4. **R-C3 — `e6_snapshot` roots, exclusions, and writes caught by git probe that `e6_snapshot` misses (evidence: static reading of `tensor_cuda/tests/test_eng1.py:838-890` + `.gitignore` + empirical `os.walk` probe):**
   - **Roots and exclusions:** Matches the replaced git probe. For a normal worktree or archive run (`target = <root>/artifacts`), `outer == target`, `ordered = _e6_files(<root>/artifacts, exclude_eng1=True)` prunes top-level `artifacts/eng1`, and `stat = ordered`, `uall = sorted(stat)`. For an ENG1 staged arm copy nested under `<root>/artifacts/eng1/<arm>/artifacts`, `outer` resolves to `<root>/artifacts` (`ordered` covers `<root>/artifacts` minus `artifacts/eng1`), while `stat = _e6_files(target, exclude_eng1=False)` covers the nested arm's `artifacts/` tree in full — matching the old `-uall` target probe.
   - **Writes the old `git status --porcelain --ignored` probe would catch that `e6_snapshot` misses:**
     1. **Symlinks to existing directories** (`F3`, `test_eng1.py:844`): `os.walk(..., followlinks=False)` places directory symlinks into `dirs` (not `names`) and never descends into them, so `_e6_files` records nothing while `git status` reports `??` / `!!`.
     2. **Replacing a regular file with a symlink to identical bytes (or re-pointing a symlink between two targets with identical bytes):** `_e6_files` dereferences symlinks via `path.open("rb")` and `path.stat()`, seeing unchanged `[size, sha256]`, whereas `git status` hashes symlink mode `120000` + `readlink` target text. (A new dangling symlink raises `FileNotFoundError` at `:849`.)
     3. **Permission/mode changes on tracked files** (e.g., `chmod +x` / `chmod -x` `0644 <-> 0755`): `_e6_files` records `[st_size, sha256]` without `st_mode`, whereas `git status` (with `core.filemode=true`) reports ` M`.
     4. **New empty `.gitignore`-matched directories** under `artifacts/` (e.g., `artifacts/__pycache__/`, `artifacts/.pytest_cache/`, `artifacts/apa_sp3/scratch/` per `.gitignore:2,21,36-44`): `git status --porcelain --ignored` reports `!! <dir>/`, whereas `_e6_files` records files only. *(Non-ignored empty directories are ignored by both `git status` and `_e6_files`; regular `.gitignore`-matched files ARE caught by `_e6_files` because `os.walk` ignores `.gitignore`.)*

---

### Question 4 — The staged GPU lines

Reading `scripts/eng10_gpu_step.py`, `scripts/eng10_gpu_rows.py`, `scripts/eng10_gpu_line.py`, `scripts/eng10_gpu_verdict.py`, `scripts/eng10_mutants.py`, and `scripts/eng10_suite.py` (evidence: static source reading + `test_eng10_verdict_import.py::test_import` CPU run):

- **Yes — when launched via `line["launch"]` (`python3 -B -P scripts/eng10_gpu_line.py run <line>`), the staged lines measure what G2, G3, G7, G8, and G9 specify.**
- **G2 coverage and per-site B witness (`eng10_gpu_rows.py:85-189`, `eng10_gpu_verdict.py:61-104`):**
  - `a_cases` enumerates all `10` entries in `artifacts/eng10/A_CENSUS.json` (`6` default-build entries in `g2` across `B, E, M`; `4` hooks-build `_p1_test_run` entries in `g2_hooks` across `BH, EH`), all `9` EB3 variants (`0..8`), `partition` and `row` carry, EB4 `force_bf16 in {False, True}`, compact and pitched capacities (`S = 273`, `cap = 280` when pitched and `variant != 2`), both `j0` (`key = 260`, chunk `1` local key `4`, `r = 4`) and `j1` (`key = 269`, chunk `1` local key `13 = 8 + 5`, `r = 5`) loads in a 2-chunk tail geometry, raw `+Inf`, `-Inf`, `NaN` stored scales, and `K+Inf` via engine prepare/append/session.
  - **Per-site B witness construction:** `a_arrays` (`eng10_gpu_rows.py:118-137`) sets `rotation = I_128`, chooses `codes` nibbles in `{10, 11, 12, 13, 14}` where codebook entries `(np.arange(16) - 7.5) / 32` are strictly positive (`> 0`), sets `q` head `0` strictly negative (`< 0`), and `q` head `1` strictly positive (`> 0`). Consequently, the unscaled quantized dot `acc` is strictly negative for head `0` and strictly positive for head `1`. On Build `B`/`BH` (no norm guard), `scales[0, 0, key] = +Inf` produces bulk score `-Inf` on head `0` (weight `0`, output stays **finite**) and `+Inf` -> `NaN` on head `1`; `scales[0, 0, key] = -Inf` produces `-Inf` on head `1` (output stays **finite**) and `+Inf` -> `NaN` on head `0` — including on EB4 where `fmaxf` across `g in 0..G-1` in `tk8` choose drops `NaN` from one head in favor of the finite head's `exp(blog - lz)`.
  - `a_verdict` (`eng10_gpu_verdict.py:72,89-91,100`) collects `witnesses[site]` whenever `pair[b][1][head] == 0` on `+Inf` (head `0`) or `-Inf` (head `1`), and enforces `valid(required <= witnesses.keys(), "INVALID missing B witness ...")` for `required = {"bulk_copy", "bulk_swap", "bulk_stats"}`, returning `"INVALID"` (never `"PASS"`) if any site lacks a finite-reader B witness.
  - *(Scope note:* G2 fixes `B=1, H=4, KVH=2` (`G=2`), so reading rows are heads `0, 1` (`pair[e][1] == [128, 128, 0, 0]`) and non-reading rows are heads `2, 3` (`differences(bits[2:], clean[2:]) == 0`); `G=4, 8` and odd `G` are covered statically and by G7.)
- **Per-element unsigned-view comparison (`eng10_gpu_rows.py:62-79`, `eng10_gpu_verdict.py:32-46`):**
  - `words(t)` checks `tuple(t.shape) == a.shape`, verifies for `bfloat16` that `tensor_to_numpy`'s `bf16 -> fp32` device cast (`bindings.cpp:122`, `kernels.cu:844` `mov.b32 {0,h}`) widened losslessly with zero low-16 bits (`not np.any(u & 65535)`) before extracting `(u >> 16).astype(np.uint16)` (preserving exact NaN payload/sign bits), and views `float32`/`uint8` as `uint32`/`uint8`.
  - `unpack` and `differences` validate `dtype`, `shape`, byte count, unsigned `dtype.kind == "u"`, and L19 non-zero/non-constant variation (`wr.varied`) before computing `int(np.count_nonzero(a != b))`.
- **G3 coverage (`eng10_gpu_rows.py:213-325`, `eng10_gpu_verdict.py:108-172`):**
  - Covers `12` cases across `packed_append` (TQ4, INT4, `N=0` noop, refused `bnd.numel() == 14`), `packed_append_pitched` (`k`, `k+v`, `prefill+k+v`, `prefill`-only `N=0`, `N=0` noop, refused), and `_session_append` (valid, refused). Verifies exact `+1` revision delta on every written buffer, `+0` on unwritten/noop/refused buffers, no writes outside `[lo, hi)`, payload bit-identity across `B, E, M`, and `tc.checkpoint` backward refusal (`"checkpoint: saved input slot 1 was modified after the checkpointed forward"`) on every written dtype (`uint8`, `float32`, `bfloat16`, paired with a differentiable float32 leaf in slot `0`) on `E` vs clean gradient replay `[0.5, -1.0, 4.0, 6.0]` on `B`.
- **Mutant markers and kills (`eng10_mutants.py:10-89`, `eng10_gpu_step.py:45`, `eng10_gpu_verdict.py:253-254,297`):**
  - Single `-DENG10_MUTANTS=1` build `M` implements `mE1` (`bulk_copy`), `mE2` (`bulk_swap`), `mE3` (`bulk_stats`), `mE4` (`+Inf`-only guard across all 3 sites), `mA1` (`packed_append` unbumped), `mA2` (pitched/session `codes` & `scales` unbumped), and `mA3` (`codes` & `scales` bumped before validation in `apa_spq1_pack`), printing `ENG10_MUTANT_LINE <id>` to `stderr` once per mutated launch/call. (`mE5` is rightly omitted because R-E2 needed no propagation fix.)
  - `evaluate()` (`eng10_gpu_verdict.py:253-254`) requires `r["markers"] == ["ENG10_MUTANT_LINE " + mutant] * len(data["rows"])` when `mutant` is set and `[]` when unset (and checks unset-`M` bitwise/revision equality with `E` in `g2` and `g3`). `main()` (`:297`) checks `mC2` has `verdict == "KILLED"`, `rc == 1`, and `markers == ["ENG10_MUTANT_LINE mC2"] * 2`.
- **Pre-lease module `sha256` refusal and `L125` lease check:**
  - `scripts/eng10_gpu_step.py:1-3`, `scripts/eng10_gpu_rows.py:1-3`, and `scripts/eng10_suite.py:2-4` all run `forge-gpu-lease-check --require-held` as their first executable statement before importing `tensor_cuda` or touching `CUDA_VISIBLE_DEVICES`, exiting `3` on failure.
  - Pre-lease module `sha256` refusal holds via `line["launch"]` (`eng10_gpu_line.py:83-99,154`), subject to Finding **`F2`** if `line["command"]` is invoked directly.
- **Fail-closed verdict (`eng10_gpu_verdict.py:229-310`):**
  - `evaluate()` returns `"INVALID"` or `"FAIL"` on any `None`/missing `RESULT.json`, wrong `plan_sha256`, `complete != True`, `first_unmet`, `peak_host_bytes <= 0`, drifted module `sha256`, missing arm run, non-zero worker `rc`, marker mismatch, missing G7 partition (`all(len(p) == 9)` required at `:289`), or failed `mC2`. When `ok` is `False`, `main()` writes `GPU_CHECK_<digest>.json` instead of `GPU_VERDICT.json` and exits `1`.

---

### Question 5 — New defects anywhere in the diff

Audited all `19` changed/added files in `git diff 0e3fecfe0 351f1e4d6 -- tensor_cuda tests scripts` (`2,592` diff lines):
- **Product files (`eb3.cuh`, `eb4.cuh`, `packed_launcher.cuh`, `bindings.cpp`, `tensor_cuda/__init__.py`):**
  - **No runtime defects** (no wrong result, abort, race, out-of-range index, or hidden failure).
  - **One ruling / test-boundary violation:** Finding **`F1`** (**MAJOR**, `tensor_cuda/src/bindings.cpp:2806`), adding an extra sentence to `tc.attach_vjp.__doc__` outside R-A2 to satisfy `tensor_cuda/tests/test_bwd_r1_review.py:129`.
- **Test files (`test_bp_kernel_3.py`, `test_bp_kernel_4.py`, `test_eng1.py`, `test_eng10_verdict_import.py`):**
  - **One limited-reach snapshot defect:** Finding **`F3`** (**MINOR**, `tensor_cuda/tests/test_eng1.py:844`), `_e6_files` omitting directory symlinks and raising `FileNotFoundError` on dangling symlinks.
- **Gate scripts (`scripts/eng10_*.py`):**
  - **One staged-command wrapper split:** Finding **`F2`** (**MINOR**, `scripts/eng10_gpu_step.py:66`), direct `GPU_LINES.json` `command` execution acquiring a lease before failing on `KeyError: 'ENG10_PREFLIGHT'` if `line["launch"]` is bypassed.

---

## Scope, Mechanism & Operand Census

- **Measures:** Compliance of `0e3fecfe0..351f1e4d6` with `orders/ENG10_ENGINE_ROUND.md` rulings R-E1..R-E4, R-A1..R-A2, R-C1..R-C3, staged gates G2/G3/G7/G8/G9, and absence of new defects.
- **Does not cover:** Lead-run GPU execution results, `W1B-DEFAULT-SKIP`, runtime speed, or promotion.

### Operand Census — Callers of EB Entries and Packed Append Entries

#### 1. Package (`tensor_cuda/`)
- **EB entries (`eb3_run`, `eb3_run_pitched`, `eb4_run`, `eb4_run_pitched`, `_session_decode`, `_p1_test_run*`):**
  - Native C++ implementations: `tensor_cuda/src/apa_spo/eb3.cuh:931-1197` (`tc::apa_eb3_run`, `tc::apa_eb3_run_pitched`, `tc::apa_session_decode`), `tensor_cuda/src/apa_spo/eb4.cuh:694-868` (`tc::apa_eb4_run`, `tc::apa_eb4_run_pitched`); declarations at `tensor_cuda/include/tc/ops.h:336-353`.
  - Pybind11 `_spo2` bindings: `tensor_cuda/src/bindings.cpp:3047-3069` (`_p1_test_run`, `_p1_test_run_pitched`, `TC_APA_P1_TEST_HOOKS` builds only), `bindings.cpp:3151-3176` (`eb3_run`, `eb3_run_pitched`), `bindings.cpp:3182-3189` (`_session_decode`), `bindings.cpp:3197-3217` (`eb4_run`, `eb4_run_pitched`).
  - Public Python wrappers: `tensor_cuda/tensor_cuda/__init__.py:1873-1884` (`apa_eb3`, `apa_eb3_pitched`), `__init__.py:1896-1907` (`apa_eb4`, `apa_eb4_pitched`), `tensor_cuda/tensor_cuda/apa_decode_session.py:163-177` (`ApaDecodeSession._decode`, `decode`, `decode_diagnostics` -> `_spo2._session_decode`).
- **Packed append entries (`packed_append`, `packed_append_pitched`, `_session_append`):**
  - Native C++ implementations: `tensor_cuda/src/apa_spo/packed_launcher.cuh:230-268` (`apa_spq1_pack`), `packed_launcher.cuh:269-358` (`apa_spq1_pack_pitched_impl`, `apa_spq1_pack_pitched`), `packed_launcher.cuh:361-369` (`apa_session_append`); declaration at `tensor_cuda/include/tc/ops.h:342`.
  - Pybind11 `_spo2` bindings: `tensor_cuda/src/bindings.cpp:3089-3096` (`packed_append_pitched`), `bindings.cpp:3097-3103` (`packed_append`), `bindings.cpp:3177-3181` (`_session_append`).
  - Python callers in package:
    - `tensor_cuda/tensor_cuda/__init__.py:1735-1752` (`ApaSpq1Workspace.append` -> `_spo2.packed_append`); also called from `ApaSpq1Workspace.__init__` (`__init__.py:1726`) and `PackedSpKeys.__init__` / `PackedSpKeys.append` (`tensor_cuda/tensor_cuda/apa_packed.py:211,246` via `ApaSpq1Workspace`).
    - `tensor_cuda/tensor_cuda/__init__.py:1754-1809` (`ApaSpq1Workspace.append_pitched` -> `_spo2.packed_append_pitched`).
    - `tensor_cuda/tensor_cuda/apa_decode_session.py:130-161` (`ApaDecodeSession._append`, `seed_prefill`, `append` -> `_spo2._session_append`).

#### 2. In-Repo Tests and Scripts (`tensor_cuda/tests/`, `tests/`, `scripts/`)
- **Tests referencing EB / append entries (`12` test modules; `test_eng8a_stand_in.py` listed by path from grep only and not opened per L74):**
  - `tensor_cuda/tests/bwd_r1_support/oracle.py`
  - `tensor_cuda/tests/test_apa_ds1_pitched.py`
  - `tensor_cuda/tests/test_apa_ds1def_host.py`
  - `tensor_cuda/tests/test_apa_p1_early_counter.py`
  - `tensor_cuda/tests/test_apa_p1_exact_tie.py`
  - `tensor_cuda/tests/test_apa_p1_tickets.py`
  - `tensor_cuda/tests/test_apa_p1d_policy.py`
  - `tensor_cuda/tests/test_apa_p1f1_cpu.py`
  - `tensor_cuda/tests/test_apa_p1f2_cpu.py`
  - `tensor_cuda/tests/test_apa_p1f3_cpu.py`
  - `tensor_cuda/tests/test_bwd_r1_review.py` (`:129`, docstring substring check on `tc.attach_vjp.__doc__`)
  - `tensor_cuda/tests/test_eng8a_stand_in.py` *(not opened)*
- **Scripts referencing EB / append entries:** `scripts/apa_ds1def_harness/session_gpu.py`, `scripts/apa_ds1def_harness/COVERAGE.py`, `scripts/apa_pf2f2_nonfinite.py`, `scripts/eng8h_catalogue_eng5.py`, `scripts/eng10_cpu.py`, `scripts/eng10_gpu_rows.py`, `scripts/eng10_host_proof.py`, `scripts/eng10_mutants.py`.

#### 3. Consumer Roots (Read-Only Grep)
- `/mnt/ForgeRealm/Project-Voice/engine`: **`0` callers** of EB entries or packed append entries. (`kokoro_tc` uses `tc.checkpoint` / `attach_vjp` on audio decoder activations only.)
- `/mnt/ForgeRealm/GRAPA-Native-LLM`: **`0` callers** of EB entries or packed append entries in repository source.
- `/mnt/ForgeRealm/GraftRepository/core`: **`0` callers** of EB entries or packed append entries. (`gemma4_tc.py:251,270` and `deepseek_v2_lite_tc.py:201` call `tc.kv_int4_pack`, which allocates fresh outputs rather than appending in place.)

---

## Commands Run (with Exit Codes and Outputs)

All commands ran with `TMPDIR=/tmp/eng10rev1_scratch`, `CUDA_VISIBLE_DEVICES=99`, `nice -n 19`, and explicit `timeout`:

1. **Scratch creation and ENG10 diff export** — **exit `0`**
   ```
   mkdir -p /tmp/eng10rev1_scratch && TMPDIR=/tmp/eng10rev1_scratch CUDA_VISIBLE_DEVICES=99 nice -n 19 timeout 120s git -C /mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10 diff --name-status 0e3fecfe0 351f1e4d6 && echo "---DIFF---" && TMPDIR=/tmp/eng10rev1_scratch CUDA_VISIBLE_DEVICES=99 nice -n 19 timeout 120s git -C /mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10 diff 0e3fecfe0 351f1e4d6 -- tensor_cuda tests scripts > /tmp/eng10rev1_scratch/eng10.diff && wc -l /tmp/eng10rev1_scratch/eng10.diff
   ```
   Output summary: listed `5` modified files (`eb3.cuh`, `eb4.cuh`, `packed_launcher.cuh`, `bindings.cpp`, `tensor_cuda/__init__.py`, plus `test_eng1.py`, `test_bp_kernel_3.py`, `test_bp_kernel_4.py` -> `8` modified total) and `12` added code/test/script files (`scripts/eng10_*.py`, `tensor_cuda/tests/test_eng10_verdict_import.py`) plus `orders/ENG10_ENGINE_ROUND.md` and `artifacts/eng10/*`; `2592 /tmp/eng10rev1_scratch/eng10.diff`.

2. **List `tensor_cuda/src/apa_spo/` headers** — **exit `0`**
   ```
   TMPDIR=/tmp/eng10rev1_scratch CUDA_VISIBLE_DEVICES=99 nice -n 19 timeout 60s ls -la /mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10/tensor_cuda/src/apa_spo/
   ```
   Output summary: `17` `.cuh` files (`baseline_dump.cuh`, `d1.cuh`, `eb2b.cuh`, `eb2b_values.cuh`, `eb3.cuh`, `eb3_tuning.cuh`, `eb4.cuh`, `eb4_tuning.cuh`, `launcher.cuh`, `merge.cuh`, `packed.cuh`, `packed_launcher.cuh`, `packed_prefill.cuh`, `parallel.cuh`, `spq4.cuh`, `spq6.cuh`, `tensor.cuh`).

3. **Census all norm/scale identifiers across `tensor_cuda/src/apa_spo/`** — **exit `0`**
   ```
   TMPDIR=/tmp/eng10rev1_scratch CUDA_VISIBLE_DEVICES=99 nice -n 19 timeout 60s grep -rn -E '\b(scales|sc|norms|kscale)\b' /mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10/tensor_cuda/src/apa_spo/
   ```
   Output summary: confirmed every `scales`/`sc`/`norms`/`kscale` reference across all `17` `apa_spo` headers; `0` unguarded decode loads.

4. **Two unscoped consumer grep starts (`task-57`, `task-65`)** — **exit `canceled` (self-started, cancelled when walking `GRAPA-Native-LLM/eval_runs` and nested `WorkTree/`), replaced by source-scoped grep (#5)**

5. **Package and consumer-root source grep for EB and append callers** — **exit `0`**
   ```
   TMPDIR=/tmp/eng10rev1_scratch CUDA_VISIBLE_DEVICES=99 nice -n 19 timeout 60s bash -c '... grep -rn ... > /tmp/eng10rev1_scratch/in_repo_callers.txt ... grep -rn --include="*.py" --include="*.cpp" --include="*.cu" --include="*.cuh" --include="*.c" --include="*.h" --exclude-dir=.git --exclude-dir=__pycache__ --exclude-dir=WorkTree --exclude-dir=Fork --exclude-dir=artifacts --exclude-dir=checkpoints --exclude-dir=eval_runs --exclude-dir=build ... /mnt/ForgeRealm/Project-Voice/engine /mnt/ForgeRealm/GRAPA-Native-LLM /mnt/ForgeRealm/GraftRepository/core'
   ```
   Output summary: `283` in-package lines in `/tmp/eng10rev1_scratch/in_repo_callers.txt`; `0` hits in `Project-Voice/engine` and `GRAPA-Native-LLM`; `4` `tc.kv_int4_pack` hits (and `0` packed append / EB hits) in `GraftRepository/core` (`gemma4_tc.py:187,251,270`, `deepseek_v2_lite_tc.py:201`).

6. **In-repo test and script caller grep** — **exit `0`**
   ```
   TMPDIR=/tmp/eng10rev1_scratch CUDA_VISIBLE_DEVICES=99 nice -n 19 timeout 60s grep -rn --exclude-dir=__pycache__ -E "(packed_append|packed_append_pitched|_session_append|_session_decode|eb3_run|eb3_run_pitched|eb4_run|eb4_run_pitched|apa_eb3|apa_eb4|ApaDecodeSession|ApaSpq1Workspace|_p1_test_run)" .../tensor_cuda/tests .../tests .../scripts > /tmp/eng10rev1_scratch/in_repo_test_callers.txt && wc -l /tmp/eng10rev1_scratch/in_repo_test_callers.txt
   ```
   Output summary: `426 /tmp/eng10rev1_scratch/in_repo_test_callers.txt` (including `tensor_cuda/tests/test_bwd_r1_review.py:129`).

7. **Consumer-root `checkpoint` and `attach_vjp` grep** — **exit `0`**
   ```
   TMPDIR=/tmp/eng10rev1_scratch CUDA_VISIBLE_DEVICES=99 nice -n 19 timeout 60s bash -c 'for root in /mnt/ForgeRealm/Project-Voice/engine /mnt/ForgeRealm/GRAPA-Native-LLM /mnt/ForgeRealm/GraftRepository/core; do ... grep -rn ... -E "\b(checkpoint|attach_vjp)\b" "$root" || true; done'
   ```
   Output summary: confirmed `Project-Voice/engine/kokoro_tc` uses `tc.checkpoint`/`attach_vjp` on audio decoder activations only; `0` uses with APA packed buffers.

8. **Grep `campaign_receipt` marker configuration** — **exit `0`**
   ```
   TMPDIR=/tmp/eng10rev1_scratch CUDA_VISIBLE_DEVICES=99 nice -n 19 timeout 60s grep -rn "campaign_receipt" .../tests .../tensor_cuda .../pytest.ini .../pyproject.toml 2>/dev/null || true
   ```
   Output summary: located `tests/conftest.py` `MARKER = "campaign_receipt"` and `PINNED_MODULE_RECEIPTS`.

9. **Verify `D_PIN_TRACE.json` commits against first-parent production merges** — **exit `0`**
   ```
   TMPDIR=/tmp/eng10rev1_scratch CUDA_VISIBLE_DEVICES=99 nice -n 19 timeout 60s python3 -B -P -c '... verify every commit in after_bp4_line_history and exact_pickaxe_changes is in git log --first-parent --merges 0e3fecfe0 via git merge-base --is-ancestor ...'
   ```
   Output:
   ```
   first-parent merges count: 44
   bad trace entries: []
   ```

10. **L58 `CUDA_VISIBLE_DEVICES` census and Python 3.12 `os.walk` directory-symlink probe** — **exit `0`**
    ```
    TMPDIR=/tmp/eng10rev1_scratch CUDA_VISIBLE_DEVICES=99 nice -n 19 timeout 60s bash -c 'cd .../tensor_fork_apa_wt_eng10; grep -rn "CUDA_VISIBLE_DEVICES" tensor_cuda/tensor_cuda tensor_cuda/tests tests > /tmp/eng10rev1_scratch/l58_census.txt; wc -l /tmp/eng10rev1_scratch/l58_census.txt; ... python3 -B -P -c "... os.walk(p) ..."'
    ```
    Output:
    ```
    61 /tmp/eng10rev1_scratch/l58_census.txt
    NO HIT IN PART D / ENG10 TEST FILES
    . dirs= ['sym_dir', 'real_dir'] names= []
    real_dir dirs= [] names= ['f.txt']
    ```

11. **Single-node CPU pytest runs (Part D pure-Python IDs + `test_eng10_verdict_import.py::test_import`)** — **exit `0`**
    ```
    TMPDIR=/tmp/eng10rev1_scratch CUDA_VISIBLE_DEVICES=99 nice -n 19 timeout 180s bash -c 'cd .../tensor_fork_apa_wt_eng10; ls -la tensor_cuda/tensor_cuda/*.so 2>/dev/null || echo "NO_IN_TREE_SO"; for node in "tests/test_bp_kernel_3.py::test_variant_a_bytes_and_default_body_unchanged" "tests/test_bp_kernel_3.py::test_native_ownership_and_mma_sites" "tests/test_bp_kernel_4.py::test_original_regions_and_backward_switch" "tests/test_bp_kernel_4.py::test_downstream_red_stops_timing" "tests/test_bp_kernel_4.py::test_receipt_adversarial_schema" "tensor_cuda/tests/test_eng10_verdict_import.py::test_import"; do python3 -B -P -m pytest -q -p no:cacheprovider --basetemp=/tmp/eng10rev1_scratch/basetemp "$node"; done'
    ```
    Output summary: `NO_IN_TREE_SO`, followed by `1 passed` on each of the `6` single test node IDs (`6/6` passed).

12. **List test files referencing `packed_append`, `eb3`, `eb4`, `_session_append`, `ApaDecodeSession`** — **exit `0`**
    ```
    TMPDIR=/tmp/eng10rev1_scratch CUDA_VISIBLE_DEVICES=99 nice -n 19 timeout 60s grep -rn --exclude-dir=__pycache__ -E "(packed_append|eb3|eb4|_session_append|ApaDecodeSession)" .../tensor_cuda/tests .../tests | cut -d: -f1 | sort -u
    ```
    Output summary: listed the `12` test files recorded in the Operand Census above.

13. **Deliverable schema, public-hygiene, and worktree write-scope verification** — **exit `0`**
    ```
    TMPDIR=/tmp/eng10rev1_scratch CUDA_VISIBLE_DEVICES=99 nice -n 19 timeout 60s python3 -B -P -c 'import json, subprocess; from pathlib import Path; root = Path("/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10"); fj = root / "artifacts/eng10_rev1/findings.json"; rp = root / "artifacts/eng10_rev1/REPORT.md"; data = json.loads(fj.read_text()); req = {"id", "severity", "file", "line", "summary", "producing_path", "evidence"}; assert isinstance(data, list) and len(data) == 3 and all(set(x) == req and isinstance(x["line"], int) for x in data); st = subprocess.check_output(["git", "-C", str(root), "status", "--porcelain", "--ignored"], text=True).splitlines(); print("findings:", len(data)); print("\n".join(st))'
    ```
    Output:
    ```
    findings: 3
    ?? artifacts/eng10_rev1/
    !! artifacts/eng10_rev1/findings.json
    !! logs/docs_streamline_rev1_r1.log
    !! logs/docs_streamline_rev2_r1.log
    !! logs/eng10_r1.log
    !! logs/eng10_rev1_r1.log
    ```

### Checks Not Run (and Why)
- **GPU lines (`G2`, `G3`, `G7`, `G8` device/append mutants, `G9`):** Not run — prohibited by the review order (`no GPU`; lead-run separately).
- **`tensor_cuda/tests/test_eng1.py::test_e6_terrain_writes_nothing` and `::test_e6_snapshot_same_size` via `pytest`:** Not run — `tensor_cuda/tests/test_eng1.py:37` imports `tensor_cuda` (`_tensor_cuda*.so`), there is no `.so` inside this read-only worktree (`NO_IN_TREE_SO`), and ENG10's compiled builds under `/tmp/eng10_run` lie outside this review seat's scope. Audited statically and via the Python 3.12 `os.walk` probe in `/tmp/eng10rev1_scratch/walk_probe`, plus `artifacts/eng10/D_GIT_EQUALITY.json`.
- **`tensor_cuda/tests/test_bwd_r1_review.py::test_host_external_write_contract` via `pytest`:** Not run for the same reason (`NO_IN_TREE_SO`); verified statically from `tensor_cuda/src/bindings.cpp:2805-2806` and `tensor_cuda/tests/test_bwd_r1_review.py:127-130`.

---

## Files Read

*(Excluded files `artifacts/eng10/REPORT.md`, `artifacts/eng10/LEDGER.md`, `CHANGELOG.md`, `logs/`, `eng10` commit messages, and L74 stand-in harnesses were **never** opened.)*

- **Rules, order, and documentation:**
  - `/mnt/Shared/HOUSE_RULES.md`
  - `AGENTS.md` (workspace rules)
  - `orders/ENG10_ENGINE_ROUND.md`
  - `docs/APA.md` (lines 100–160)
  - `docs/ENG9_S0_BACKLOG_SURVEY.md`
  - `docs/ENG9_S0_AUTOGRAD_SURVEY.md` (lines 1–734, partial)
- **ENG10 data receipts:**
  - `artifacts/eng10/A_CENSUS.json`
  - `artifacts/eng10/B_CENSUS.json`
  - `artifacts/eng10/D_PIN_TRACE.json`
  - `artifacts/eng10/D_GIT_EQUALITY.json`
  - `artifacts/eng10/EXPECTED_CHANGES.json`
  - `artifacts/eng10/G6.json`
  - `artifacts/eng10/GPU_LINES.json`
- **Product source files:**
  - `tensor_cuda/CMakeLists.txt`
  - `tensor_cuda/include/tc/core.h` (lines 1–250)
  - `tensor_cuda/src/apa_spo/eb3.cuh`
  - `tensor_cuda/src/apa_spo/eb3_tuning.cuh`
  - `tensor_cuda/src/apa_spo/eb4.cuh`
  - `tensor_cuda/src/apa_spo/eb4_tuning.cuh`
  - `tensor_cuda/src/apa_spo/eb2b.cuh`
  - `tensor_cuda/src/apa_spo/eb2b_values.cuh`
  - `tensor_cuda/src/apa_spo/launcher.cuh`
  - `tensor_cuda/src/apa_spo/merge.cuh`
  - `tensor_cuda/src/apa_spo/packed.cuh`
  - `tensor_cuda/src/apa_spo/packed_launcher.cuh`
  - `tensor_cuda/src/apa_spo/packed_prefill.cuh`
  - `tensor_cuda/src/apa_spo/spq4.cuh`
  - `tensor_cuda/src/apa_spo/spq6.cuh`
  - `tensor_cuda/src/autograd.cpp` (lines 140–310)
  - `tensor_cuda/src/bindings.cpp` (lines 95–220, 2430–2555, 2785–2830, 3000–3222)
  - `tensor_cuda/src/kernels.cu` (lines 790–925, 1080–1140, 8315–8535)
  - `tensor_cuda/tensor_cuda/__init__.py` (lines 1460–1934)
  - `tensor_cuda/tensor_cuda/apa_decode_session.py`
  - `tensor_cuda/tensor_cuda/apa_packed.py`
  - `tensor_cuda/tensor_cuda/apa_sp2.py`
- **Tests and campaign baseline artifacts:**
  - `.gitignore`
  - `tests/conftest.py`
  - `tests/test_bp_kernel_3.py`
  - `tests/test_bp_kernel_4.py`
  - `tensor_cuda/tests/test_apa_ds1_pitched.py`
  - `tensor_cuda/tests/test_apa_ds1def_host.py` (lines 1–400)
  - `tensor_cuda/tests/test_bwd_r1_review.py` (lines 110–160)
  - `tensor_cuda/tests/test_bwd_r4_checkpoint_revision.py` (lines 1–150)
  - `tensor_cuda/tests/test_eng1.py` (lines 1–60, 800–893)
  - `tensor_cuda/tests/test_eng9c_saved_revision.py` (lines 1–400)
  - `tensor_cuda/tests/test_eng10_verdict_import.py`
  - `artifacts/bp_kernel_1/registration.json` (lines 1–115)
  - `artifacts/bp_kernel_3/registration.json`
  - `artifacts/bp_kernel_3/baseline/ops.cpp` (lines 730–805, 1015–1090)
  - `artifacts/bp_kernel_4/registration.json`
  - `artifacts/bp_kernel_4/baseline/ops.cpp` (lines 730–805, 1015–1090)
- **Scripts:**
  - `scripts/bp_kernel_2.py`
  - `scripts/bp_kernel_3.py`
  - `scripts/bp_kernel_4.py`
  - `scripts/eng10_build.py`
  - `scripts/eng10_common.py`
  - `scripts/eng10_cpu.py`
  - `scripts/eng10_gpu_line.py`
  - `scripts/eng10_gpu_rows.py`
  - `scripts/eng10_gpu_step.py`
  - `scripts/eng10_gpu_verdict.py`
  - `scripts/eng10_host_proof.py`
  - `scripts/eng10_mutants.py`
  - `scripts/eng10_suite.py`
  - `scripts/eng10_verdict_fixtures.py`

---

## Prior art

This read-only review implements no product algorithm, selection rule, data structure, or optimization. The mathematical and systems properties used to audit ENG10 rely on:
- **IEEE Std 754-2008 / 754-2019** floating-point arithmetic: quiet-NaN propagation through rounded multiplication/FMA (`0 * NaN -> NaN`, `fma(NaN, 0, c) -> NaN`), unordered relational comparisons (`NaN >= x` is `false`), `NaN != 0` evaluating `true`, and `maxNum` (`fmaxf`) dropping a quiet-NaN operand in favor of a numeric/infinite operand.
- **NVIDIA PTX ISA / CUDA C++ Programming Guide**: `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`, explicit round-to-nearest-even intrinsics (`__fmul_rn`, `__fmaf_rn`, `__fdiv_rn`, `__float2bfloat16_rn`), and `prefetch.global.L2`.
- **Online normalizer and split-KV softmax merge**: Milakov & Gimelshein (2018) and FlashAttention / Flash-Decoding (Dao et al., 2022, 2023), as implemented in `eb3.cuh`, `eb4.cuh`, and `merge.cuh`.
- **Saved-tensor version counters**: PyTorch Autograd `SavedVariable` version counters (Paszke et al., 2019) and gradient checkpointing (Chen et al., 2016), as adapted to TensorCUDA's `Storage::revision` in BWD-R4 and ENG9-C.
- **Review probes** (`D_PIN_TRACE.json` git `merge-base --is-ancestor` check and Python `os.walk` symlink categorization probe): ordinary audit checks; no prior art known to me.
