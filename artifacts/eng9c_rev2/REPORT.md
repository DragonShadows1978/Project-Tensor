# ENG9C-REV2 · Narrow confirmation of ENG9C-F1

**All four REV1 findings are FIXED as ruled. No new finding at any severity in the fix diff.** The GPU value gate passes. The recorded GPU suite comparison remains **FAIL** on one inherited failure's Git diagnostic. The registered per-ID outcome criterion is met.

Scope covers the engine and test diffs from `143c34475` to `3d22ee1fe`, with the supplied GPU receipts at `258df1b54`. Evidence below distinguishes source reasoning, text probes and previously recorded runs. Source basenames refer to `tensor_cuda/src/`, the test basename to `tensor_cuda/tests/`, and receipt basenames to `artifacts/eng9c_f1/`. Test line numbers are from the specified diff only. C is the prior build, D the fix, B the separate device control.

| REV1 ID | Status | Evidence against orders/ENG9C_F1_REV1_FIXES.md:30–49 |
|---|---|---|
| ENG9CREV1-F01 | FIXED | R-C1 and R-C2. `ops.cpp:1045–1070` uses readers 0 and 1 for V and for O where read. `GCF3_CENSUS.json:2–26` and `GCF1_GCF2_GCF4.json:32–86` confirm seven variants and the retained refusal. |
| ENG9CREV1-F02 | FIXED | R-C3. `test_eng9c_saved_revision.py:217–229,317,407–418` flips the flag in both directions and asserts both results. `GCF1_GCF2_GCF4.json:88–167` records C and D. |
| ENG9CREV1-F03 | FIXED | R-C4. `autograd.cpp:217–225` reserves once at 220. R-C4 explicitly retains eager call-site construction. |
| ENG9CREV1-F04 | FIXED | R-C5. The `test_eng9c_saved_revision.py` hunk `-235,16 +266,6` removes C lines 238–247. No surviving reference found in the permitted views. |

## 1. Kernel census under R-C1

**Matches for all seven, including default a.** Entries give the original value loads in `kernels.cu` feeding each gradient, in the order **vd / out**. A dash means neither a direct nor a transitive dependency for that operand. The dV column also identifies the independent arithmetic or store. The unit of review is a gradient term, even when a fused kernel also computes terms for inactive parents.

| Variant | dQ · vd / out | dK · vd / out | dV · vd / out | Dispatch in kernels.cu | APA_READERS.json |
|---|---|---|---|---|---|
| a (default) | 3799,3822 / — | 3799,3822 / — | — / — (3828) | 3935–3946 | 21–119 |
| b | 4018,4044 / — | 4018,4044 / — | — / — (4050) | 4109 | 121–222 |
| d | 4044 / 4003 | 4044 / 4003 | — / — (4050) | 4111 | 224–331 |
| f | 4044 / 4003 | 4149 / 4003 | — / — (4174,4195) | 4223–4241 | 333–449 |
| f_pass_a | 4018,4044 / — | 4018,4149 / — | — / — (4174,4195) | 4223–4242 | 451–562 |
| g1 | 4342 / 4350 | 4315 / 4350 | — / — (4376,4385,4411) | 4443–4453 | 564–677 |
| g2 | 4342 / 4350 | 4315 / 4350 | — / — (4376,4385,4411) | 4443–4453 | 679–792 |

Source reasoning for the remaining operands and the indirect reads follows.

- All seven use qd, kd and kqd for all three terms. Selection uses Q and Kq, selected scores use K, and the resulting probability feeds dV. Kq is auxiliary. The default kernel loads these at 3775,3789,3794,3813,3818,3832. V feeds the row reduction and local dot into dscore at 3800–3804 and 3822–3823, then dQ and dK at 3833,3835. There is no O argument at 3750–3755.
- BK1 loads Q at 3987 and Kq/K at 4008,4013 (recomputed row dot only) and 4035,4040,4054. The compile-time branch at 3998 selects O at 4003 or V at 4018. The second V dot at 4044 feeds dscore and dQ/dK at 4045,4055,4058. The dV update at 4050 uses probability and upstream dO.
- BK2 disables BK1's KV writes. The query pass exports the row dot at 4026. For dK at 4175, the key pass combines it at 4173 with V from 4149 via 4172. Thus f consumes O from 4003 indirectly and f_pass_a consumes V from 4018 indirectly. The local query dot at 4044 does not cross that boundary. K, Kq and Q at 4145–4146,4162,4168,4175 feed the key pass. Only probability and dO enter the dV accumulator at 4174.
- BK3 loads Q/K/Kq at 4318,4340–4341 for query tiles and 4336,4313–4314 for key tiles. Both exact score modes at 4355–4372 separate probability from the score derivative. The V dot at 4355 and O dot at 4350 feed ds through 4352,4372, then 4374–4375,4382–4383,4399. The dV path uses prob and dos at 4376,4385. The reused scratch cannot carry dK into dV. Four warps, two 16-column fragments each, cover columns 0–127. With VD ≤ 128 at 4426 and the 128-thread launch at 4443, every dV column read at 4411 has been overwritten from accumv at 4406 between barriers at 4403,4408. This checks the census assumption at `APA_READERS.json:18`.

The live text run matched the seven `storages_read` and `declares` maps and D's `apa_declared_per_variant` maps (`GCF3_CENSUS.json:3482–3626,3809–3831`). The original census is pre-edit. Its default dispatch citation `ops.cpp:1059` at `APA_READERS.json:22` moves to 1063 in D. The kernel hash agrees with `APA_READERS.json:4–7`. Live ops and autograd hashes agree with `GCF3_CENSUS.json:368–372`. The generic closure summary combines arguments across returns. The variant-specific comparison is the one used at `scripts/eng9c_f1_census.py:201–219,338–340,460–478`. I checked dispatch and the conditional directly because that tool extracts variant names and the readers tool supplies a dispatch table (`scripts/eng9c_f1_apa_readers.py:213–235`).

## 2. Declarations and later setter calls

**Yes, within the non-default branch.** The thread-local string starts at a. The setter accepts a, b, d, f, f_pass_a, g1, g2 (`ops.cpp:26–32`). Explicit backward also accepts c at 1490, but the training setter rejects it. At 1045–1049 the local string is copied into the closure by value. The same local selects the list at 1055. A later same-thread setter replaces thread-local state only. Another thread has its own instance. Neither can change the captured value, even if backward runs elsewhere. The launcher uses its argument at 1510–1516. The a closure directly calls the default at 1061–1064.

Only b and f_pass_a in that branch disable the O dot (`kernels.cu:4097–4111,4219–4242`). Validating metadata or passing an O pointer at `ops.cpp:1499–1508`, `kernels.cu:4106,4228` reads no O elements. At `ops.cpp:1055–1059,1069–1070`, qd, kd, kqd retain {0,1,2}, vd has {0,1}, and only d, f, g1, g2 save O with {0,1}. Parents are q,k,v. Forward filters against their active mask at `autograd.cpp:217–225`. Backward compares recorded revisions at 165–172,362 before the closure at 366/368. Inactive terms cannot accumulate via 76–79,120–121,324.

## 3. Test diff under R-C2, R-C3 and R-C5

- **R-C2 implemented.** `test_eng9c_saved_revision.py:99–109,148` selects f with q,k,v active. The diff changes no existing assertion. Lines 318–331,421–436 add completion controls for a, b, f_pass_a and refusal cases. `GCF1_GCF2_GCF4.json:3344–3379` records the original output row raising the exact expected RuntimeError with prior handles intact.
- **R-C3 implemented.** At 217–229,317,407–418 the product precedes the flag flip, then b is scaled. Both the changed flag and revision are asserted. Active then frozen requires RuntimeError and exact text `mul backward: saved tensor input 1 was modified in place after the forward (revision 0, now 1)` for the recorded revisions, with neither gradient. Frozen then active completes with a.grad None and b.grad defined. C and D agree (`GCF1_GCF2_GCF4.json:99–167`).
- **R-C5 implemented.** The only diff hit for `dlpack_alias` is the removed C line 238, in the hunk starting at 235. This is the actual diff location for the handler described at `artifacts/eng9c_rev1/findings.json:30–36`. No matches in permitted test grep or the collected row records. The diff-only rule and support exclusion preclude an independent grep of unchanged lines there. REV1's row inventory, unchanged existing lists, and D's shipped rows at `GCF1_GCF2_GCF4.json:169–179` support the unreferenced classification.

CPU receipts show that C reproduced the original P1 and P2 refusals (`GCF0.json:172–199,213–225,402–409`). D recorded 14 completed and 24 refused new APA rows. All show the requested variant and a changed revision, and all refusals match expected text. The same rows on C failed in exactly 13 expected cases (`GCF1_GCF2_GCF4.json:11–86,180–210,327–364,790–830`). These CPU rows establish checks and gradient handles. Value evidence comes from the device receipts.

## 4. Reserve under R-C4

**Yes.** The only `from_op` edit is `v->saved.reserve(saved.size())` at `autograd.cpp:220`, inside the existing req branch. It reserves capacity for the upper bound, even when some slots are filtered out. It inserts no entries. Lines 221–225 still scan in input order, intersect masks, sample the revision and move each retained slot once. First-failure order among retained slots is preserved. R-C4 at order lines 45–48 leaves call-site construction in place. No speed claim.

## 5. Device check and suite classification

**gf1_values PASS for the registered cells.** I checked the D rows, including the gated flags, gradient keys, nonempty comparable arrays, varying classifications, mismatch counts, repeated no-write controls and paired hashes. The write was scaling by 2. The shapes were (B,H,L,S,D) = (1,2,1,6,16) and (1,2,6,6,16). See `GPU_LINES.json:13–18`, `gpu/gf1_values/RESULT.json:7–31`, `GPU_VERDICT.json:2–7`.

| Gated D case | One query per head | Six queries per head | Cells | Compared terms |
|---|---|---|---:|---|
| v only, write v | a,b,d,f,f_pass_a,g1,g2 | f,f_pass_a,g1,g2 | 18 | dV |
| q,k,v active, write out | a,b,f_pass_a | f_pass_a | 8 | dQ,dK,dV |

All variants use FP32 and BF16 cells except g1/g2, which use BF16 only. In `gpu/gf1_values/RESULT.json`, the one-query V rows start at 33,181,329,477,625,669,713,757,801,949,1097,1141 and O rows at 77,225,373,521,845,993. Six-query gated V rows start at 1865,1909,1953,2101,2249,2293 and O rows at 1997,2145. All 26 completed. Both comparison types have **0 mismatches across 42 arrays and 7,104 elements each**. The 60 B controls at 2340–8547 have changed-term sets matching the census, including dQ/dK sensitivity to V on all variants and to O only on d,f,g1,g2 (`GPU_VERDICT.json:7–645`). The files report gradient classifications. I could not independently inspect the pre-use operand checks or raw values under the read restrictions.

**Boundary.** The ten six-query a,b,d cases are recorded only, as specified at `GPU_LINES.json:18`. They show 52 element mismatches for write versus no write and 91 for no write versus no write across 18 arrays per comparison (`gpu/gf1_values/RESULT.json:1185–1864`, `GPU_VERDICT.json:646–685`). For example, a/FP32 dV has 10 in each at 1196,1213. This is consistent with competing atomic additions at `kernels.cu:3828,3835,4050,4058`. These cases do not establish bitwise equality or isolate a write effect.

**gpu_D remains FAIL.** I agree with the classification at `GPU_LEAD_NOTE.md:7–23`. The order at `orders/ENG9C_F1_REV1_FIXES.md:89` requires zero unexpected per-ID outcomes. `GPU_COMPARE.json:5–29,271–292` has 7,270 → 7,310 IDs, 5,932 passed and 113 failed on both, 40 registered additions all skipped, 0 unexpected and 0 mismatches among 45 registered outcomes. Both report a collection error for `tensor_cuda/tests/test_selector_accuracy.py`. The stronger message comparison fails once (`GPU_VERDICT.json:6881–6887`). Both sides of `tensor_cuda/tests/test_eng1.py::test_e6_terrain_writes_nothing` fail the same `_git_root` assertion at `test_eng1.py:840`, exit 128. The diagnostics in `GPU_COMPARE.json:280–282` are

```text
fatal: not a git repository (or any of the parent directories): .git
```

and

```text
fatal: not a git repository (or any parent up to mount point /mnt/ForgeRealm)
Stopping at filesystem boundary (GIT_DISCOVERY_ACROSS_FILESYSTEM not set).
```

The diagnostic and the clipped path prefix differ. The failure is repository discovery in the suite export. The lead's filesystem explanation fits the evidence. I did not inspect external mounts. All five `gpu/gpu_D_0[1-5]/RESULT.json:5–8` report runner exit 0 and no timeout. Those exits do not supersede the comparison.

The two CPU comparisons also have 40 additions, all passed, 45 registered outcomes checked and zero unexpected or message differences (`EXPECTED_CHANGES.json:6–49,191–224`, `GCF5_COMPARE_cpu99.json:5–28,271–286`, `GCF5_COMPARE_cpuempty.json:5–28,271–286`). They retain 2,451 and 2,247 failures respectively on each side, plus the same collection error. Shipped-row parity passes (`GCF4_SHIPPED.json:2–3,137–155`). The GPU row gate passes with 36 required IDs (`gpu/gf4_D/RESULT.json:7–10`, `GPU_VERDICT.json:687–701`). Consumer D versus B reports zero mismatches for 275 Voice and 338 GRAPA arrays (`gpu/gf8_voice/RESULT.json:144–149`, `gpu/gf8_grapa/RESULT.json:128–133`, `GPU_VERDICT.json:702–708,3477–3483`).

## 6. New defects

**None found in the diff.** I found no reachable missed refusal, new false refusal or changed no-write gradient behavior. For every nonempty forward parent subset, a Q or K bit retains V and any read O. V alone retains Q,K,Kq. A shared storage still checked through one of those three slots cannot escape by also being V. A later flag change cannot add a forward-inactive edge. Without a write the retained revision checks agree and neither backward body changes (`ops.cpp:1044–1070`, `autograd.cpp:120–121,165–172,206–226,324,358–369`). The reserve can allocate unused capacity. No new allocation or speed guarantee is inferred. Other calls were considered only through `GCF3_CENSUS.json:21–26,39–43`. This review excludes broader engine correctness and promotion.

## Operand census

Permitted grep and diff evidence, grouped by target. Script paths below are relative to `scripts/`.

- **apa_selective_train** — `tensor_cuda/tensor_cuda/__init__.py:1602`, `tensor_cuda/src/bindings.cpp:2399`, `tensor_cuda/tests/test_apa_value_dim.py:58`, test diff `test_eng9c_saved_revision.py:108` (builder used at 148,233), `apa_mf2_2_probe/gpu_probe.py:393`, backup `apa_mf2_2_probe/gpu_probe.py.orig:350`, `apa_mf2_2b_probe/gpu_probe.py:393`, `apa_om135_core.py:608`, catalogue calls `eng5s_catalogue.py:286`, `eng8h_catalogue_eng5.py:283`, and `eng8hf2_gpu_step.py:93`, `eng8hf3_gpu_step.py:93`, `eng8hf3_h2_gpu_step.py:93`.
- **bp_kernel_2_set_variant** — binding `tensor_cuda/src/bindings.cpp:2726`, test diff `test_eng9c_saved_revision.py:101`, `bp_census_2.py:121,152`, `bp_census_3.py:146,177`, `bp_census_4.py:144,181`.
- **apa_selective_bwd_variant** — `tensor_cuda/src/ops.cpp:1049`, direct binding `tensor_cuda/src/bindings.cpp:2646`, `tensor_cuda/tests/test_eng8a_stand_in.py:81`, `bp_kernel_1.py:229`, catalogue calls `eng5s_catalogue.py:361`, `eng8h_catalogue_eng5.py:358`, `eng8hf2_rows.py:399,465`, generated calls `eng8hf3_census.py:93,147`. Direct calls bypass the changed training closure.

The test diff supplements grep via `OPERAND_CENSUS.json:11–51`. External consumer evidence is receipt-only (`OPERAND_CENSUS.json:437–451`, `orders/ENG9C_F1_REV1_FIXES.md:235–237`, GRAPA `grapa/attention.py:71`). The in-tree census is limited to permitted text matches. It excludes barred scripts and test support, and cannot enumerate dynamic calls with no matching literal.

## Probe record

All shell invocations used `TMPDIR=/tmp/eng9crev2_scratch/ timeout 120s nice -n 19 bash -o pipefail -c '…'`. The following are the two command bodies, each with exit **0**, after creating the target, scratch scripts and tree/src directories. Both tool copies and both baseline sources passed cmp. Only the readers entry point ran.

```bash
set -e
cp scripts/eng9c_f1_{apa_readers,census}.py "$TMPDIR/scripts/"
cp tensor_cuda/src/{kernels.cu,ops.cpp} "$TMPDIR/tree/src/"
for f in scripts/eng9c_f1_{apa_readers,census}.py; do cmp "$f" "$TMPDIR/$f"; done
for f in src/{kernels.cu,ops.cpp}; do cmp "tensor_cuda/$f" "$TMPDIR/tree/$f"; done
cd "$TMPDIR"
python3 -B scripts/eng9c_f1_apa_readers.py tree live.json
```

```bash
set -e
cd "$TMPDIR"
mkdir -p edited/src
cp tree/src/ops.cpp edited/src/
sed '4174s/$/ av[0]+=rowdot[row];/' tree/src/kernels.cu > edited/src/kernels.cu
python3 -B scripts/eng9c_f1_apa_readers.py edited edited.json
```

The live run found no dV read of vd or out and detected all four built-in edits. In the edited scratch tree only, the extra contribution from rowdot made dV depend on out at 4003 for f and vd at 4018 for f_pass_a (`edited.json:397–405,522–530,897–900`). This is a sensitivity check. The tool's PASS reflects its internal plants (`scripts/eng9c_f1_apa_readers.py:280–305`). I compared the actual dependency fields separately. The tool hardcodes a pre-edit label at 288 even for these scratch runs. The live copy is D as shown by its source hashes.

Read-only diffs and caller grep exited 0. The first grep with positive script globs selected only those scripts. I repeated it with explicit operands and checked the result with ignore rules disabled for source files, yielding the same 91 lines on both corrected passes. Test grep exited 1 (zero hits). Diff grep exited 0 (one deleted hit). The receipt grep for the handler exited 1 (zero hits).

```bash
git --no-optional-locks -C "$PWD" diff 143c34475 3d22ee1fe -- tensor_cuda/src tensor_cuda/include
git --no-optional-locks -C "$PWD" diff 143c34475 3d22ee1fe -- tensor_cuda/tests/test_eng9c_saved_revision.py
rg -n --hidden --no-ignore -g '!**/build*/**' -g '!**/__pycache__/**' -g '!**/.git/**' -g '!**/.pytest_cache/**' --no-heading --sort path -g '!**/logs/**' -g '!**/LEDGER*' -g '!**/CHANGELOG.md' -g '!tensor_cuda/tests/support/**' -g '!tensor_cuda/tests/test_eng9c_saved_revision.py' -g '!scripts/eng9c_*.py' 'apa_selective_train|bp_kernel_2_set_variant|apa_selective_bwd_variant' tensor_cuda scripts scripts/eng9c_f1_{apa_readers,census,callers}.py
rg -n --hidden --no-ignore -g '!**/logs/**' -g '!**/LEDGER*' -g '!**/CHANGELOG.md' -g '!tensor_cuda/tests/support/**' -g '!tensor_cuda/tests/test_eng9c_saved_revision.py' 'dlpack_alias' tensor_cuda/tests
git --no-optional-locks -C "$PWD" diff 143c34475 3d22ee1fe -- tensor_cuda/tests/test_eng9c_saved_revision.py | rg -n 'dlpack_alias'
rg -n 'dlpack_alias' artifacts/eng9c_f1/{GCF1_GCF2_GCF4,EXPECTED_CHANGES,GCF4_SHIPPED}.json
```

No engine import, tests, build, GPU work, standalone GCF3 entry point or forbidden reads. The order limits execution to CPU text probes. Both report files are under `artifacts/eng9c_rev2/`. Scratch retained for disposal under `/tmp/eng9crev2_scratch/` comprises `scripts/eng9c_f1_{apa_readers,census}.py`, `{tree,edited}/src/{kernels.cu,ops.cpp}`, `live.json` and `edited.json`. Nothing deleted or moved.

## Files read

- `/mnt/ForgeRealm/HOUSE_RULES.md`, `orders/ENG9C_F1_REV1_FIXES.md`, `artifacts/eng9c_rev1/findings.json`.
- Engine sections in `tensor_cuda/src/{ops.cpp,autograd.cpp,kernels.cu}`, engine diff under `tensor_cuda/{src,include}`, diff only for `tensor_cuda/tests/test_eng9c_saved_revision.py`.
- `scripts/eng9c_f1_apa_readers.py`, `scripts/eng9c_f1_census.py`, their scratch copies, scratch sources and results above.
- Under `artifacts/eng9c_f1/` read `APA_READERS.json`, `GCF3_CENSUS.json`, `GCF0.json`, `GCF1_GCF2_GCF4.json`, `GCF4_SHIPPED.json`, `EXPECTED_CHANGES.json`, `GCF5_COMPARE_cpu99.json`, `GCF5_COMPARE_cpuempty.json`, `OPERAND_CENSUS.json`, `GPU_LINES.json`, `GPU_VERDICT.json`, `GPU_COMPARE.json`, `GPU_LEAD_NOTE.md`, and `gpu/{gf1_values,gf4_D,gf8_grapa,gf8_voice,gpu_D_01,gpu_D_02,gpu_D_03,gpu_D_04,gpu_D_05}/RESULT.json`.

### Grep hits including declarations, diagnostics and non-call references

- `tensor_cuda/include/tc/ops.h:106`
- `tensor_cuda/src/bindings.cpp:60,66,2397,2399,2643,2646,2726`
- `tensor_cuda/src/kernels.cu:3865,3866,3875`
- `tensor_cuda/src/ops.cpp:27,33,1024,1047,1049,1061,1479,1486`
- `tensor_cuda/tensor_cuda/__init__.py:1583,1598,1602`
- `tensor_cuda/tests/test_apa_value_dim.py:58`
- `tensor_cuda/tests/test_eng8a_stand_in.py:81`
- `scripts/apa_ds1def_probe.py:42`
- `scripts/apa_mf2_2_probe/gpu_probe.py:393`
- `scripts/apa_mf2_2_probe/gpu_probe.py.orig:350`
- `scripts/apa_mf2_2b_probe/gpu_probe.py:393`
- `scripts/apa_mf2_grapa.py:14`
- `scripts/apa_om135_core.py:539,608`
- `scripts/bp_census_2.py:121,152`
- `scripts/bp_census_3.py:146,177`
- `scripts/bp_census_4.py:144,181`
- `scripts/bp_kernel_1.py:229`
- `scripts/eng3_census.py:43`
- `scripts/eng5s_catalogue.py:114,285,286,360,361,482`
- `scripts/eng6_census.py:59,61`
- `scripts/eng6_narrow_census.py:54`
- `scripts/eng6_narrow_census_f3.py:87,149`
- `scripts/eng7_census.py:13`
- `scripts/eng8h_catalogue_eng5.py:111,282,283,357,358,479`
- `scripts/eng8hf1_census.py:107`
- `scripts/eng8hf2_census.py:133,135,136,137,138,139,140,142`
- `scripts/eng8hf2_gates.py:78`
- `scripts/eng8hf2_gpu_step.py:13,93,97`
- `scripts/eng8hf2_rows.py:399,465`
- `scripts/eng8hf3_census.py:89,93,143,147`
- `scripts/eng8hf3_gpu_step.py:13,93,97`
- `scripts/eng8hf3_h2_gpu_step.py:13,93,97`
- `scripts/eng9c_f1_apa_readers.py:215`
- `scripts/eng9c_f1_census.py:338,448,460,461`
- `scripts/eng9c_f1_callers.py:1,9,45,48`

## Prior art

This review introduces no new algorithm or optimization. FlashAttention (2022) supplies the standard dV and row-dot identities cited in `ops.cpp:1054`, `kernels.cu:3999–4001`. PyTorch autograd (2019) supplies the version and saved-reader precedent cited in `autograd.cpp:161–164,214–216`. The existing readers tool cites information-flow certification (1977) and reaching definitions (1986) at `scripts/eng9c_f1_apa_readers.py:2–4`. The extra scratch edit checks the tool's cross-kernel propagation. External references unverified — lead to check “FlashAttention 2022 backward dV”, “PyTorch SavedVariable should_compute_output”, “information flow certification 1977” and “reaching definitions 1986”.
