## DS1PORT-T1 round 3 report (Claude Opus 5.5 Agent seat)

**My part of the round passes: the R3.1 change is made, and G1, G2 and G5 pass on the changed file.** G4's six lines are re-staged. Each dry-runs to exit 78 and passes its host proofs. The call-order record shows that the module-level skip is the only thing between collection and the first EB3 call. G3 stands, because the R9 file is unchanged.

The round is accepted only when the lead's GPU lines give their registered outcomes.

I found two things in `ds1t1_gpu.py` and left both unchanged, because the order allows only the pin to move (details under Findings):
- **Output folder:** the re-staged lines still write to `artifacts/ds1t1/r2/gpu/`.
- **CUDA_VISIBLE_DEVICES:** the script accepts an unset value. It does not refuse an empty one at step time; the judges refuse that outcome instead.

- **Seat:** start 18:43:59Z, end 19:04:12Z. HEAD `70579304741ce482f73f51ea82937dfa01d89f5e`.
- **Writes:** only the test file, `artifacts/ds1t1/r3/` and `/tmp/ds1t1r3_*`.
- **None of:** git writes, deletes outside /tmp, GPU use or subagents. Every run had `CUDA_VISIBLE_DEVICES=` (empty).

### Test files sha256
| file | start | end |
|---|---|---|
| tensor_cuda/tests/test_apa_ds1_pitched.py | 56fa7a0abb78185b75ad95b30091f60ab2eda4c41fc6d15bd0840128c2c5e508 | 68c76a05a2fdbc28b21867bc0b9b8849e1b094940e18061353e31ba2e00d408e |
| tensor_cuda/tests/test_apa_p1f1_cpu.py | cf8fce1209602d2ce68b0f8ed8f16be4d131fdf4edf7741693e932ed99e592ad | cf8fce1209602d2ce68b0f8ed8f16be4d131fdf4edf7741693e932ed99e592ad |

- **Receipts:** `r3/START.log` and `r3/END_TEST_SHA256.txt`.
- **At end:** `git diff --stat HEAD` shows one file, `test_apa_ds1_pitched.py | 5 +++++`.
- **Round 1 and round 2 receipts:** all 158 files have the same sha256 as at start.
- **`artifacts/ds1t1/r2/gpu`:** does not exist, so nothing was created there.

### R3.1: the diff (`r3/TESTS.diff`, sha256 a01eb665…)
```diff
@@ -11,6 +11,11 @@ if not torch.cuda.is_available():
     pytest.skip("CUDA device required", allow_module_level=True)
 
 
+@pytest.fixture(autouse=True)
+def experimental_entries(monkeypatch):
+    monkeypatch.setenv("TC_APA_SP", "1")
+
+
 def cuda(array, dtype="bfloat16"):
```
Nothing else in the file changed.

**Operand census (from the source):**
- **EB3:** `eb3.cuh:926` (`apa_eb3_run`). The pitched entry `apa_eb3_run_pitched` (`:1154`) calls `apa_eb3_run`, so it reads the same flag.
- **EB4:** `eb4.cuh:691` (`apa_eb4_run`). `apa_eb4_run_pitched` (`:861`) calls it in the same way.
- **EB2b:** `eb2b.cuh:154` sits in `apa_eb2b_run`. The file calls only `apa_eb2b_quantize` (`:125`), which does not read the flag.
- **Workspace and append calls:** `ApaSpq1Workspace`, `append_pitched` and `_spo2.packed_append_pitched` read no `TC_APA_SP`.
- **Modules:** all six pinned modules contain the refusal string (`strings` count 1 each).

**Extra host proof that the flag reaches the engine** (scratch only; `r3/flag_reach.sh`, `FLAG_REACH_*`):
- **Setup:** copies of HEAD's file and the r3 file, each with only the CUDA module skip removed and one probe test added. CPU bf16 operands, the after packed module, CUDA hidden, and `TC_APA_SP` unset outside.
- **HEAD copy:** `TC_APA_SP` is `null` inside the test. All four entries (`apa_eb3`, `apa_eb3_pitched`, `apa_eb4`, `apa_eb4_pitched`) raise `apa_sp: experimental entry requires TC_APA_SP=1 (default OFF)`.
- **r3 copy:** `TC_APA_SP` is `"1"` inside the test. All four pass the flag check and stop at the next host check, `apa_eb3: inputs must share one CUDA device` (and the `apa_eb4:` form).
- **Result:** both exits 0. Verdict: `FLAG REACH PASS`.

### G1: both builds — PASS
- **Export:** `/tmp/ds1t1r3_after`, a direct child of /tmp, following round 2's slip 1.
  - It is a git archive of HEAD, with both test files laid over it and the four "after" products copied in (sha256 checked).
  - Source tar sha256: a7bd3a55a87b5f5a14ecfa60a6cc2ebe07f1cd433d80e75fe9a7ed04389473f1. Receipts: `r3/EXPORT.log` and `EXPORT_AFTER.json`.
- **Scope:** each arm ran in `systemd-run --user --scope --quiet -p MemoryMax=12G -p OOMPolicy=continue -p CPUWeight=50 --unit=ds1t1r3-<arm>`, after a MemAvailable check of at least 12 GB (`*.floor`, e.g. 31,538,824 KiB).
- **Commands:** in `r3/G1_*.command`. Each is round 1's command with r3 paths.

| arm | exit | summary (verbatim) | check_g1 |
|---|---|---|---|
| G1_PACKED | 1 | `2140 failed, 3233 passed, 587 skipped, 2 warnings, 1 error in 379.82s (0:06:19)` | `G1_PACKED PASS` (exit 0) |
| G1_NONPACKED | 1 | `2140 failed, 3233 passed, 587 skipped, 2 warnings, 1 error in 300.35s (0:05:00)` | `G1_NONPACKED PASS` (exit 0) |

- **Both R9 tests** pass in setup, call and teardown on both builds.
- **The new file skips at module level:** `Skipped: CUDA device required` on the packed build, and `Skipped: packed TensorCUDA build required` on the non-packed build.
- **Against round 1:** per-ID phase outcomes, the 5,959 collected IDs and the collection outcomes are identical to round 1's G1 arms, with 0 differences.

### G2: merged-tree CPU comparison — PASS
**Arms.** Round 2's commands, re-run on the r3 export:

| arm | exit | summary (verbatim) |
|---|---|---|
| G2_DEFAULT (`--collect`) | 1 | `6782 tests collected, 93 errors in 13.28s` |
| G2_LAB (round 2's 14 lab targets, identical) | 0 | `51 tests collected in 1.57s` |
| G2_CPU (`tensor_cuda/tests tc_signal/tests`) | 1 | `2140 failed, 3357 passed, 865 skipped, 2 warnings, 1 error in 278.40s (0:04:38)` |

**Comparison.**
- **Command** (`r3/G2_COMPARE.command`): identical to round 2's apart from the round paths, against `artifacts/ds1merge/r2/CPU_BEFORE.json` and `DEFAULT_BEFORE.json`.
- **Comparator:** exit 1. Raw verdict, verbatim: `{"passed": false, "unexpected": 0, "missing_lab_ids": 0, "retired_present": 0, "default_lab_ids": 0, "missing_default": 0, "missing_evidence": 0, "rewrite_failures": 0, "rewrites_not_collected": 0, "collection_changes": 1, "excused_product_skips": 0, "counts": {"before_ids": 6348, "after_ids": 6348, "compared_phases": 18745}, …}`.
- **Registered rule** (`r3/check_g2.py`, which is round 2's with r3 paths) → `G2_VERDICT.txt`, exit 0: `G2 PASS under the registered DS1PORT-T1 pass rule`.
  - The only non-empty list is `collection_changes=['tensor_cuda/tests/test_apa_ds1_pitched.py']`.
  - That file skips at module level with `CUDA device required` in both after arms.
  - The R9 rows equal the before arm's.

### G5: test reads under strace — PASS
- **Command** (`r3/G5_STRACE.command`, run by `g5_strace.sh`): strace 6.8 (`-f -qq -e trace=openat,open,openat2,execve`) over `tv1r2_suite.py`, from `/tmp/ds1t1r3_after`. Exit 0.
- **pytest, verbatim:** `2 passed, 1 skipped in 2.75s`. The new file skips at module level with `Skipped: CUDA device required`.
- **Classifier** (`g5_classify.py` → `G5_VERDICT.json`, exit 0): `"passed": true, "flagged": {}`.
- **Counts:**
  - 12 tracked files and 6 tracked directories;
  - 2 laid-over test files (both test files);
  - 2 declared products (packed and non-packed .so);
  - 1 export identity file;
  - 3 pytest scratch paths;
  - 1,919 system or Python runtime paths.
- **Failed probes, listed and not reads:** 124 failed probes by torch for CUDA libraries (64 `nvidia/*/lib` and 60 `<lib>/lib` under each sys.path entry), 11 bytecode probes and 4 home-directory probes.
- **Zero** untracked, live-worktree or unclassified reads.

### G4: re-staged lines (not run)
**Script.** `artifacts/ds1t1/r3/ds1t1_gpu.py`, sha256 f500e0ada64ad8bffcbc06b04df2257e431a71f21b0b71d15c1e5caed6ff489e. Round 2's was bb87bed6…. The diff against round 2 (`r3/GPU_SCRIPT.diff`) is this, and only this:
```diff
-TEST_SHA256 = "56fa7a0abb78185b75ad95b30091f60ab2eda4c41fc6d15bd0840128c2c5e508"
+TEST_SHA256 = "68c76a05a2fdbc28b21867bc0b9b8849e1b094940e18061353e31ba2e00d408e"
```

**Lines.** The registry is `r3/GPU_LINES.json` and `GPU_LINES.tsv`. Run each from the worktree root. The judges are unchanged: `python3 -B -P artifacts/ds1t1/r3/ds1t1_gpu.py judge <id>`.

| line | command | dry-run exit | module sha256 (pin = record) | host step exit |
|---|---|---|---|---|
| ds1t1-after | `forge-gpu-run --min 480 --max 540 --label ds1t1-after -- timeout 460s python3 -B -P artifacts/ds1t1/r3/ds1t1_gpu.py step after` | 78 | 4766cc2e… (build-ds1merge/products/packed) | 5 |
| ds1t1-md1 | same, `--label ds1t1-md1 … step md1` | 78 | 09f8064d… | 5 |
| ds1t1-md2 | … md2 | 78 | 73701b60… | 5 |
| ds1t1-md3 | … md3 | 78 | 94bb5ede… | 5 |
| ds1t1-md4 | … md4 | 78 | 55a37f1d… | 5 |
| ds1t1-md5 | … md5 | 78 | 3b3f090e… | 5 |

- **Dry runs:** `CUDA_VISIBLE_DEVICES= FORGE_GPU_DRY_RUN=1 FORGE_GPU_RUN_LOG=/tmp/ds1t1r3_scratch/forge.log`. Each logs `forge-gpu-run: DRY RUN {… "argv": [… "artifacts/ds1t1/r3/ds1t1_gpu.py", "step", "<id>"], "would_start": true}`. Logs are in `r3/dryrun/`.

**Host proofs** (CUDA hidden; only `forge-gpu-lease-check` stood in, via PATH; output to `/tmp/ds1t1r3_scratch/host`; receipts in `r3/host/`):
- **All six lines:** the lease check runs first (`lease_rc` 0) and the pins pass (`PINS.tsv` all 0, test pin 68c76a05…). pytest is reached, and `engine` equals the pinned module path.
  - The collection outcome is `('tensor_cuda/tests/test_apa_ds1_pitched.py', 'skipped', 'Skipped: CUDA device required')`, with 0 IDs collected and exit 5.
  - So `tc._spo2` is present on all six builds, and the CUDA skip is the one that fires.
- **No lease:** exit 1, `refused: forge-gpu-lease-check --require-held rc=3 forge-gpu-lease-check: FORGE_GPU_LEASE is not set`, and no folder was created.
- **Existing folder:** exit 1, `FileExistsError: [Errno 17] File exists: '/tmp/ds1t1r3_scratch/host/ds1t1-after'`.
- **Round 2's script is now dead:** it refuses, exit 1, with `refused: pins differ {'test': ('68c76a05…', '56fa7a0a…')}`.
- **Judges on the host outputs:** all six refuse (exit 1).
- **Judge self-test** (`r3/judge_selftest.sh`, `host/JUDGE_SELFTEST.tsv`): records taken from a real pytest report and put onto the six IDs (exit 0 means the registered outcome).

  | case | after | md1 | md2 | md3 | md4 | md5 |
  |---|---|---|---|---|---|---|
  | all pass | 0 | 1 | 1 | 1 | 1 | 1 |
  | "EB4 row bits differ" AssertionError | 1 | 0 | 0 | 0 | 0 | 1 |
  | "append codes differ" AssertionError | 1 | 1 | 1 | 1 | 1 | 0 |
  | flag refusal (RuntimeError) | 1 | 1 | 1 | 1 | 1 | 1 |

  So a flag refusal is never counted as a kill (L41).

**Reasoning, from DS1's mutant records:**
- MD1–MD4 change only `eb4.cuh`. Under round 2's file, their EB4 asserts came after the flag-gated EB3 call, so the flag refusal would have stopped them before any EB4 identity assert.
- MD5 changes `packed.cuh`, the pitched pack. Its kill asserts (the append asserts) come before any EB3 call, so it was not blocked even before this change.

### Call-order record (`r3/CALL_ORDER.json`, produced by `r3/call_order.py` from the AST)
**Module level, in order:**
1. `import numpy`, `pytest` and `torch` (l.1-3), then `import tensor_cuda as tc` (l.5).
2. `if tc._spo2 is None: pytest.skip(..., allow_module_level=True)` (l.8-9).
3. `if not torch.cuda.is_available(): pytest.skip("CUDA device required", ...)` (l.10-11).
4. The definitions: the autouse fixture `experimental_entries` (l.15, body `monkeypatch.setenv('TC_APA_SP', '1')`), `cuda` (l.19), `pad_rows` (l.23) and the two tests (l.41, l.81).

There are only two gates (module_level_gates = l.8 and l.10).
- No test has a skip, skipif or xfail decorator.
- No skip, xfail, return or raise sits before the first engine entry.
- No conftest.py is an ancestor of `tensor_cuda/tests`, and pyproject.toml has no pytest section.
- With CUDA hidden, the host proofs show that l.8 does not fire on any of the six modules and l.10 does. So l.10 is the only gate between collection and the bodies.

**`test_pitched_matches_compact`.** Setup runs the fixture (`TC_APA_SP=1`). The calls, in order:
1. `np.random.default_rng`, then `cuda(q)`, `kc`, `vc`, `kp`, `vp`, `seed` and `rows`;
2. `tc.ApaSpq1Workspace` ×2 (l.55-56);
3. `pitched.append_pitched` (l.58), then the four append asserts (l.60-63);
4. `tc.apa_eb2b_quantize` (l.65) and `pad_rows` ×2;
5. **first EB entry: `tc.apa_eb3` (l.69)**, which reads the flag at `eb3.cuh:926`;
6. then `apa_eb3_pitched`, `apa_eb4` and `apa_eb4_pitched` in each carry loop.

**`test_pitched_append_refusal_preserves_buffers`.** It calls `cuda` ×3, `tc.ApaSpq1Workspace` (l.86), and `_spo2.packed_append_pitched` under `pytest.raises` (l.95/99/103). It makes no EB3 or EB4 call, so no flag reader is reached. The fixture still applies, which is harmless.

### Findings (reported, not changed)
1. **CUDA_VISIBLE_DEVICES in `ds1t1_gpu.py`.**
   - **What the script does:** `step` never tests the variable. It records `os.environ.get("CUDA_VISIBLE_DEVICES")` in `step.json` (`None` when unset) and passes the environment through unchanged to the pytest child.
   - **`forge-gpu-run`:** it copies `os.environ` and adds only `FORGE_GPU_LEASE` and `FORGE_GPU_LEASE_MODE` (`lease_env`, lines 201-214). `forge-gpu-lease-check` does not read the variable either.
   - **Unset:** accepted, so the lead's planned run works.
   - **Empty:** not refused at step time. The file would then skip at module level (pytest exit 5), and every judge refuses that outcome; the host-output judges show exactly this. So an empty value cannot produce a false pass, but the step itself does not refuse it.
2. **Output folder unchanged.** The default output root is still `ROOT/artifacts/ds1t1/r2/gpu` (or `DS1T1R2_GPU_OUT`; see `host/OUT_DIR_DEFAULT.txt`). So the r3 lines write to and judge from `artifacts/ds1t1/r2/gpu/ds1t1-<id>/`. That folder does not exist yet, so the r3 lines do not collide with anything.
   - **Risk:** if anyone runs a round 2 line first, it creates its folder before the pin check and then refuses. The r3 line for that id would then hit FileExistsError.
3. **Known nit, carried over:** the `pins` action still prints the module sha256 under the `module` key. It is not on the line's path.

### Changed files
- `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1merge/tensor_cuda/tests/test_apa_ds1_pitched.py` (R3.1 only).
- New, under `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1merge/artifacts/ds1t1/r3/`:
  - records: `START.log`, `END_TEST_SHA256.txt`, `LEDGER.md`, `TESTS.diff`, `EXPORT.log`, `EXPORT_AFTER.json`;
  - suite scripts: `prepare_export.sh`, `run_cpu.sh`;
  - G1: `check_g1.py`, `G1_*`;
  - G2: `G2_*`, `check_g2.py`;
  - G5: `g5_strace.sh`, `g5_classify.py`, `G5_*`;
  - flag-reach proof: `flag_reach.sh`, `FLAG_REACH*`;
  - call order: `call_order.py`, `CALL_ORDER.json`;
  - G4: `ds1t1_gpu.py`, `GPU_SCRIPT.diff`, `GPU_LINES.json`, `GPU_LINES.tsv`, `dryrun/`, `host/`, `host_proofs.sh`, `judge_selftest.sh`.
- **Scratch left** (exempt from the no-delete rule): `/tmp/ds1t1r3_scratch/`, `/tmp/ds1t1r3_after/` and `/tmp/ds1t1r3_after.export.json`.
- **Git-ignored receipts:** the `*.json` receipts in r3 need force-adding after screening (L21).

### Changelog line for `tensor_cuda/CHANGELOG.md`
`2026-12-05 DS1PORT-T1 r3 (Claude Opus 5.5): tests only. test_apa_ds1_pitched.py sets TC_APA_SP=1 for each test through an autouse monkeypatch fixture, as test_apa_sp3.py and test_apa_pf2_nonfinite.py do. Requirement: the engine refuses EB3/EB4 without the flag (eb3.cuh:926, eb4.cuh:691), which REV2's witness w1 hit on the GPU; without it the pass line fails and the MD1-MD4 lines fail on the refusal instead of an identity assertion. Commit: <lead>.`

### Prior art
- **R3.1:** pytest's `monkeypatch` fixture with `autouse=True` (pytest documentation, "How to monkeypatch/mock modules and environments"). The project precedent is `tensor_cuda/tests/test_apa_sp3.py:71` and `test_apa_pf2_nonfinite.py:91` (Project-Tensor 2026). I took the mechanism from both; nothing in it is mine. There is no code-site comment, because the test is lean and the order bars explanatory comments. Unverified; lead to check "pytest monkeypatch setenv autouse fixture".
- **Kill judge:** mutation analysis (DeMillo, Lipton and Sayward, "Hints on Test Data Selection", IEEE Computer 1978), unchanged from round 2 and cited at its code site in `ds1t1_gpu.py`. The mutants are DS1PORT's. The flag-refusal row of the self-test is mine. Unverified; lead to check.
- **Differential oracle in the test** (pitched against compact): McKeeman, "Differential Testing for Software" (1998), as rounds 1 and 2 cited. Unverified.
- **Call-order record:** Python's `ast` module (standard library). For the extractor itself (calls up to the first engine entry, plus gate detection), no prior art is known to me.
- **Read tracing:** strace (strace.io). The classification follows ENG7-M1 and is reused unchanged from round 2.