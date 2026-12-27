# ENG10-REV4: Blind Cross-Model Confirm of ENG10-F4 (`0776cfd59..333563221`)

**Verdict: CONFIRM (GREEN) — 0 BLOCKING, 0 MAJOR, 0 MINOR, 0 NIT.**

Machine-readable findings receipt: `artifacts/eng10_rev4/findings.json` (`[]`).
Diff reviewed: `git diff 0776cfd59 333563221 -- scripts tensor_cuda tc_signal tests` (12 code/test files: 8 modified, 4 added; 0 engine source changes).
Excluded files (`artifacts/eng10_f4/REPORT.md`, `CHANGELOG.md`, `logs/`, and commit messages on `eng10`) were never read.

---

## Findings by Severity

| ID | Severity | File:Line | Summary | Producing Path |
|---|---|---|---|---|
| — | BLOCKING (0) | — | None | — |
| — | MAJOR (0) | — | None | — |
| — | MINOR (0) | — | None | — |
| — | NIT (0) | — | None | — |

---

## Answers to Questions 1 to 6

### 1. R-I1 (Exact Decimal Comparison in `_check_diag_lines`)

- **Exact decimal comparison in both files:** Yes.
  - `tc_signal/tests/test_fix5_findings.py:270-278`: `lines = [Decimal(p) for p in printed]` (`:271`), `due = [Decimal(EXIT_DIAG_DEFAULT_S), *(2 * line for line in lines)]` (`:272`, where `EXIT_DIAG_DEFAULT_S = 5.0` at `:67`, an exact power-of-two integer `Decimal('5') == Decimal('5.0')`), and `want = sum(d < Decimal(repr(callback_s)) for d in due)` (`:277`). Every due-time vs. callback-length comparison compares `Decimal` with `Decimal(repr(callback_s))`.
  - `tensor_cuda/tests/test_dlpack.py:1300-1308`: `lines = [Decimal(p) for p in printed]` (`:1301`), `due = [Decimal("5.0"), *(2 * line for line in lines)]` (`:1302`), and `want = sum(d < Decimal(repr(callback_s)) for d in due)` (`:1307`). Every due-time vs. callback-length comparison is exact in decimal.
- **Due time equal to callback length never counted:** Yes. Strict `<` on exact `Decimal` operands evaluates `Decimal('10.8') < Decimal(repr(10.8))` (`Decimal('10.8') < Decimal('10.8')`) and `Decimal('10.4') < Decimal(repr(10.4))` as `False`, as well as `5.0` at `5.0` and `10.0` at `10.0`.
  - Evidence (receipt + probe): `artifacts/eng10_f4/K1.json` (`test_helper_boundary` in `tensor_cuda/tests/test_eng10f4_rows.py:46-53`) records `['5.4']` at `10.8`, `['5.2']` at `10.4`, `['5.0']` at `10.0`, and `[]` at `5.0` passing, and `['5.4', '10.8']` at `10.8`, `['5.2', '10.4']` at `10.4`, `['5.0', '10.0']` at `10.0`, and `['5.0']` at `5.0` failing with `AssertionError` in both files, while all 42 F3 `test_diag_check` rows match `artifacts/eng10_f3/K1.json`. Independently confirmed by `/tmp/eng10rev4_scratch/probe_rev4.py` (`PROBE_A_RI1_RI2: PASS`) across 10 exact `due == callback_s` boundaries (`10.0` to `10.9`, including multi-digit `10.1`, `10.25`, `10.3`, `10.7`, `10.9`) per file.
- **Nothing else in the helper changed:** Confirmed by `git diff 0776cfd59 333563221 -- tc_signal/tests/test_fix5_findings.py tensor_cuda/tests/test_dlpack.py`. Inside `_check_diag_lines`, only line `:277` (`test_fix5_findings.py`) and line `:1307` (`test_dlpack.py`) changed.

### 2. R-I2 (Single Uncapped Geometric Count Rule `_diag_count`)

- **One rule per file called from every use site:** Yes.
  - `tc_signal/tests/test_fix5_findings.py:282-286` defines `_diag_count(callback_s)` once (`due, count = Decimal(EXIT_DIAG_DEFAULT_S), 0; while due < Decimal(repr(callback_s)): due, count = 2 * due, count + 1; return count`). `_census` (`:289-310`) calls `want = _diag_count(sleep_s)` once before the run (`:290`), passes `str(want)` as `LINES` (`argv[3]`, read at `:140` and checked at `:158`) to `_run(_EXIT_SCRIPT, path, repr(sleep_s), str(want), ...)` (`:291`), and branches on `if want == 0:` (`:305`).
  - `tensor_cuda/tests/test_dlpack.py:1312-1316` defines `_diag_count(callback_s)` once (`due, count = Decimal("5.0"), 0; while due < Decimal(repr(callback_s)): due, count = 2 * due, count + 1; return count`). `test_fix3_v301_admitted_release_finishes_before_finalization_ordinary_exit` (`:1319-1340`) calls `want = _diag_count(deleter_s)` once before the run (`:1321`), passes `str(want)` as `LINES` (`argv[3]`, read at `:1153` and checked at `:1189`) to `_run_n5("overrun", repr(deleter_s), str(want))` (`:1322`), branches on `if want > 0:` (`:1334`, with `else:` at `:1338`), and asserts `after["shutdown_diagnostics"] == want` (`:1336`) or `after["shutdown_diagnostics"] == 0` when `want == 0` (`:1339`).
- **Values and agreement with `_check_diag_lines` at every callback length (including multi-digit):** Yes.
  - Nominal due times follow the engine's doubling schedule (`tc_signal/src/dlpack_operand.h:242`, `tc_signal/src/dlpack_operand.cpp:299`, `tensor_cuda/src/bindings.cpp:828,991,1107`): `5, 10, 20, 40, 80, ...` with no cap.
  - `_diag_count` returns `0` at `5.0`, `1` at `10.0`, `2` at `20.0`, and `4` at `45.0`.
  - Mathematical & empirical agreement (reasoning + receipt + probe): For any finite `callback_s`, let $C = \text{Decimal}(\text{repr}(\text{callback\_s}))$ and $m = \text{\_diag\_count}(\text{callback\_s})$. On the nominal on-time sequence $p_k = 5 \cdot 2^k$ ($0 \le k < m$), `_check_diag_lines` constructs $\text{due} = [5 \cdot 2^0, \dots, 5 \cdot 2^m]$, where the first $m$ entries satisfy $5 \cdot 2^k < C$ and the last satisfies $5 \cdot 2^m \ge C$, so $\text{sum}(d < C \text{ for } d \text{ in due}) = m$ identically. Confirmed in `artifacts/eng10_f4/K2.json` across all 13 registered lengths (`0.1, 4.99, 5.0, 5.01, 5.5, 9.99, 10.0, 10.01, 12.0, 19.99, 20.0, 20.01, 45.0`) and by `/tmp/eng10rev4_scratch/probe_rev4.py` (`PROBE_A_RI1_RI2: PASS`) across 33 callback lengths up to 8 decimal places (`4.999999, 5.000001, 5.125, 39.99999999, 40.00000001, 160.005, 645.12345`).
- **No-line branch and reachability:** Yes. Since `want >= 0` is an integer, `if want == 0:` (`test_fix5_findings.py:305`) and the `else:` branch of `if want > 0:` (`test_dlpack.py:1334,1338`) are taken if and only if `want == 0`. For the suite's active parameters (`0.0, 0.1` -> `want = 0`; `5.5` -> `want = 1`; `12.0` -> `want = 2`), the exact same branches run as before; no assertion that ran before is unreachable.
- **Every other assertion kept:** Yes. `git diff` confirms every pre-existing assertion in `_census` (`test_fix5_findings.py:293-309`) and `test_fix3_v301_admitted_release_finishes_before_finalization_ordinary_exit` (`test_dlpack.py:1323-1340`) is preserved verbatim, including `res["knob_s"] == 5.0` (`:1324`), `after["shutdown_wait_us"] >= (deleter_s - 1.0) * 1e6` (`:1332`), `after["shutdown_timeouts"] == 1 and after["shutdown_diagnostics"] == want` (`:1336`), `"finished after" in r.stderr and "interpreter exit continues" in r.stderr` (`:1337`), `lines == [] and after["shutdown_timeouts"] == 0 and after["shutdown_diagnostics"] == 0` (`:1339`), and `_assert_ordinary_exit(r)` (`:1340`).

### 3. R-I3 (No Traversal Through Symbolic Links in `e6_snapshot`)

- **First link recorded on path from `outer` to `target` without reading through it (linked `artifacts`, linked `eng1`, and deeper link; live or dangling):** Yes.
  - `tensor_cuda/tests/test_eng1.py:866-877`:
    - `outer` (`:867`) resolves lexically to `<root>/artifacts` whenever `target` lies below `artifacts/eng1/`, else `target`.
    - `ordered = _e6_files(outer, True)` (`:868`): if `outer` (`artifacts`) is a symlink (live or dangling), `_e6_files` hits `if os.path.islink(target): return {".": ["link", os.readlink(target)]}` (`:843-844`) via `os.lstat` + `os.readlink` and returns without walking; if `outer` is a regular directory, `os.walk` excludes `"eng1"` at `folder == outer` (`:848-849`) and uses `followlinks=False`, so it never descends into `artifacts/eng1` or any deeper symlink.
    - `below = [p for p in (target, *target.parents) if p == outer or outer in p.parents]` (`:869`) collects the lexical chain `[target, ..., outer]`, so `reversed(below)` iterates top-down `[outer, outer/'eng1', ..., target]`.
    - `link = next((p for p in reversed(below) if os.path.islink(p)), None)` (`:870`) checks each component with `os.path.islink` (`os.lstat`) in top-down order and short-circuits on the first symlink (live or dangling), never calling `lstat` or `walk` on any component below `link`.
    - When `outer != target` and `link is not None`, `:876` sets `stat = {os.path.relpath(link, target): ["link", os.readlink(link)]}` (purely lexical `relpath` plus `os.readlink(link)`).
  - Evidence (receipt + probe): `artifacts/eng10_f4/K3.json` verifies linked `artifacts` and linked `artifacts/eng1` (both `outside_dir` and `dangling`); `/tmp/eng10rev4_scratch/probe_rev4.py` (`PROBE_B_RI3: PASS`) independently verifies linked `artifacts`, linked `artifacts/eng1`, a deeper link `artifacts/eng1/mid` on `artifacts/eng1/mid/deep/sub` (both live and dangling), and a two-link chain (`artifacts/eng1 -> out1`, `out1/mid -> out2`), confirming `e6_snapshot` records the first link (`../../.. -> out1`) with `reads == []` on both outside trees.
- **Any code path still walking into a link's target:** No. Top-level links stop at `_e6_files` `:843-844`; ancestor/target links between `outer` and `target` stop at `e6_snapshot` `:870,875-876`; interior directory links during `os.walk` are not descended because `os.walk` defaults to `followlinks=False` and `:850-855` records them via `os.lstat` and `os.readlink`; interior file links hit `if S_ISLNK(stat.st_mode): ... continue` at `:853-856` before `path.open("rb")` at `:858`.
- **Regular trees, target-as-link, and existing E6 tests/IDs unchanged:** Yes.
  - When `link is None` (`outer == target` or every component from `outer` to `target` is a regular directory), `e6_snapshot` runs `ordered` (if `outer == target`) or `_e6_files(target, False)` (`:871-874`), identical to `0776cfd59` (verified by `test_e6_snapshot_regular_subpath` at `test_eng1.py:1006-1016`).
  - When `target` itself is a symlink under regular parents, `link == target`, and `os.path.relpath(target, target)` is `"."`, producing `stat = {".": ["link", os.readlink(target)]}` and `uall = ["."]`, identical to `_e6_files(target, False)` at `:843-844` (verified by `test_e6_snapshot_root_link[eng1_outside_dir]` in `K3.json:296-322` and `Probe B`).
  - All 5 pre-existing E6 test functions (10 node IDs: `test_e6_snapshot_same_size`, `test_e6_snapshot_links_unchanged`, 4 `test_e6_snapshot_sees_link_change[...]` IDs, 3 `test_e6_snapshot_root_link[...]` IDs, and `test_e6_terrain_writes_nothing`) are untouched in `git diff` and pass in `K3.json` and `K4.json`.
- **Does the read check really observe reads in the outside tree:** Yes.
  - `tensor_cuda/tests/test_eng1.py:954-977` installs `_e6_audit` via `sys.addaudithook` (`PEP 578`), intercepting `"open"`, `"os.scandir"`, and `"os.listdir"`, resolving `os.path.realpath(args[0])` (so reads traversing an unfollowed lexical symlink path like `artifacts/eng1/sub` resolve to `other/eng1/sub`), and matching `os.path.commonpath([root, path]) == root`.
  - Every `held=True` (`outside_dir`) test row executes a positive control `control = _e6_watched(inner, other)[1]` (`:989`) and asserts `bool(control) == held` (`:1001`), recording `[["os.scandir", "eng1/sub"], ["open", "eng1/sub/outside.bin"]]` in `K3.json:47-56,193-202`.
  - In `artifacts/eng10_f4/mutants/mI3_eng1.json:47-50`, restoring the walk (`link = None`) immediately triggers `AssertionError: E6 read the outside tree [[['os.scandir', 'eng1/sub'], ['open', 'eng1/sub/outside.bin']], ...]`.

### 4. Mutants (`mI1` to `mI3`)

All five mutant copies (`mI1_fix5`, `mI1_dlpack`, `mI2_fix5`, `mI2_dlpack`, `mI3_eng1`) live solely under `/mnt/ForgeRealm/tmp/eng10f4/mutants/` (`scripts/eng10f4_mutants.py:14,45-54`), follow a passing unmutated baseline (`artifacts/eng10_f4/mutants/none_all.json`: `rc=0`, `56 passed`), emit `ENG10F4_MUTANT_LINE <id>` markers (`marker_lines` > 0), have `foreign = []` (no unrelated failure), and are killed by their target assertions (`artifacts/eng10_f4/MUTANTS.json`):

| Mutant Copy | Target File:Line | Defect Modeled | `rc` | Marker Lines | Failed Rows (of 56) | Killing Assertion Evidence |
|---|---|---|---|---|---|---|
| `mI1_fix5` | `tc_signal/tests/test_fix5_findings.py:277` | Restores `want = sum(d < callback_s for d in due)` (float comparison) | 1 | 96 | 4 (`test_helper_boundary[fix5-{one,two}_at_10.{4,8}]`); 52 passed | `AssertionError: fix5 one_at_10.8 ['5.4'] at 10.8 s failed, want passed. 1 diagnostic lines, 2 due before 10.8 s` (`mI1_fix5.json:48`) |
| `mI1_dlpack` | `tensor_cuda/tests/test_dlpack.py:1307` | Restores `want = sum(d < callback_s for d in due)` (float comparison) | 1 | 156 | 4 (`test_helper_boundary[dlpack-{one,two}_at_10.{4,8}]`); 52 passed | `AssertionError: dlpack one_at_10.8 ['5.4'] at 10.8 s failed, want passed. 1 diagnostic lines, 2 due before 10.8 s` (`mI1_dlpack.json:48`) |
| `mI2_fix5` | `tc_signal/tests/test_fix5_findings.py:290` | Restores `0 if sleep_s < EXIT_DIAG_DEFAULT_S else 1 if sleep_s < 2 * EXIT_DIAG_DEFAULT_S else 2` | 1 | 13 | 4 (`test_one_count_rule[fix5-{5.0,10.0,20.01,45.0}]`); 52 passed | `AssertionError: counts disagree at {5.0,10.0,20.01,45.0} s` (`mI2_fix5.json:49-53`) |
| `mI2_dlpack` | `tensor_cuda/tests/test_dlpack.py:1321` | Restores `0 if deleter_s < 5.0 else 1 if deleter_s < 10.0 else 2` | 1 | 87 | 4 (`test_one_count_rule[dlpack-{5.0,10.0,20.01,45.0}]`); 52 passed | `AssertionError: counts disagree at {5.0,10.0,20.01,45.0} s` (`mI2_dlpack.json:49-52`) |
| `mI3_eng1` | `tensor_cuda/tests/test_eng1.py:870` | Replaces per-component link scan with `link = None`, restoring `_e6_files(target, False)` walk | 1 | 35 | 4 (`test_e6_snapshot_linked_path[{artifacts,eng1}-{outside_dir,dangling}]`); 52 passed | `AssertionError: E6 read the outside tree [[['os.scandir', 'eng1/sub'], ['open', 'eng1/sub/outside.bin']], ...]` (`mI3_eng1.json:48-50`) |

Note that `test_eng10f4_rows.py:10-11` resolves `TREE = Path(os.path.abspath(__file__)).parents[2]`, so each scratch copy loads its own mutated sibling file rather than the live worktree file.

### 5. Staged F4 GPU Lines and `f1`–`f4` Verdicts

- **Eight lines, targets, budgets, and builds:** Verified across `scripts/eng10_gpu_line.py:23-28,59-64,78-79`, `scripts/eng10_suite.py:63-73,129-174`, `artifacts/eng10_f4/GPU_LINES.json` (sha256 `b31c612305cdb9b58eb97614395422e4e1679fee1f1d4d7af7689746e8e428e5`), `artifacts/eng10_f4/HOST_PROOF.json`, `artifacts/eng10_f4/LEASE_SIDE.json`, and `artifacts/eng10_f4/K5.json`:
  - Module hashes in `GPU_LINES.json:6-10`: `B = b6785332d118d45f9b10b4fa4cb33116e7bab9910672a164b917e2686382553b`, `E = faafc5fc28bf94723e45ab55237987332d000418e724d6fe10e04537b0899918`, `S = b86f2807f3bf92b31d1afe61e77f316df3dc0d811ccf35d34f1f422f454d4ad2` — exact matches to `orders/ENG10_F4_FIX_ROUND.md:8-9`.
  - `f4_g7_B_terrain_parent` runs `tensor_cuda/tests/test_eng1.py` (146 IDs) on build `B` (`["B", "S"]`) from B's unchanged export; `f4_g7_E_terrain_parent` runs `tensor_cuda/tests/test_eng1.py` (160 IDs, including all 5 new R-I3 E6 IDs) on build `E` (`["E", "S"]`) from `/mnt/ForgeRealm/tmp/eng10f4/suite_E_f4`.
  - `f4_E_signal2_r1` and `f4_E_signal2_r2` run `tc_signal/tests/test_fix5_findings.py` and `test_fix6_findings.py` (90 IDs, covering R-I1/R-I2 in `test_fix5_findings.py`) twice on `["E", "S"]`.
  - `f4_E_signal3_r1` and `f4_E_signal3_r2` run `tc_signal/tests/test_fix7_findings.py` (75 IDs) twice on `["E", "S"]`.
  - `f4_E_dlpack_r1` and `f4_E_dlpack_r2` run `tensor_cuda/tests/test_dlpack.py` (257 IDs, covering R-I1/R-I2 in `test_dlpack.py`) twice on `["E", "S"]`.
  - Every line has `--min 540 --max 600 --margin 60`, inner `timeout 520s nice -n 19 python3 -B -P scripts/eng10_gpu_step.py <line>`, `eng10_gpu_step.py:1-3` runs `forge-gpu-lease-check --require-held` before any import (`LEASE_SIDE.json` verifies rc `3` across all 8 lines), all 8 dry runs exited `78` (`K5.json:10-19`), all 38 sealed file hashes in `GPU_LINES.json["files"]` match the committed worktree at `333563221` (`Probe C`), and renaming `f3_` to `f4_` in `artifacts/eng10_f3/GPU_LINES.json["lines"]` equals `artifacts/eng10_f4/GPU_LINES.json["lines"]` identically.
- **Can `f4` verdict pass on a missing, partial, or malformed receipt:** No.
  - In `scripts/eng10_gpu_verdict.py:313-343` (`f4_main` -> `round_main(suite.F4)`), each of the 8 lines in `lines.round_specs("f4_")` is read and passed to `evaluate` (`:246-276`):
    - Missing file or JSON `null` fails `valid(result is not None, "missing RESULT.json")` (`:248`) -> `verdict = "INVALID"`.
    - Truncated JSON, empty file, invalid UTF-8 bytes, top-level list/primitive, or wrong nested type (e.g. `ids` as a `list`) raises `JSONDecodeError`, `UnicodeDecodeError`, `KeyError`, `TypeError`, `IndexError`, or `AttributeError`, caught at `:275-276` or `:328-329` -> `verdict = "INVALID"`.
    - Partial receipts (`complete != True`, `lease_checked != True`, `first_unmet` set, `peak_host_bytes <= 0`, module/plan sha256 mismatch, worker `rc != 0`, `missing` or `duplicate` pytest IDs, `selected == 0`, or missing test IDs against `f1_reference()` / `suite_pair`) yield `"INVALID"` or `"FAIL"` (`:204-213,249-271,280-296`).
    - Only lines with `row["verdict"] == "COMPLETE"` enter `payloads` (`:331-332`); `round_verdict` (`:280-282`) rejects any missing payload key as `"INVALID"`, and `round_main` (`:335-342`) writes `GPU_CHECK_<digest>.json` (`INCOMPLETE_OR_RED`) and exits `1` whenever `bar["verdict"] != "PASS"`.
  - Confirmed by single CPU test runs of `test_eng10f4_rows.py::test_round_verdict_records_a_malformed_receipt[f4-{truncated,empty,list,bytes}]` and `test_round_verdict_compares_with_an_existing_verdict[f4]` (all 5 passed) and `artifacts/eng10_f4/VERDICT_FIXTURES.json` (89 F4 cases, 0 mismatches).
- **Do `f1` to `f3` verdicts still behave as before:** Yes.
  - `scripts/eng10_gpu_verdict.py` only added `f4_main` (`:313-314`) and `("f4",): f4_main` (`:386`). `ROUNDS`, `PLANS`, and `BUDGET` entries for `f1_`, `f2_`, and `f3_` in `eng10_suite.py:55-70` and `eng10_gpu_line.py:20-25` are unchanged (`f1`/`f2` keep `min=480, max=540`; `f3` keeps `min=540, max=600`).
  - Confirmed by `VERDICT_FIXTURES.json:1312-1315` (`f3_replay`: 80 cases replayed with 0 differences against `artifacts/eng10_f3/VERDICT_FIXTURES.json`) and single CPU test runs of `test_eng10f2_tools.py::test_round_verdict_records_a_malformed_receipt[f3-list]` and `test_round_verdict_compares_with_an_existing_verdict[f3]` (both passed).

### 6. New Defects Anywhere in the Diff

None found (`0` BLOCKING, `0` MAJOR, `0` MINOR, `0` NIT):
- **Termination & bounds:** `_diag_count` starts at `due = Decimal(5)` (`> 0`) and doubles `due` each iteration (`test_fix5_findings.py:283-285`, `test_dlpack.py:1313-1315`), terminating in $O(\max(0, \log_2(\text{callback\_s}/5)))$ iterations for every finite numeric `callback_s`. Subprocess hold limits (`HOLD_LIMIT_S = 60` < `SUBPROC_TIMEOUT = 120` in `test_dlpack.py` and `test_fix5_findings.py`, verified by `test_dlpack_held_timeouts_outlast_the_hold`) are untouched.
- **No weakened or vacuous tests:** `test_helper_boundary` checks both passing and failing boundary rows; `test_one_count_rule` sweeps `k in 0..5` against both `_check_diag_lines` (`helper == [count]`) and `test_dlpack.py`'s `shutdown_diagnostics` counter (`counters == [count]`), so a vacuous pass is impossible; `test_e6_snapshot_linked_path` runs a positive audit-hook control (`bool(control) == held`) on every live-target run.
- **Audit hook safety:** `_e6_audit` (`test_eng1.py:957-962`) short-circuits in $O(1)$ whenever `_e6_reads` is empty, pops `_e6_reads` in a `finally:` block (`:973-976`), guards `isinstance(args[0], (str, os.PathLike))`, and calls only `os.path.realpath` / `os.path.commonpath` / `os.path.relpath` (which do not emit `"open"`, `"os.scandir"`, or `"os.listdir"` events, preventing recursion).
- **Scope & hygiene:** Only the 12 authorized scripts/tests and `artifacts/eng10_f4/` changed between `0776cfd59` and `333563221`. No engine source, fixture, golden, order, or earlier round's receipt changed; no personal names or raw `$HOME` strings appear (`K6.json:103-105`).

---

## Operand & L58 Censuses

### Operand Reader Census (this worktree)

- **`_check_diag_lines`:**
  - `tc_signal/tests/test_fix5_findings.py:270` (definition), `:308` (caller in `_census`)
  - `tensor_cuda/tests/test_dlpack.py:1300` (definition), `:1335` (caller in `test_fix3_v301_admitted_release_finishes_before_finalization_ordinary_exit`)
  - `tensor_cuda/tests/test_eng10f4_rows.py:50,90,92` (`test_helper_boundary` and `test_one_count_rule`)
  - `scripts/eng10f3_exit_lines.py:47` (passes `CALLBACK_S = 12.0`, float)
  - `scripts/eng10f4_k0.py:30,33,65,76,124` (K0 start-commit census)
- **`_diag_count`:**
  - `tc_signal/tests/test_fix5_findings.py:282` (definition), `:290` (caller in `_census`)
  - `tensor_cuda/tests/test_dlpack.py:1312` (definition), `:1321` (caller in `test_fix3_v301_admitted_release_finishes_before_finalization_ordinary_exit`)
  - `tensor_cuda/tests/test_eng10f4_rows.py:97` (`test_one_count_rule`)
  - `scripts/eng10f4_mutants.py:27,29` (`mI2` target line match)
- **`_census`:**
  - `tc_signal/tests/test_fix5_findings.py:289` (definition), `:318,329,338,343,351` (5 test callers)
  - `tensor_cuda/tests/test_eng10f3_diag.py:52` (`fix5_case`)
  - `tensor_cuda/tests/test_eng10f4_rows.py:65` (`fix5_run`)
  - `scripts/eng10f3_k0.py:17,51-56,76-78` and `scripts/eng10f4_k0.py:29,31,33,74,124`
- **`e6_snapshot` and `_e6_files`:**
  - `tensor_cuda/tests/test_eng1.py:839` (`_e6_files` definition), `:866` (`e6_snapshot` definition), `:868,874` (`_e6_files` callers), `:885,887,911,912,923,925,940,943,945,974,1012,1023,1028` (`e6_snapshot` callers in E6 tests)
  - `scripts/eng10_cpu.py:15`, `scripts/eng10f1_mutants.py:40,49-53`, `scripts/eng10f1_stage.py:29,156`, `scripts/eng10f2_mutants.py:43`, `scripts/eng10f2_stage.py:29,130,158`, `scripts/eng10f4_k0.py:28,32,33,86`, `scripts/eng10f4_mutants.py:37,38,68`, `scripts/eng10f4_stage.py:41,42,158`
- **`f4` plan and verdict:**
  - `scripts/eng10_common.py:16` (`SEAT_TMP`)
  - `scripts/eng10_suite.py:64-65,71-72,370,379` (`F4`, `F4_ART`, `ROUNDS[F4]`, `f4-export`)
  - `scripts/eng10_gpu_line.py:23-27,78-79,255-256,260,263` (`F4_PLAN`, `PLANS`, `BUDGET`, `ESTIMATE`, `f4_specs`, `stage-f4`, `dry f4`)
  - `scripts/eng10_gpu_verdict.py:313-314,386` (`f4_main`, CLI `("f4",)` dispatch)
  - `scripts/eng10f4_k0.py`, `scripts/eng10f4_mutants.py`, `scripts/eng10f4_stage.py`
  - `tensor_cuda/tests/test_eng10_verdict_import.py:12,18` (`eng10f4_*.py` import check)
  - `tensor_cuda/tests/test_eng10f4_rows.py:104-107` (`round_verdict` fixture parametrized with `"f4"`)

### L58 `CUDA_VISIBLE_DEVICES` Guard

Full census taken via `grep -rn "CUDA_VISIBLE_DEVICES" tc_signal/tests tensor_cuda/tests scripts --exclude-dir=__pycache__` (`/tmp/eng10rev4_scratch/censuses.txt`) before running any test. Among F4-related test files, `tc_signal/tests/test_fix5_findings.py:338` and `tensor_cuda/tests/test_dlpack.py:1751,1755` touch `CUDA_VISIBLE_DEVICES` and were not run; `tensor_cuda/tests/test_eng10_verdict_import.py`, `tensor_cuda/tests/test_eng10f4_rows.py`, `tensor_cuda/tests/test_eng10f2_tools.py`, `tensor_cuda/tests/test_eng10f3_diag.py`, and `tensor_cuda/tests/test_eng1.py` have 0 hits.

---

## Checks Not Run & Scratch Left

- **GPU line runs:** Out of scope (lead-run under `forge-gpu-run`; GPU use forbidden here).
- **Direct `pytest` runs of node IDs that import compiled `_tensor_cuda*.so` at module top-level** (`test_eng1.py::test_e6_*`, `test_eng10f4_rows.py::test_helper_boundary[...]`, `test_eng10f4_rows.py::test_one_count_rule[...]`): Not run directly via `pytest` in this sandbox because no compiled `_tensor_cuda*.so` binary sits inside the tracked worktree (`artifacts/eng10/recheck/BUILD_E.json` points to `/tmp/eng10_run/compile_E_30wa1eyc/...`, which is absent in the agy sandbox's isolated `/tmp`, and `/mnt/ForgeRealm/tmp/eng10f4/suite_E_f4/...` is outside this worktree under L64). Instead, `/tmp/eng10rev4_scratch/probe_rev4.py` loaded the worktree's `tc_signal/tests/test_fix5_findings.py`, `tensor_cuda/tests/test_dlpack.py`, and `tensor_cuda/tests/test_eng1.py` directly with an inert module-import stub and exercised `_check_diag_lines`, `_diag_count`, `e6_snapshot`, `_e6_files`, `_e6_audit`, and `_e6_watched` across 33 callback lengths, 10 exact boundaries, and 9 symlink tree topologies, alongside the recorded receipts in `artifacts/eng10_f4/K1.json`–`K4.json` and `MUTANTS.json`.
- **Scratch files left in `/tmp/eng10rev4_scratch/` (per No-Deletes rule):**
  - `/tmp/eng10rev4_scratch/diff_and_schedule.txt`
  - `/tmp/eng10rev4_scratch/censuses.txt`
  - `/tmp/eng10rev4_scratch/probe_rev4.py`
  - `/tmp/eng10rev4_scratch/probe_trees/`
  - `/tmp/eng10rev4_scratch/bt_1/` and `/tmp/eng10rev4_scratch/bt_single_1/` .. `bt_single_9/`

---

## Commands Run and Outputs

1. **Capture diff and diagnostic schedule references** (exit code `0`):
   ```text
   $ mkdir -p /tmp/eng10rev4_scratch && TMPDIR=/tmp/eng10rev4_scratch CUDA_VISIBLE_DEVICES=99 nice -n 19 timeout 120s bash -c '... git -C "$WT" diff --name-status 0776cfd59 333563221 -- scripts tensor_cuda tc_signal tests; grep -rn "doubled" "$WT/tc_signal/src/dlpack_operand.h" "$WT/tensor_cuda/src/bindings.cpp"; git -C "$WT" diff 0776cfd59 333563221 -- scripts tensor_cuda tc_signal tests' > /tmp/eng10rev4_scratch/diff_and_schedule.txt && wc -l /tmp/eng10rev4_scratch/diff_and_schedule.txt
   1001 /tmp/eng10rev4_scratch/diff_and_schedule.txt
   ```

2. **Full diff `--name-status`, worktree status, and `close_admission_and_wait` grep** (exit code `0`):
   ```text
   $ TMPDIR=/tmp/eng10rev4_scratch CUDA_VISIBLE_DEVICES=99 nice -n 19 timeout 120s bash -c '... git diff --name-status 0776cfd59 333563221; git status --porcelain; ...'
   (74 added under artifacts/eng10_f4/, 8 modified + 4 added in scripts/tc_signal/tensor_cuda; clean worktree status)
   ```

3. **Clean L58 `CUDA_VISIBLE_DEVICES` and operand reader censuses** (exit code `0`):
   ```text
   $ TMPDIR=/tmp/eng10rev4_scratch CUDA_VISIBLE_DEVICES=99 nice -n 19 timeout 120s bash -c '... grep -rn "CUDA_VISIBLE_DEVICES" tc_signal/tests tensor_cuda/tests scripts --exclude-dir=__pycache__; ...' > /tmp/eng10rev4_scratch/censuses.txt && wc -l /tmp/eng10rev4_scratch/censuses.txt
   894 /tmp/eng10rev4_scratch/censuses.txt
   ```

4. **Initial probe attempt referencing `/tmp/eng10_run/compile_E_30wa1eyc/...`** (exit code `1` — `/tmp/eng10_run` absent in isolated sandbox `/tmp`):
   ```text
   $ TMPDIR=/tmp/eng10rev4_scratch CUDA_VISIBLE_DEVICES=99 PYTHONDONTWRITEBYTECODE=1 nice -n 19 timeout 180s bash -c '... python3 -B /tmp/eng10rev4_scratch/probe_rev4.py ...'
   ModuleNotFoundError: No module named '_tensor_cuda'
   ```

5. **Check worktree for `.so` binaries and default `importlib` spec** (exit code `0`):
   ```text
   $ TMPDIR=/tmp/eng10rev4_scratch CUDA_VISIBLE_DEVICES=99 PYTHONDONTWRITEBYTECODE=1 nice -n 19 timeout 60s bash -c 'find "$WT/tensor_cuda" "$WT/tc_signal" -maxdepth 4 -name "*.so"; python3 -B -c ...'
   (0 .so files in worktree; namespace packages only)
   ```

6. **Check isolated `python3 -B -P` `sys.path` for installed packages** (exit code `0`):
   ```text
   $ TMPDIR=/tmp/eng10rev4_scratch CUDA_VISIBLE_DEVICES=99 PYTHONDONTWRITEBYTECODE=1 nice -n 19 timeout 60s python3 -B -P -c 'import importlib.util, sys; print("sys.path:", sys.path); print("tc:", importlib.util.find_spec("tensor_cuda")); print("ts:", importlib.util.find_spec("tc_signal"))'
   sys.path: ['/usr/lib/python312.zip', '/usr/lib/python3.12', '/usr/lib/python3.12/lib-dynload', '$HOME/.local/lib/python3.12/site-packages', '/usr/local/lib/python3.12/dist-packages', '/usr/lib/python3/dist-packages', '/usr/lib/python3.12/dist-packages']
   tc: None
   ts: None
   ```

7. **Run worktree-only verification probe (`probe_rev4.py`) and 9 single-node-ID CPU tests** (exit code `0`):
   ```text
   $ TMPDIR=/tmp/eng10rev4_scratch CUDA_VISIBLE_DEVICES=99 PYTHONDONTWRITEBYTECODE=1 nice -n 19 timeout 180s bash -c '... python3 -B /tmp/eng10rev4_scratch/probe_rev4.py; for node in "${NODES[@]}"; do python3 -B -m pytest -q -p no:cacheprovider --basetemp="/tmp/eng10rev4_scratch/bt_single_$idx" "$node"; done'
   === 1. PROBE SCRIPT ===
   PROBE_A_RI1_RI2: PASS (33 callback lengths + 10 exact due==callback boundaries per file)
   PROBE_B_RI3: PASS (linked artifacts, eng1, deeper mid, two-link, target-link, live & dangling)
   PROBE_C_SEALED_PLAN: PASS (plan_sha256=b31c612305cdb9b5..., files_verified=38)
   === 2. SINGLE NODE ID TESTS ===
   --- [1] tensor_cuda/tests/test_eng10_verdict_import.py::test_import ---
   1 passed in 0.59s
   --- [2] tensor_cuda/tests/test_eng10f4_rows.py::test_round_verdict_records_a_malformed_receipt[f4-truncated] ---
   1 passed in 0.16s
   --- [3] tensor_cuda/tests/test_eng10f4_rows.py::test_round_verdict_records_a_malformed_receipt[f4-empty] ---
   1 passed in 0.12s
   --- [4] tensor_cuda/tests/test_eng10f4_rows.py::test_round_verdict_records_a_malformed_receipt[f4-list] ---
   1 passed in 0.11s
   --- [5] tensor_cuda/tests/test_eng10f4_rows.py::test_round_verdict_records_a_malformed_receipt[f4-bytes] ---
   1 passed in 0.11s
   --- [6] tensor_cuda/tests/test_eng10f4_rows.py::test_round_verdict_compares_with_an_existing_verdict[f4] ---
   1 passed in 0.13s
   --- [7] tensor_cuda/tests/test_eng10f2_tools.py::test_round_verdict_records_a_malformed_receipt[f3-list] ---
   1 passed in 0.15s
   --- [8] tensor_cuda/tests/test_eng10f2_tools.py::test_round_verdict_compares_with_an_existing_verdict[f3] ---
   1 passed in 0.13s
   --- [9] tensor_cuda/tests/test_eng10f2_tools.py::test_dlpack_held_timeouts_outlast_the_hold ---
   1 passed in 0.17s
   ```

8. **Post-write scope and hygiene verification (`git status --porcelain --ignored` and private-string check)** (exit code `0`, run after writing `artifacts/eng10_rev4/`).

---

## Files Read

- Standing rules & order:
  - `/mnt/Shared/HOUSE_RULES.md`
  - `AGENTS.md`
  - `orders/ENG10_F4_FIX_ROUND.md`
  - `artifacts/eng10_rev3/findings.json`
- Engine schedule sources:
  - `tc_signal/src/dlpack_operand.h` (lines 215–295)
  - `tc_signal/src/dlpack_operand.cpp` (lines 255–340)
  - `tensor_cuda/src/bindings.cpp` (lines 820–1130)
- Changed, new, and supporting scripts & tests:
  - `scripts/eng10_common.py`
  - `scripts/eng10_cpu.py`
  - `scripts/eng10_gpu_line.py`
  - `scripts/eng10_gpu_step.py`
  - `scripts/eng10_gpu_verdict.py`
  - `scripts/eng10_suite.py`
  - `scripts/eng10f1_stage.py`
  - `scripts/eng10f2_stage.py`
  - `scripts/eng10f4_k0.py`
  - `scripts/eng10f4_mutants.py`
  - `scripts/eng10f4_stage.py`
  - `tc_signal/tests/test_fix5_findings.py` (lines 1–420)
  - `tensor_cuda/tests/test_dlpack.py` (lines 1135–1375)
  - `tensor_cuda/tests/test_eng1.py` (lines 1–60, 825–1036)
  - `tensor_cuda/tests/test_eng10_verdict_import.py`
  - `tensor_cuda/tests/test_eng10f2_tools.py`
  - `tensor_cuda/tests/test_eng10f3_diag.py`
  - `tensor_cuda/tests/test_eng10f4_rows.py`
- Receipts (read as data):
  - `artifacts/eng10/BUILD_S.json`
  - `artifacts/eng10/recheck/BUILD_E.json`
  - `artifacts/eng10_f3/GPU_LINES.json` (via `probe_rev4.py` line-equality check)
  - `artifacts/eng10_f4/EXPECTED_CHANGES.json`
  - `artifacts/eng10_f4/GPU_LINES.json`
  - `artifacts/eng10_f4/HOST_PROOF.json`
  - `artifacts/eng10_f4/K0.json`
  - `artifacts/eng10_f4/K1.json`
  - `artifacts/eng10_f4/K2.json`
  - `artifacts/eng10_f4/K3.json`
  - `artifacts/eng10_f4/K4.json`
  - `artifacts/eng10_f4/K4_CLEAN_EXPORT.json`
  - `artifacts/eng10_f4/K5.json`
  - `artifacts/eng10_f4/K6.json`
  - `artifacts/eng10_f4/L01.json`
  - `artifacts/eng10_f4/LEASE_SIDE.json`
  - `artifacts/eng10_f4/MUTANTS.json`
  - `artifacts/eng10_f4/NAME_CHECK.txt`
  - `artifacts/eng10_f4/SUITE_EXPORT_E.json`
  - `artifacts/eng10_f4/VERDICT_FIXTURES.json`
  - `artifacts/eng10_f4/gpu_dry/f4_E_dlpack_r2.json`
  - `artifacts/eng10_f4/mutants/none_all.json`
  - `artifacts/eng10_f4/mutants/mI1_fix5.json`
  - `artifacts/eng10_f4/mutants/mI1_dlpack.json`
  - `artifacts/eng10_f4/mutants/mI2_fix5.json`
  - `artifacts/eng10_f4/mutants/mI2_dlpack.json`
  - `artifacts/eng10_f4/mutants/mI3_eng1.json`

---

## Prior art

This read-only review implements no product code or new algorithm (no prior art known to me beyond standard boundary-value testing and CPython `PEP 578` audit-hook verification already present in `test_eng1.py`). Code-site prior-art annotations added in the reviewed ENG10-F4 diff were checked and are present at `tc_signal/tests/test_fix5_findings.py:281`, `tensor_cuda/tests/test_dlpack.py:1311`, `tensor_cuda/tests/test_eng1.py:865,953`, `scripts/eng10f4_mutants.py:24`, and `scripts/eng10f4_stage.py:210`.
