# CARRY-I1: the two length-invariant SP carry arms on the public packed route, opt-in, with call-split identity checks (Codex seat)

**Dispatched 2026-12-26** on branch `carry-i1` at `165fa419c` (production main `0e3fecfe0` plus the CARRY-S0 order and
receipts). This is the implementing round for register row PX1-SP-CARRY. A later order (CARRY-AB) runs the quality and
speed A/B. This round adds the candidate arms behind a selector, leaves every default as it is, and stages the GPU
lines that check each arm's identity property.

## Why

SP refines key j when its 4-bit bulk score is at least `running_max - delta`. The public packed route uses two
conventions for that running maximum:
- **Decode** (L = 1) resets it at every 2048-key partition (`tensor_cuda/tensor_cuda/apa_packed.py:547-549`,
  `carry="partition"`).
- **Prefill** (L > 1) carries it over the whole row (`apa_packed.py:542-545`; `tensor_cuda/src/apa_spo/packed_prefill.cuh:83,132-133`).

So the same query, keys and prefix can select different keys depending on how a call splits (L, S). CARRY-S0 measured
this on Qwen3-1.7B and 4B captures. Past 2048 keys, the two conventions differ at 99.4-99.98% of query positions in every
captured layer. Below that they agree exactly. Receipts: `artifacts/carry_s0/DESIGN.md` and `VALIDATION.json` in this
worktree.

The design (`artifacts/carry_s0/DESIGN.md`, sections "Options", "Cost and scope" and "Draft A/B registration") names
two length-invariant arms:
- **B, row/row:** decode also carries over the whole row.
- **C, partition/partition:** prefill also resets, at absolute key multiples of 2048.

Read DESIGN.md first. Its census, cites and cost notes are your starting point. Re-locate them at your base (K0).

## The work (lead rulings)

- **R-C1, the selector:** `packed_attention` reads `TC_APA_SP_CARRY` on every call, after the `TC_APA_SP` check and
  before any device work.
  - Unset, empty or `split`: today's behaviour. Every native call keeps exactly today's positional and keyword
    arguments, and the recorded backend labels stay as they are.
  - `row`: arm B. `partition`: arm C.
  - Any other value: refused with `ValueError`, naming the variable and the three values, before any native call.
  - Read it in the packed route only. On the dense storage route, a set value other than `split` is refused with
    `ValueError` before any native call. An A/B arm must never run dense silently.
- **R-C2, arm B (row):**
  - Decode calls `packed_run` with `carry="row"`. Every other argument is today's.
  - The recorded attention backend is `spq4_packed_r2_tq4_row`.
  - Prefill is unchanged.
  - `PACKED_BACKEND` and the quantize label (`apa_sp2.py:95`) do not change.
- **R-C3, arm C (partition):**
  - `packed_prefill` gains the keyword `carry`, default `"row"`. Under the selector's `partition` value only, prefill
    passes `carry="partition"`; otherwise it passes the call exactly as today (`{"fmt": "tq4"}` plus today's
    positionals).
  - The native entry refuses any value other than `row` or `partition` before any allocation or launch.
  - With `partition`, the kernel sets the SP running maximum (`bulk_max`) to `-INFINITY` before key j whenever
    `j > 0 and j % 2048 == 0`, where j is the absolute key index within the supplied keys (origin key 0). That makes it
    the same reset the decode uses.
    - Nothing else resets: not the softmax maximum `m`, the normalizer, the V accumulator, the sinks or the refined
      score.
    - Both key orders the launcher can choose (`packed_prefill.cuh:240`, sequential and lane) honour it.
  - The recorded attention backend is `spq_packed_prefill_tq4_partition`. Decode is unchanged.
- **R-C4, defaults:** with the selector unset, outputs, masks and route records are bitwise those of the base. Every
  existing test passes unchanged; no existing assertion is edited.
- **R-C5, out of scope:** no change to the dense routes, `ApaDecodeSession`, the EB2b/EB3/EB4 entries, the raw `_spo2`
  defaults (`packed_run`'s `carry="partition"`, `packed_prefill`'s new `carry="row"`), the D1, dump or baseline paths,
  or `docs/`. `docs/APA.md:126-127` is edited by the lead after the A/B, not here.
- **R-C6, lean code:** add no comments explaining code. The why goes in the CHANGELOG entry in your report.
  - New prior-art citations go at the code site: BLASST (arXiv 2512.12087) for the running-max threshold;
    Flash-Decoding (2023) for the 2048-key partitions; Thinking Machines Lab (2025) for batch-invariant kernels.
    Mark any you cannot verify "unverified — lead to check".

## Gates (registered here, before any after-run)

- **K0:**
  - Re-locate every cite above and DESIGN.md's option-(i)/(ii) sites at `165fa419c`. A failed re-location is reported,
    not a STOP.
  - Census (L118), receipt `artifacts/carry_i1/K0_CENSUS.json`, covering the readers of:
    - the two `packed_attention` native calls;
    - `PACKED_BACKEND` and the two attention backend strings;
    - `_record_route`;
    - every `TC_APA_SP*` variable;
    - the raw `packed_prefill` binding (every caller in `tensor_cuda/`, `tests/` and `scripts/`).
  - Preflight L01.
- **K1 (CPU builds):** each with its module sha256 and a full-tree sha256 map of `tensor_cuda/src`,
  `tensor_cuda/include` and `tensor_cuda/tensor_cuda` (L103):
  - Build B from a git archive of `165fa419c`;
  - Build E from a git archive of your tip state, product and test files;
  - one mutant build (below).
  - The prefill hooks variant (`TC_APA_P1_TEST_HOOKS`, the `dump` path) is built for E if K4 needs bulk scores.
- **K2 (CPU, dispatch):** rows on the recording test double that `tensor_cuda/tests/test_apa_p1d_policy.py` already uses
  (a fake `_spo2`). For each selector value (unset, empty, `split`, `row`, `partition`, an invalid value) and for
  L = 1 and L > 1, record:
  - which native entry is called;
  - its full positional and keyword arguments;
  - the recorded route.
  Unset, empty and `split` must equal today's calls exactly. `row` changes only decode's `carry`. `partition` adds
  only prefill's `carry="partition"`. An invalid value, and dense storage with `row` or `partition`, refuse before any
  native call. The rows go in a new test file `tensor_cuda/tests/test_carry_i1_dispatch.py`.
- **K3 (CPU, rule oracle):** a NumPy reference of the refine mask for the three rules (`split`, `row`, `partition`)
  over given bulk scores and delta. Reuse the package's CPU references where they apply, cited by file:line:
  `tensor_cuda/tests/apa_sp1_1_reference.py`, `apa_sp1_reference.py`, `scripts/apa_pf2f1_reference.py`. Its rows:
  - (a) For `row` and `partition`: the mask at absolute query position p is the same when computed as a decode
    (1, p+1), as the first row of a prefill (2, p+2), and as the last row of a prefill chunk ending at p+1. Visible
    lengths are 2047, 2048, 2049, 2050, 4096, 4097 and 8192, on seeded bulk scores.
  - (b) `split` agrees with both rules through 2048 visible keys and separates at PX1's exact example: past 2048
    keys, bulk 3 then 2048 zeros, delta 1. Source: `artifacts/carry_s0/DESIGN.md`, "PX1 passed".
  - (c) The captured witness SP4 L00 KV6 Q25 at p = j = 2048: `partition` refines key 2048, `row` does not.
    - Inputs: the SPQ3 capture, read-only, hash-checked against `artifacts/carry_s0/OPERANDS.json`, with
      `scripts/carry_s0_model.py`'s prepare.
    - The threshold tie at SP4 L07 KV0 Q1 p = 2328, j = 1889 is refined under both rules.
  The rows go in a new test file `tensor_cuda/tests/test_carry_i1_rule.py`. The reference lives in a new
  `tensor_cuda/tests/carry_i1_reference.py`. A capture-dependent row skips only when the capture folder is absent,
  and says so.
- **K4 (GPU, staged):** call-split identity on device, E build, for arms B and C:
  - Shapes: the visible lengths in K3(a); D64 and D128; H/KV groupings G = 1, 2, 4 and 8; VD 64 and 128; with and
    without sinks; causal.
  - The decode mask (L = 1, S = p+1, `diagnostics=True`) equals, bit for bit, the first row of the prefill mask at
    (2, p+2) and the last row of a prefill chunk ending at p+1.
  - Where the hooks build gives bulk scores, each arm's device mask also equals K3's oracle on those scores.
  - Arm A (selector unset) must agree through 2048 and separate at a device PX1 fixture.
  - Every mask row checks that it is nonempty, not all-refine, and has no causal-tail bits (L19).
  - A mask mismatch is a RED result, reported with its first differing (row, key). It is never retuned.
- **K5 (GPU, staged):** defaults. With the selector unset, B and E outputs, masks and route records are bitwise equal on
  the K4 shapes. The raw `packed_prefill` with no `carry` argument is bitwise equal between B and E.
- **K6 (CPU suite):** per test ID, B against E. Scope: `tensor_cuda/tests`, `tests` and the CPU-runnable
  `tc_signal/tests` files, `CUDA_VISIBLE_DEVICES=99`, each run from its git archive. There must be 0 differences outside
  the new test files. Register those in `artifacts/carry_i1/EXPECTED_CHANGES.json` before the first E run.
- **K7 (GPU, staged):** per test ID, B against E, for the APA test files (`tensor_cuda/tests/test_apa_*.py` and the
  two new files). Same rule; the lead runs it.
- **K8:** every mutant killed by its named row, with the marker showing the row ran the mutated line.
- **K9:** write and scope audit. `git status --porcelain --ignored` lists only the writable set, plus the pre-existing
  untracked `scratch/` from CARRY-S0.

## Mutants

Each mutant prints `CARRYI1_MUTANT_LINE <id>` on stderr when its mutated line runs (L41). A device-side mutant's host
launcher prints the marker when it launches the mutated kernel. Use one mutant build compiled with
`-DCARRYI1_MUTANTS`, selecting the mutant at run time with `CARRYI1_MUTANT=<id>`. With the variable unset, its K4 and
K5 outputs equal E's, and a row shows it.

| Mutant | Killing assertion |
|---|---|
| mS1: the selector's default is `row` | K2 unset-selector row |
| mS2: dense storage with `partition` runs dense | K2 dense-refusal row |
| mB1: `row` still passes `carry="partition"` to decode | K2 `row` row and K4 arm B split rows |
| mC1: the reset fires at `j % 2048 == 1` | K4 arm C row at visible length 2049 |
| mC2: the reset counts from the chunk's first query position, not key 0 | K4 arm C chunk-ending-at-p+1 row |
| mC3: the reset is honoured in the lane order only, not the sequential order | K4 arm C row at a shape the launcher sends to the sequential order |
| mC4: the reset also clears the softmax maximum `m` | K4 arm C mass row: a fixture where keys 0 to 2047 score highest and carry V = 1 and later keys carry V = 0; at p >= 2048 the E arm C output is at least 0.5, and the mutant's is not |

The mC4 fixture is a K4 row like the others (staged, lead-run). If it cannot separate the mutant, write why in the report
and register it as a measured limit. Never drop it silently.

## CPU and GPU lines

- **CPU (the seat runs them):** K0, K1, K2, K3, K6, mS1, mS2 and mB1's K2 row, and the mutant build.
- **GPU (the seat stages, the lead runs):** K4, K5, K7, and the device mutant rows mB1, mC1 to mC4.
  - Write each as a `forge-gpu-run` line with `--min`/`--max` and an inner `timeout` in
    `artifacts/carry_i1/GPU_LINES.json`.
  - Each line has a step script that writes its receipt, and a verdict script the lead runs after.
  - Reuse the house line pattern at the base (`scripts/eng9m1_gpu_line.py`, `eng9m1_gpu_step.py`,
    `eng9m1_gpu_verdict.py`). Copy byte for byte into `scripts/carry_i1_*.py` first, then list every changed line
    (L08).
  - Dry-run each through `forge-gpu-run` with `FORGE_GPU_DRY_RUN=1` (rc 78).
  - The lead runs the lines after asking GRM for the card.

## Mechanism & scope

- **Measures:** whether arms B and C each make the public packed route's refine mask independent of how a call splits
  (L, S), while the selector-unset default stays bitwise today's.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_carryi1/artifacts/carry_s0/DESIGN.md`
- **Exercises:** Build E against Build B (both from git archives); the mutant build; the CPU dispatch and rule-oracle
  rows; the CPU suite from clean archives; staged GPU lines.
- **Does not cover:**
  - quality (KL) and speed: CARRY-AB, registered later from DESIGN.md's draft;
  - the dense routes, the session and the EB entries;
  - any change to a default;
  - promotion.
- **Operand census:** the K0 census, plus the shapes K4 runs.
- **Baseline isolation:**
  - Build B from a git archive of `165fa419c`, which has the same product sources as production main `0e3fecfe0`.
  - Build E from a git archive of your tip state.
  - Each build has its sha256. The live worktree is never used.
- **Required evidence:** under `artifacts/carry_i1/`:
  - the gate receipts K0 to K9;
  - the mutant table with killing rows;
  - the build records with module sha256;
  - `EXPECTED_CHANGES.json`;
  - `GPU_LINES.json` and the dry-run receipts;
  - `VERDICT_FIXTURES.json`, `NAME_CHECK.txt`, `HOST_PROOF.json` and `LEASE_SIDE.json`.
- **Forbidden configuration:**
  - GPU work by the seat;
  - edits outside the writable set;
  - editing or weakening any existing assertion;
  - changing a default;
  - git writes;
  - deletes.

## Done when

All of these hold, each with its receipt under `artifacts/carry_i1/`:
1. K0, K1, K2, K3 and K6 PASS; mS1, mS2 and mB1's CPU row killed.
2. Every GPU line for K4, K5, K7 and the device mutant rows is staged, and its dry run exits 78.
3. `VERDICT_FIXTURES.json`, `NAME_CHECK.txt`, `HOST_PROOF.json` and `LEASE_SIDE.json` are written (L191, L79).
4. K9 passes.

**Stop then.** Write the report and end. Do not start the A/B, widen a ruling or edit anything under `docs/`. Never
edit: existing assertions; fixtures; goldens; this order; `tensor_cuda/CHANGELOG.md`.

**Time limit, a hard stop for this run:** write your final report by **18:15 local time** (check with `date`), even if
gates are left. The Codex allowance this seat runs on ends this evening, and a seat cut at the limit loses its report.
Each gate writes its own receipt, so a later round resumes from them. Order of work if time is short: K0, the product
edit, K1, K2, K3, K6, then the GPU staging.

## Where to work

**Seat:** Codex `gpt-6.3-astra`, reasoning effort `persistent`, service tier `default` (fast is OFF).

YOUR WRITABLE TARGET is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_carryi1`
(branch `carry-i1`). Edits and builds are AUTHORIZED in:
- `tensor_cuda/tensor_cuda/apa_packed.py`: R-C1 to R-C3 only;
- `tensor_cuda/src/apa_spo/packed_prefill.cuh`: the R-C3 reset and its carry argument only;
- `tensor_cuda/src/bindings.cpp`: the `packed_prefill` binding's `carry` keyword and its forwarding only;
- new files `tensor_cuda/tests/test_carry_i1_*.py`, `tensor_cuda/tests/carry_i1_reference.py` and
  `scripts/carry_i1_*.py`, and the folder `artifacts/carry_i1/`;
- builds under `/tmp/carryi1_*`;
- exports, suite copies and scratch under `$TMPDIR`, which the lead sets to `/mnt/ForgeRealm/tmp/carryi1`.
  - If a write there is refused, use `scratch/carryi1/` in the worktree and record it under Deviations.
  - Drop each tar once it is unpacked (it is under `$TMPDIR`, so that is allowed).

**Read-only:**
- everything else here and every other worktree;
- the SPQ3 captures at
  `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_spq3/artifacts/apa_spq3/captures/`;
- the production repository: read its pybind11 copy at
  `/mnt/ForgeRealm/Project-Tensor/tensor_cuda/build/_deps/pybind11-src`, as `scripts/eng9b_build.py` does.

**Do not open (they stop Codex seats):** everything under `tc_signal/` except running its tests in K6;
`tensor_cuda/tests/support/`; `tensor_cuda/tests/test_eng8a_stand_in.py`, `test_eng9b_row0.py`, `test_eng8a_gpu.py`;
`artifacts/eng8a/w1b/`; `scripts/eng9b_f1_*.py`. Also any test or script that matches
`rg -l 'ctypes|LD_PRELOAD'`: check each file before opening it. Running them inside a suite is fine; never read, copy
or edit them.

**Rules:**
- Read `/mnt/Shared/HOUSE_RULES.md` and `/mnt/ForgeRealm/Project-Tensor/AGENTS.md` first. This order is immutable.
- **Write as if public:**
  - no personal names;
  - home paths as `os.path.expanduser('~/…')` or `$HOME/…`;
  - other projects' code cited as file:line, never copied into receipts.
- No git writes. Read-only git is allowed, and so is `git archive` to a file under `$TMPDIR`. No subagents. No
  background waits.
- Every command runs with `timeout` and `nice -n 19`: under 30 minutes, or under 60 for builds.
- **The machine is loaded** (12 threads at load about 35): one build or one suite at a time, builds at `-j 4` at most.
  Check `MemAvailable` is at least 12 GB before each build or suite.
- **Memory scope:** the lead launched this seat inside a `MemoryMax=14G` scope (`OOMPolicy=continue`). Never call
  `systemd-run` or start any scope; run jobs as direct child processes.
- **GPU:** none.
  - Never remove or override `CUDA_VISIBLE_DEVICES` in a child of yours; run CPU work with it set to `99`.
  - Never run `compute-sanitizer`.
- **Disk:** `/` had 63 GB free and the NVMe (`/mnt/ForgeRealm`) 66 GB at sealing. Check `df -h / /mnt/ForgeRealm`
  before each build or export. Stop building below 40 GB free on `/`, and stop exporting below 50 GB free on the NVMe.
  Keep `artifacts/carry_i1/` under 50 MB.
- **No deletes.** Claude's delete guard does not cover this seat, so the rule is yours to keep. Never run `rm`, `rmdir`,
  `unlink`, `git clean`, `find -delete` or an inline delete call outside `/tmp` and `$TMPDIR`. Leave and list.
- Never kill a process you did not start. Never walk `/`, `/mnt` or `/mnt/Shared` recursively.
- **Lean code:** no comment says what code does or why it is correct; docstrings one line at most.
- **Your final message is the report.**
- **Prior Art Directive:** as in AGENTS.md (code-site citation, report heading).

## Registration checklist (order-lint)

- **L01:** nvcc 12.6 (`/usr/local/cuda-12.6/bin/nvcc`), gcc, cmake, `python3` with NumPy, and `rg`: `--version` and a
  no-op each.
- **L02:** every staged GPU line is dry-run through `forge-gpu-run` to rc 78 before the report.
- **L08:** copies: the eng9m1 line, step and verdict scripts, if reused, are copied byte for byte into
  `scripts/carry_i1_*.py`, then every changed line is listed with sha256 before and after.
- **L09:** clock files none: no file is compared whole; K4 and K5 compare masks and outputs per element on same-width
  unsigned views, after dtype and shape checks.
- **L16:** cheapest passes, and what excludes each:
  - an arm that changes only the route label: K2's argument rows and K4's masks;
  - a reset in one kernel order only: mC3;
  - a reset relative to the call: mC2 and K4's chunk row;
  - an all-refine mask, which is trivially split-invariant: K4's not-all-refine check;
  - an unchanged route tested only at S <= 2048: K3(a) and K4's lengths past 2048;
  - a default silently changed: K2's unset rows, K5 and mS1.
- **L19:** mask and output arrays are checked nonempty, non-constant and not all-refine before comparison.
- **L20:** n/a. No parameter is calibrated.
- **L21:** write as if public, as stated.
- **L25:** the bitwise rows compare GPU kernel outputs only (no host BLAS or torch in the compared path). K4 lists its
  call shapes; the production decode and prefill shapes are those of DESIGN.md's census.
- **L36 (timing):** n/a. No timing in this round.
- **L40:** pytest uses `-p no:cacheprovider`, with `--basetemp` and `TMPDIR` under `$TMPDIR`. Do not run
  `test_terrain_render.py`.
- **L41:** markers as in the mutant table.
- **L48:** every staged GPU line is run by its dry-run gate exactly as written: same script, same argv, a plain
  subprocess from the stated cwd. Where the CPU host cannot finish a line, the receipt records the first unmet need.
- **L56:** (a) a slip in running your own tools goes under Deviations: re-run into a fresh path and continue. (b) An
  exception in your own scripts before any gate judges data is repaired at most 3 times, each recorded, none changing
  a ruling. A gate FAIL is reported, not repaired around. This STOP list is exhaustive.
- **L58:** CPU work runs with `CUDA_VISIBLE_DEVICES=99`.
  - First take the census `grep -rn "CUDA_VISIBLE_DEVICES" tensor_cuda/tensor_cuda tensor_cuda/tests scripts`.
  - Guard: K6 skips files with a hit and lists them for K7.
  - compute-sanitizer is never run.
- **L59:** the registration is this file's commit; the start record is the shim's SHIM-RUN line.
- **L64:** reads are this worktree, the SPQ3 capture folder and the production pybind11 copy. The do-not-open list
  restricts the seat's own reads only; the suites may import and run those files.
- **L65:** no deletes, as stated.
- **L67:** builds (B, E, mutant, hooks) under `/tmp/carryi1_*` on `/` (63 GB free at sealing). Exports and suite copies
  under `$TMPDIR` on the NVMe (66 GB free at sealing). The stop lines are 40 GB and 50 GB, as stated.
- **L74:** filter risk: files not opened are listed above, and every test or script matching
  `rg -l 'ctypes|LD_PRELOAD'` is checked per file before opening. The engine files the seat edits
  (`packed_prefill.cuh`, `bindings.cpp`, `apa_packed.py`) are engine code and API definitions, not ctypes harnesses;
  earlier Codex engine rounds worked in them. A SHIM-DONE exit=69 moves the order to a Claude seat, with no retry on
  Codex.
- **L75:** no file is moved or renamed.
- **L79:** CPU dry runs of staged lines stop before the lease through `FORGE_GPU_DRY_RUN=1` in the environment of the
  `forge-gpu-run` call (rc 78). No line is run any other way on the CPU.
  - L79 budget: every staged line has --min 180 <= --max 540 - margin 60 (K4, K5 and mutant rows) or --min 480 <=
    --max 540 - margin 60 (K7 suite parts), and its dry-run budget 540 >= min.
  - L79 (run time): each row line --min 180 >= its run of under 120 s (basis: ENG10's G2 and G3 row lines at the same
    budget) and --min 480 >= each K7 part's run (each part sized to fit, basis: ENG10's G7 parts); retry on 75 (lease
    not taken): only a line with no `RESULT.json` under `artifacts/carry_i1/gpu/<line>/`.
  - L79 (host proof): every staged step prepared on the CPU build at its real operand shapes as far as the host allows
    -> `artifacts/carry_i1/HOST_PROOF.json`.
  - L79 (lease side): every staged line run from its sealed argv with the device nodes absent (bubblewrap, as ENG9-B's
    `LEASE_SIDE.json`) -> `artifacts/carry_i1/LEASE_SIDE.json`; if bubblewrap cannot start inside your sandbox, the
    receipt records that as the first unmet need (L48).
- **L82:** the writable set above. The write list in the report comes from an observed `git status --ignored`.
- **L99:** the cites are the lead's read at `165fa419c` and DESIGN.md's; K0 re-locates them.
- **L102:** the product edits are R-C1 to R-C3 at the three files named. K6 and K5 show nothing else moved.
- **L103:** each staged line refuses, before any lease, a module whose sha256 differs from its `BUILD_<arm>.json`.
  `BUILD_E.json` carries the full-tree sha256 map. Native libraries: the engine module only, per arm.
- **L109:** helpers run as `python3 -B -P`. None shares a standard-library module name; check at start and before the
  report.
- **L114:** big jobs seat launched in a MemoryMax=14G scope; none needs systemd in the seat. L114 GPU: no RLIMIT_AS;
  lead scope MemoryMax=14G; peak host bytes per line recorded in each line's `RESULT.json` (expected under 4 GB, basis
  ENG10's lines at 0.48-1.14 GB). GPU lines run through `forge-gpu-run` only, by the lead.
- **L117:** n/a. No gradient consumer is named.
- **L118:** consumers of the changed calls and labels come from the K0 census, which includes
  `test_apa_p1d_policy.py:427-446` and `:574-598` and `test_apa_p1f2_cpu.py:238-247`. Under R-C4 they must pass
  unchanged.
- **L124:** the timing-assertion census runs in K0: `grep -rn -E "perf_counter|monotonic|time\.time\(\)"` over the K6
  roots, receipt `artifacts/carry_i1/L124_CENSUS.txt`. The BASE load is about 35. Rule: an ID in that census that
  differs between B and E re-runs alone up to 3 times per arm, and matches when a re-run agrees. This is registered in
  `EXPECTED_CHANGES.json` before the first E run.
- **L127:** Codex seat: the final message is the report. The lead files it at `artifacts/carry_i1/REPORT.md` if the
  shim does not.
- **L160:** the seat lists new files with `git status --porcelain -uall`. The lead re-runs K2, K3 and K6 collection on a
  git archive of the lead's commit.
- **L163:** scripts the seat writes print paths as absolute `os.path.abspath` strings, never `Path.relative_to(ROOT)`.
- **L164:** floors guard each build or suite (a job over 1 GB). On a miss, wait 20 min in 60-second steps, then STOP
  and report.
- **L170:** n/a. No timing lines.
- **L175:** proceed rule. The lead-run cases are K4, K5, K7 and the device mutant rows.
  - A finding that only moves a case to the lead is recorded, with its id and a static witness, in
    `artifacts/carry_i1/LEAD_RUN_ADDED.json`, and the seat continues.
  - The seat stops only for a CPU gate FAIL that 3 repairs do not fix, a build that still fails after 3 repairs, a
    floor miss, or the time limit.
- **L178:** the Required product edits are R-C1 to R-C3. K1 builds E from them and K6 runs the suite on that build.
- **L186:** the only test outcome changes are the new files' IDs, registered in `EXPECTED_CHANGES.json` before the
  first E run.
- **L188:** n/a. The order stages no command for the lead; the seat stages the lines in `GPU_LINES.json`.
- **L189:** clean-export run `artifacts/carry_i1/K6_CLEAN_EXPORT.json`: the new test files run from a git archive of E
  as well as in the worktree.
  - Inputs: the SPQ3 capture folder (read-only, absolute path) for K3(c).
  - Built: the E engine module.
  - Skip-when-absent: K3(c)'s capture rows only, listed by file:line in the report.
- **L190:** K4 and K5 run B and E (and arms A, B and C) in the same lease per line, interleaved.
- **L191:** fixture run `artifacts/carry_i1/VERDICT_FIXTURES.json`, with row shapes pass, fail, missing receipt and
  wrong module sha256 (hand-made rows in the recorded format, approved only in that receipt).
  - Name check `artifacts/carry_i1/NAME_CHECK.txt`: every script and path named in `GPU_LINES.json` exists in E's
    export.
  - Import test `tensor_cuda/tests/test_carry_i1_dispatch.py::test_line_scripts_import`: the new scripts import with
    `-B -P`.
- **L196:** exports and suite copies go under `$TMPDIR` (`/mnt/ForgeRealm/tmp/carryi1`), each tar dropped once unpacked.
  Builds go under `/tmp/carryi1_*`.
- **L125:** each staged line's step script runs `forge-gpu-lease-check --require-held` as its first statement, before
  it imports the engine or any CUDA library and before it touches `CUDA_VISIBLE_DEVICES`, and refuses on a non-zero
  exit. The report cites that file:line per script.
- **ID reuse:** `carry_i1`, `carryi1` and `CARRYI1_*` are new; no earlier run used them.
- **All other lessons:** n/a.

## Done

Your final message gives:
- what changed (file:line) per ruling;
- each gate's verdict with its receipt path;
- the mutant table with killing rows;
- the K0 census;
- module sha256 of B, E, the mutant build and the hooks build;
- `EXPECTED_CHANGES.json` and the K6 result;
- the staged GPU lines and their dry-run exits;
- deviations;
- every file written;
- the CHANGELOG entry;
- a "Prior art" heading.
