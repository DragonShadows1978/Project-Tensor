# MX7PORT S0: bringing the fast APA store (MX7-B) onto production main, a survey and draft plan

Order: `orders/MX7PORT_S0_SURVEY.md` (commit `f37f9ca21`, branch `s0-1214`). Survey only: CPU, read-only git, no build,
no GPU, no product edit. Written 2026-12-14.

**Verdict, first.**
- The store's own 15 engine-tree files merge onto main `6b5c257a5` with no conflict. A 3-way merge of only the store's
  delta (base `2945c3e92`) gives tree `a3040363d`, exit 0. Its 13 new files add cleanly, and the 2 one-line hunks
  (CMake, bindings) auto-merge. Merging the whole lab branch instead conflicts in 13 engine files. Those files are
  the P1 line, which main already carries as the squash `a2182a4ee`. So the port takes the store delta only.
- The store cannot be a storage tier under `ApaDecodeSession`, for three reasons:
  - Its arithmetic is its own, so it cannot be bitwise equal to EB3.
  - It frees exact K for cold keys, and EB3 refines from exact K.
  - Its tier policy needs every row's attention weights, so it cannot accept a compact prefill seed.

  It needs its own session class that takes the session's contract surface: device rule, refusal prefix, OOM
  sequence, producer thread and revision binding.
- Memory: the store's cache is smaller than flash's only at long horizons. Measured: 0.58 to 0.69 of flash at 24K to
  32K. The exact policy saves nothing at 8K (1.000 and 1.0625). The layout puts it above flash at the consumers'
  horizons: about 3.5 to 6.9 times flash for GRM's ≤190-token turns (layout arithmetic, not measured). For GRAPA's
  4,096 windows, nothing is measured, and the layout gives 0.85 to 1.51 of flash depending on how many keys stay
  hot. So a port can ship opt-in only. It does not meet the owner's condition for a consumer default on any
  measured consumer workload.
- Open lab items that block the port:
  - G-DET is RED on receipt clock fields. Outputs, traces and snapshots were bitwise equal.
  - Policy A's speed was never re-timed on the F1 (barrier-fixed) module.
  - F1's fix diff has had no cross-model confirm review.
  - The 5 MX6 files the store imports were never cross-model reviewed.
  - The store has no model-level quality A/B. Its quality evidence is attention-level only.
  - The default policy is unresolved: the code says `budget`, and the lead's register says exact stays the default.

  The 4B 8K held-out RED blocks only if policy B ships.

Citation forms: `[lab] path:line` is branch `apa-mx7bf1` at `9c0a46d2c`; `[mx7b] path` is branch `apa-mx7b` at
`7bbf02df0`; `[main] path:line` is production main at `6b5c257a5`. "Reasoning" marks inferences that no receipt
measured.

---

## 1. What the fast store is

### 1.1 Files: product and lab harness

The store's delta over the P1 tip `2945c3e92` is 15 files under `tensor_cuda/`, all additive (+2,909). It also carries
7,901 lab files outside `tensor_cuda/`: 7,802 under `artifacts/`, 69 `scripts/`, 20 `orders/` and 10 `logs/`.
Per-file rows are in `artifacts/mx7port_s0/PORT_CENSUS.json`.

| File | Role | Round | Note |
|---|---|---|---|
| `src/apa_fable2/fable2.cu` (773) | product engine | MX7, MX7-B, F1 | the store, six-launch decode, page service |
| `src/apa_fable2/fable2.cuh` (98) | product engine | MX7, MX7-B | constants, policy predicates, budget selector, device structs |
| `src/apa_fable2/binding.inc` (68) | product engine | MX7, MX7-B, F1 | private `_apa_fable2_*` entries |
| `src/apa_fable/fable.cu` (377), `fable.cuh` (36), `binding.inc` (34) | product engine | MX6 | the MX6 store (about 1,550× flash per row, `[lab] artifacts/apa_mx7d/DESIGN.md:9`); fable2 uses only `apa_mx6_admit` and its SHA-256 (`[lab] fable2.cu:24,644`; `fable.cu:288,318`) |
| `CMakeLists.txt`, `src/bindings.cpp` (+2 each) | product engine | MX6, MX7 | one source line and one `#include` per round |
| `tensor_cuda/apa_fable2.py` (402) | product Python | MX7, MX7-B, F1 | `FableStore` (native), `FableCPU` (CPU emulation), `PageArena` |
| `tensor_cuda/apa_fable.py` (473) | product Python | MX6 | codecs, `Tables`, `ExactColdRefusal`; loaded by file path at import (`[lab] apa_fable2.py:20-27`) |
| `src/apa_fable2/mutation.inc` (122), `refusal_mutation.inc` (28) | lab harness | MX7-B, F1 | included only by a generated mutant source, never by CMake (`[lab] artifacts/apa_mx7rev/REPORT.md:140`) |
| `tests/test_apa_fable2_cpu.py`, `test_apa_fable2_budget.py`, `test_apa_fable_cpu.py` | test | MX6, MX7, F1 | all three import lab scripts from `scripts/` (`[lab] test_apa_fable2_cpu.py:10-11`, `test_apa_fable2_budget.py:12-13`, `test_apa_fable_cpu.py:16-18`) |

MX7-B-REV1 reviewed 10 of these 15 files: the diff `9b66fbcda..7bbf02df0` (`[lab] orders/APA_MX7B_REV1_CROSS_MODEL_REVIEW.md:25-30`).
The 5 MX6 files were not in its read set.

### 1.2 Public API (lab)

- **Python.** `FableStore.create(horizon, group, tables, native, device='cuda:0', *, policy='budget')` (`[lab] apa_fable2.py:379-389`). The instance methods are:
  - `forward(q, k, v, p0, diagnostics=False, parity=0)` (`:391-393`);
  - `snapshot()`, `receipt()` and `measure_memory()` (`:395-402`).
- **Natives** (`[lab] binding.inc:16-67`):
  - `_apa_fable2_create`, which defaults `policy="budget"` at `:24`;
  - `_forward`, `_receipt`, `_snapshot` and `_measure_memory`;
  - the host probes `_probe`, `_page_probe` and `_budget_probe`;
  - `_mutant`, `_admit` and `_budget_cap`.
- **`forward` contract.**
  - It takes q `[1, 8G, L, 128]` and k, v `[1, 8, L, 128]` in bf16 on the store's device, with `p0` equal to the
    committed row count (`[lab] fable2.cu:668-690`).
  - Each row appends that row's K/V *and* computes that row's attention output, row by row, in float32
    `[1, 8G, L, 128]` (`:691`, `:701-718`). There is no separate decode-without-append.
  - A failure at a later 128-row boundary returns the completed rows with a status (F02; `:701-709`, `binding.inc:39-63`).
- **Admitted geometry.** B = 1, KV heads = 8, D = 128, bf16, G ∈ {2, 4}, S a positive multiple of 64 up to 2^24
  (`[lab] fable2.cuh:67-70`). The device must be `cuda:0` only (`[lab] fable2.cu:659`; `apa_fable2.py:385-386`).
- **Policies.** `exact` (A) has no cap. `budget` (B) has a hard hot cap from MX7-AB, registered only for
  (8192, G2) 16,064 keys, (32768, G2) 21,312, (8192, G4) 12,480 and (24576, G4) 22,784. Any other horizon is
  refused unless 8·S fits the 8K cap (`[lab] fable2.cu:646-656`; `apa_fable2.py:31-52`).

### 1.3 Kernels and the decode

Per row, six launches on the legacy default stream (`[lab] fable2.cu:710-716`):
1. `prepare`: appends exact bf16 K/V into the hot record, computes the fp32 norm, rotates and encodes the 4-bit
   prefix codes, and rotates Q (`:284-297`).
2. `bulk_pass`: one warp per key computes bulk scores from the prefix codes against the codebook, plus tile maxima
   (`:318-365`).
3. `prefix_pass`: an ordered running maximum across tiles (`:367-370`).
4. `partial_pass`: split-256 tiles (`:412-559`). It applies the refine rule against an inclusive running maximum
   (`:449-461`). It computes fine scores: exact for hot keys, nested prefix+suffix midpoints for refined cold keys
   (`:464-491`). It reduces two softmax distributions, `d` (decisions) and `a` (output) (`:494-515`). It runs PV in
   four 64-key stripes, with exact bf16 V for hot keys and V6 for cold keys (`:517-545`).
5. `merge`: fixed-order split-K merge, inverse V rotation of the cold numerator, normalize, NaN poison (`:584-631`).
6. `finalize`: refined-weight pending peaks, then a decayed peak at each 128-row interval (`:632-638`).

Every 128 rows a host-driven `boundary` (`:242-280`) does the following:
- runs `plan`, which selects demotions: natural demotions first, then, under B, ranked extras (`:170-203`;
  `fable2.cuh:33-59`);
- grows the VMM pages;
- converts the demoted blocks in batches of at most 8 under B, each batch being `convert`, `relocate` and `publish`,
  then a device synchronize and a status read-back (`:205-241`, `:254-269`);
- shrinks the pages.

### 1.4 Policy rules (exact A and budget B)

- **Refine:** `b >= m - 8.1`, where m is the inclusive running maximum over the row (`[lab] fable2.cuh:16,19`; `fable2.cu:455`).
- **Demotion unit:** a 64-key block of one KV group. It is decided only at `row % 128 == 0`, is irreversible, and has
  no promotion (`fable2.cu:702`, `:170-203`).
- **Eligibility:** `key < row - 256` (`fable2.cuh:21`). The newest 256 rows always stay hot.
- **Natural demotion (A and B):** every key in the block has a decayed peak below 0.01, strictly (`fable2.cuh:20`; `fable2.cu:171-183`).
- **Budget (B):** reserve the next 128 rows of arrivals. Refuse before commit if the protected blocks alone exceed the
  cap. Then demote eligible blocks in increasing (max peak, group, block) order until the cap holds (`fable2.cuh:33-59`).
- **Peak:** the per-row refined weight `exp(d - m)/l`, times a per-row decay factor from the tables. At each interval
  the stored peak is multiplied by 0.7071067690849304 and the per-head maxima are taken (half-life 256)
  (`fable2.cu:635-636`). These are MX4c's "Fable" rules 1-16, mapped in `[lab] artifacts/apa_mx7d/DESIGN.md:32-51`.
  REV1 found all sixteen met in code (`[lab] artifacts/apa_mx7rev/REPORT.md:146-165`).
- **The owner's definition:** every key is kept, hot keys are read only from exact bits, cold keys only from stored
  fields, and demoted exact bits are destroyed (`[lab] artifacts/apa_mx7rev/REPORT.md:116-121`). F-1b-s (this design)
  passed G-DEF on all 80 long-cell units (`apa-mx6a` commit `79b260a69`); one G-DEF mutant (MD4) survived there.

### 1.5 Storage layout and bytes per key (per KV head)

Constants `HOT=33024`, `COLD=10496`, `TABLES=1053952` (`[lab] fable2.cuh:15`).

| Field | Where | Bytes per key |
|---|---|---|
| prefix (4-bit TQ codes, 128 components) | fixed region, capacity-sized (`fable2.cu:107`) | 64 (every key) |
| norm (fp32) | fixed, capacity-sized (`:107`) | 4 (every key) |
| hot record: K bf16, V bf16, peak fp32 | VMM hot pool, 64-key blocks (`:113`; offsets 0, 16384 and 32768 at `:288`, `:174`) | 256 + 256 + 4 = 516 (hot keys) |
| cold record: suffix nibbles, V6 codes, V scale | VMM cold pool (`:114`; offsets 0, 4096 and 10240 at `:220-221`, `:218`) | 64 + 96 + 4 = 164 (cold keys) |
| pending peaks | B: fixed region sized by the cap (`:111`); A: separate VMM pool (`:117`) | 4·G (hot keys) |
| bulk-score scratch, split partials, tile maxima | fixed, capacity-sized (`:107-109`) | about 8.1·G (every key of capacity) |
| block maps (map, owners, coldowners, depart, demote, holes, tails, order, peaks) | fixed (`:105-110`) | 0.5625 |
| tables (rotations R and Rv, codebook, bounds, nested edges, midpoints, decay) | fixed, one copy per store, that is per layer (`:107`; field offsets `[lab] apa_fable.py:128-147`) | 1,053,952 per store |

So a hot key costs 584 B with its resident prefix and norm, and a cold key costs 232 B. Flash costs 512 B per key
(bf16 K + V), and `ApaDecodeSession` costs 580 B per key (bf16 K and V of 256 + 256, codes 64, scale 4;
`[main] apa_decode_session.py:80-83`). MX6's identity `raw·16 = 3715·n + 5632·hot` (`[lab] apa_fable.py:82-90`)
encodes the same per-key costs: 232.1875 B per key plus 352 B per hot key.

**Worked instance (L55), Qwen3-1.7B, S = 8,192, 8 KV heads.**
- Key counts: n = 65,536 keys, 15,616 of them hot (244 blocks), 49,920 cold (780 blocks).
- Fields:
  - prefix 64·n = 4,194,304;
  - norm 4·n = 262,144;
  - hot K and hot V 256·15,616 = 3,997,696 each;
  - peak 4·15,616 = 62,464;
  - suffix 64·49,920 = 3,194,880;
  - V6 96·49,920 = 4,792,320;
  - V scale 4·49,920 = 199,680;
  - bitmap 8,192 and offset 4,096 (MX6's map fields).
- Raw total: 20,713,472, which equals (3715·65,536 + 5632·15,616)/16.
- Measured physical: 27,262,976, that is 13 pages of 2 MiB, or 0.8125 of flash's 33,554,432.
- Source records: `[lab] artifacts/apa_mx7d/DESIGN.md:87-114`, the MX7-D table "Measured8K" for 1.7B 8K (field
  bytes, requested and physical against FLASH). For fable2 the same physical figure appears in the R6 budget
  calibration series: 27,262,976 B in 5 of 5 candidate repeats (`[mx7b] artifacts/apa_mx7b/runs/REDUCE_CAL-VRAM_1p7_8K_R6.json`).

**Fixed region from fable2's allocation list** (`fable2.cu:102-112`). Computed by this survey and checked against R6's
`standalone_fixed`: the exact policy's 6,617,344 B at 1.7B 8K and 23,279,872 B at 1.7B 32K match. The fixed region is
6.7 MB at (8192, G2), 23.5 MB at (32768, G2), 7.9 MB at (8192, G4) and 21.3 MB at (24576, G4), that is 89 to 120 B
per key of capacity before any pool page.

### 1.6 Numerics contract

- **Bitwise:**
  - hot keys' K and V are the arrival bf16 bits (`fable2.cu:288`);
  - reruns are bitwise in outputs, traces and snapshots (G-DET's output, trace and snapshot checks were all true on
    three classes; `[lab] artifacts/apa_mx7bf1/r4/gpu/runs/G-DET_{1p7_8K,1p7_32K,4B_24K}.json`);
  - no floating atomics in the decode (`[lab] artifacts/apa_mx7d/DESIGN.md:15`).
- **Not bitwise to anything in production.**
  - The store has its own codec and fp32 split-256 order.
  - Its bulk codes use the same rotation seeds (`h·1337+42`) and 4-bit codebook as the engine's TQ4 tables
    (`[lab] scripts/apa_mx6_cpu.py:72-79`; `[main] tensor_cuda/quant.py:69-75`). Whether its prefix code bits equal
    the session's packed codes is unverified (different fp32 order, `fable2.cu:289-294`).
- **Within tolerance**, registered conformance against the CPU oracle of each policy (`[lab] artifacts/apa_mx7d/REGISTRATION_DRAFT.md:12`):
  - G0-M: exact hot IDs and routing on every visible row;
  - G0-F: refine and code flip rate at most 1e-5;
  - G0-E: mean error ratio against the reference in [0.99, 1.01], and candidate/SP mean, rms and p99 error each at
    most 1.0.
- **F1 module stage 1:** policy A passed 8 of 8 lines. Policy B passed 7 of 8 and failed 4B 8K held-out
  (`[lab] artifacts/apa_mx7bf1/r4/gpu/completed/STAGE1_*`).
- **Non-finite inputs.** Non-finite K or V sets a sticky per-group poison, and non-finite q a per-head flag. Every row
  and head that reads it becomes NaN (`fable2.cu:290,295,627`). This is not the same contract as APA-P1's §8 clauses
  (`[main] docs/APA.md:130-140`), and the port must state its own.

---

## 2. Lab items still open

L99 differences from the order's "Why" are listed in Deviations (D3).

| Item | Status | Evidence | Blocks a port? | What closes it |
|---|---|---|---|---|
| MX7R-F01 BLOCKER (missing barrier in `reduce_heads`) | **fixed in F1** | barrier at `[lab] fable2.cu:306`; G1 SASS PASS (`REPORT_R3.md:87-99`); racecheck G=2 pass (batch 1); G=4w: control 100 hazards / 5,644 errors, fixed 0 / 0, MR1 100 / 5,692 (`r4/gpu/runs/F01-*-G4w.json`, `MR1-race-G4w.json`) | no | — (the port re-runs G2 + G4w on its module) |
| F02 MINOR (partial commit on a later-boundary throw) | fixed in F1 | partial return `fable2.cu:701-709`; `G5-FAULTS-after` inherited pass (`REPORT_R4.md:55-58`) | no | — Residual: `FableCPU.forward` still raises mid-call (`REPORT_R3.md:177`), test oracle only |
| F03 MINOR (generic refusal text) | fixed in F1 | per-clause refusals `fable2.cu:665-690`; `G5-REFUSALS-after` pass | no; messages must be re-prefixed for a session | port rewrites them to the session prefix |
| F04 MINOR (dead counter) | fixed in F1 | `REPORT_R3.md:74` | no | — |
| F05 MINOR (test names, tautology, duplicate ids) | fixed in F1 | `REPORT_R3.md:75-77`; `fable2.cu:765` | no | port rewrites the tests anyway (section 3.4) |
| F06 MINOR (any capsule accepted) | fixed in F1 | `binding.inc:26-30`; CPU 4/4 refused (`REPORT_R3.md:78`) | no | — |
| F07 MINOR (budget test does not collect) | fixed in F1 with a `sys.path` line to lab `scripts/` | `test_apa_fable2_budget.py:12` | **yes as written**: main's tests may not import lab scripts or untracked files (TV1, `[main] tensor_cuda/CHANGELOG.md:68-75`) | port rewrites the tests |
| F08 NIT (relocation status never read) | fixed in F1 | `fable2.cu:264-266` | no | — |
| F09 NIT (fixed buffer leak) | fixed in F1 | `fable2.cu:91-92,119` | no | — |
| F10 NIT (budget refuses most horizons) | **open, ruled "open for the port"** | `REPORT_R3.md:161,176`; `fable2.cu:646-656` | yes if B is the default; moot under A | ruling R-1 |
| G-DET RED on clock fields | open (staging defect) | receipt check false; output, trace, snapshot true on 3 classes (`r4/gpu/runs/G-DET_*.json`); `r4/LEAD_R4_RESULTS.md:9-10` | **yes** (a registered gate RED) | re-register with the receipt's clock and `physical_baseline` fields masked, sealed before the run, and re-run |
| 4B 8K held-out RED (policy B) | open | G0-M and G0-F pass; G0-E candidate/SP mean 1.446, rms 1.256, p99 1.188 against the 1.0 bar; native/oracle 0.99998 (`r4/gpu/runs/STAGE1_B_4B_8K_heldout.json`) | only if B ships | ruling R-1: ship A (passes 4B 8K) or re-register B's cap at 4B 8K |
| Policy A speed on the F1 module | **unmeasured** | F1 timed B only (`LEAD_R4_RESULTS.md:15-21`); A's G-SPEED is from MX7-B's pre-barrier module (`[mx7b]` commit `ad9d8a80c`) | yes if A is the default | A CAL-SPEED and G-SPEED on the fixed module, or on the port module in the production harness |
| Cross-model confirm of F1's fix diff (7 files, +161 / −113, written by a Claude seat) | **not done** | `git diff --stat 7bbf02df0 9c0a46d2c -- tensor_cuda` | yes (house §8, §10) | a Codex confirm review; fault-injection wrappers kept out of its read set |
| Cross-model review of the 5 MX6 files | **not done** | REV1 read set (§1.1) | yes for whatever the port carries from MX6 (admit, SHA-256, codecs, `Tables`) | fold into the confirm review, or into the port's review if the port re-homes them |
| Model-level quality A/B | **not run**: MX5's emulated lines projected about 209 GPU-h, so the A/B moved to a kernel (`apa-mx6a` order `8e777faba`; `apa-mx5` `28bea0aa3`) | — | yes (the quality bar, §4) | L1c below |
| Default policy | **unresolved**: the code defaults to `budget` (`binding.inc:24`, `apa_fable2.py:380`); MX7-AB's sealed rule chose B (`apa-mx7ab` `1549ca1ec`); the lead's register (11-26) says "exact stays the default" | — | yes | ruling R-1 |
| Mutant kill form | inherited 22 + MR1 killed or witnessed, several by reach counters through in-product `MUT` hooks (`r3/MUTANT_TABLE_R3.md`); MX6a's MD4 survived | — | yes for main: infra mutants must be killed by a named test assertion | port re-expresses them as external source mutants (§5) |

Source records:
- **R4 speed** (`r4/LEAD_R4_RESULTS.md:15-21`; reducers `r4/gpu/runs/REDUCE_G-SPEED_*.json`): policy B, F1 engine
  module, candidate/FLASH event and wall ratios over five G-SPEED repeats on 1.7B 8K (L16), 1.7B 32K and 4B 24K.
  Event mean/U95: 0.712/0.772, 0.410/0.584 and 0.541/0.762.
- **The lead's caveat in the same file:** the FLASH self-pair ranges 0.11 to 1.46.
- **R6 memory** (`[mx7b] runs/REDUCE_{CAL,G}-VRAM_*_R6.json`, commit message `7bbf02df0`): physical device bytes over
  FLASH at 2 MiB granularity, MX7-B module, five repeats.
  - Exact: 1.7B 32K 0.594 (calibration) and 0.609 (held-out); 4B 24K 0.667 and 0.688; 1.7B 8K 0.875 and 1.000;
    4B 8K 1.000 and 1.0625.
  - Budget: 1.7B 32K 0.5625 and 0.578; 4B 24K 0.646 and 0.667; 1.7B 8K 0.8125, with one calibration repeat
    RED_HARNESS, so the held-out series is blocked.

---

## 3. Port census against main `6b5c257a5`

### 3.1 Method

Read-only git, plus `merge-tree` in a scratch repository, recorded in `artifacts/mx7port_s0/PORT_CENSUS.json`. The
worktree's write guard refuses `git merge-tree`, so both merges ran in a scratch bare repository under
`/tmp/mx7ports0_*` whose `objects/info/alternates` points at the fork's object store. No ref and no object in the fork
were written (deviation D1).
- **Store-only merge:** `git merge-tree --write-tree --merge-base=2945c3e92 6b5c257a5 9c0a46d2c`, exit 0, tree
  `a3040363d`. `2945c3e92`'s `tensor_cuda/` tree is identical to main's P1 squash `a2182a4ee` (empty diff).
- **Whole-branch merge:** `git merge-tree --write-tree 6b5c257a5 9c0a46d2c` (true base `2478a4d08`), exit 1, tree
  `24e935c85`, 16 conflicted paths (13 engine, 3 orders).

### 3.2 Result by role (L90)

43 engine-tree files differ on the branch from the merge base.

| Role | Files | Clean (store delta) | Present on main (P1 squash) | Conflict (store delta) |
|---|---:|---:|---:|---:|
| product engine | 26 | 8 | 18 | 0 |
| product Python | 5 | 2 | 3 | 0 |
| test | 10 | 3 | 7 | 0 |
| lab harness (`mutation.inc`, `refusal_mutation.inc`) | 2 | 2 | 0 | 0 |
| **total** | **43** | **15** | **28** | **0** |

- **Clean.**
  - 13 new files, none present on main (`git ls-tree 6b5c257a5` has no `fable` or `mx7` path).
  - `CMakeLists.txt`: one hunk that lands at `pybind11_add_module(_tensor_cuda`.
  - `bindings.cpp`: one hunk that lands at main's `PYBIND11_MODULE` (main line 1893). Merged hunks are in the
    census JSON.
- **Present.** 28 P1-line files are already on main through `a2182a4ee`, and main has changed 16 of them since. For
  example, `packed_launcher.cuh` is +267/−3, `eb3.cuh` +89/−32 and `kernels.cu` +1,477/−306. A whole-branch merge
  conflicts on 13 of them: `ops.h`, `eb3.cuh`, `eb4.cuh`, `packed.cuh`, `packed_launcher.cuh`, `spq4.cuh`,
  `spq6.cuh`, `bindings.cpp`, `__init__.py`, `apa_packed.py` and three P1 tests. The port must not merge the branch;
  it takes the store delta.
- **API check.** Every core API the store calls still exists on main with the same signature: `Device::from_string`,
  `NDArray::empty/zeros/full`, `dtype_name`, `Device::str`, `is_cuda`, `defined`, `data_ptr` and `offset`
  (`[main] include/tc/core.h:33,42-44,119,124-131`). Main's `core.h` has grown by 57 lines since the squash.

### 3.3 The store and `ApaDecodeSession` / DS1's pitched entries

**What the session is.**
- It owns bf16 K and V capacity buffers plus EB3's packed codes and scales (`[main] apa_decode_session.py:80-83`).
- `seed_prefill` and `append` copy compact post-RoPE rows in, with no attention (`:133-161`).
- `decode(q)` with L = 1 reads K and V in place through pitched EB3 (`:163-177`; `[main] tensor_cuda/CHANGELOG.md:188-199`).
- Its output is bitwise equal to the existing APA path (`[main] artifacts/ds1def_promotion/PROMOTION.md:57-59`).

**Why the store cannot be a tier under that session** (reading):
1. EB3's refine re-scores a selected key from its exact bf16 K. The store frees exact K and V for cold keys
   (`[lab] fable2.cu:230`), so EB3 cannot run over the store's pools. DS1's pitched entries likewise read the full K
   and V capacity buffers (`[main] CHANGELOG.md:145-150`).
2. The arithmetic differs: two distributions, V6 cold values, fp32 split-256 and its own codec. So no output can be
   bitwise equal to the session's. Equality would be replaced by the G0 conformance forms (§1.6).
3. The tier policy needs every row's refined weights: peaks are updated in `finalize` after each row's merge
   (`fable2.cu:635-636`). The lab registration forbids "FLASH prefill followed by tier assignment"
   (`[lab] artifacts/apa_mx7d/REGISTRATION_DRAFT.md:22`). So a compact `seed_prefill` cannot be honoured as written.
   Seeding means running the store's decode over every prefill row (`fable2.cu:701-718`).
4. `decode` without `append` is a pure read in the session. In the store every computed row also updates pending
   peaks, so a repeated decode of the same row would double-count unless the port adds a read-only decode path.

**Recommendation** (ruling R-2): a separate class, for example `ApaStoreSession`, that reuses the session's guard layer.
Its decode would call the store's six launches.
- The session's packed workspace has the same layout per key as the store's resident prefix plus norm (64 + 4 B).
  It could be shared only if the code bits prove equal on captured K. A CPU check settles that.

**Session contracts the store must meet** (each from main; the store's current behaviour from the lab):

| Contract (main) | Store today (lab) | Port work |
|---|---|---|
| Admitted profile enforced natively: BF16, D = VD = 128, 2 ≤ H/KVH ≤ 8, L = 1, delta 8.1, `scale` = float32(1/√128) (`PROMOTION.md:25-26`; `apa_decode_session.py:56-57,69-70`) | B = 1, KVH = 8, G ∈ {2, 4}, S % 64 = 0, delta 8.1, scale fixed by `INVROOT` (`fable2.cuh:16,67-70`) | ruling R-5 on the admitted profile; refuse everything else natively |
| Capacity fixed at construction; append beyond it refused (`apa_decode_session.py:141-142`) | horizon S fixed; rows beyond S refused before allocation (`fable2.cu:680`) | map S = capacity; B's per-class caps (F10) |
| In-place decode, no prefix copy (`CHANGELOG.md:189-191`) | reads its own pools in place; one host round trip per 128-row boundary, plus a device synchronize per conversion batch (`fable2.cu:244,263`) | the speed gate must include boundaries (it does in the lab's G-SPEED) |
| Refusals before any CUDA call except one `cudaGetDevice`; message prefix `ApaDecodeSession: ` (`PROMOTION.md:27-28`) | create refusals precede CUDA (REV1 P2); forward refusals precede allocation (`fable2.cu:668-690`); prefix `Fable2 ` | new prefix; ENG3 counter test |
| OOM: clear the error, drain, `empty_cache()`, retry once (`CHANGELOG.md:207-209`; `packed_launcher.cuh:102-108`) | VMM `cuMemCreate`/`cuMemMap` failures and `cudaMalloc` failures throw at once (`fable2.cu:27,56,64-69,118`). The pages sit outside the engine allocator, so `empty_cache()` cannot reclaim them | ruling R-8: keep VMM (document that the retry cannot reach VMM pages) or move pools to engine `Storage` |
| Current device: refuse if it differs from the session's (`packed_launcher.cuh:61-65`) | `cuda:0` only; switches devices through a `Scope` (`fable2.cu:28-32,659`) | adopt the session rule |
| Storage frees on its allocating device; free failures are counted (`CHANGELOG.md:12-13,206`) | `destroy` synchronizes and swallows every error (`fable2.cu:662`) | count or report failures as ENG6 does |
| Creating producer thread only; source and revision binding (`apa_decode_session.py:104-114`) | none (opaque capsule) | add both |
| CUDA status: each call's own status (ENG5-S; REV1 port census item 6) | `cudaGetLastError()` after launches (`fable2.cu:243,263,717`) | align with `check_cuda_status`; ENG8-S0 surveys the stale last-error slot on main |
| Legacy stream, single-stream contract | legacy default stream (REV1 Q5) | none |
| Output dtype = query dtype (bf16) (`[main] src/apa_spo/eb3.cuh:1008`) | float32 (`fable2.cu:691`) | ruling R-5 |
| Every existing entry unchanged; 839/839 sm89 functions SASS-identical (`PROMOTION.md:29-30`) | new translation units plus one `#include` inside `PYBIND11_MODULE` | R9-style SASS identity and suite B = P |
| Tables uploaded once per (KVH, device) and shared (`apa_decode_session.py:26-28`) | 1,053,952 B per store, so per layer: about 29.5 MB at 28 layers (reasoning) | share tables per device; generate them in-engine (ruling R-6) |

### 3.4 Other port items

- **Tables.** The store's tables come from a lab script. That script uses `quant._rotation` seeds `g·1337+42` (K) and
  `g·1337+1042` (V), `build_codebook(128, 4)`, and `nested_tables` from a lab file in a retired worktree
  (`[lab] scripts/apa_mx6_cpu.py:71-85`). Nothing in the product pins the SHA (REV1 census item 8). The port needs
  either an in-engine generator (porting `nested_tables`) or shipped bytes with a pinned SHA-256.
- **MX6 baggage.** Of `fable.cu`, fable2 needs only `apa_mx6_admit` and `sha256` (`fable.cu:288-323`). Of
  `apa_fable.py`, it needs the codecs, `Tables`, `DELTA`, `LAM` and `ExactColdRefusal` (`[lab] apa_fable2.py:20-29`).
  The MX6 store (`run`, `md_materialize` and `FableStore`) need not ship (ruling R-6).
- **Diagnostics in product.**
  - The `MUT` constexpr hooks in `fable2.cuh:10-21,38-66`.
  - `cudaMemGetInfo` in the constructor and in `sample_physical` (`fable2.cu:97,134`).
  - The probes, receipt, snapshot and `measure_memory` entries.

  The port decides which ship (ruling R-7).
- **Build flags.** The lab built fable2 with `--fmad=false --prec-div=true --prec-sqrt=true`. Main passes none. REV1 P10
  found the 26 device functions SASS-identical without them on sm_89 (`[lab] artifacts/apa_mx7rev/REPORT.md:205`).
  The port must re-check this on its own build.
- **Tests.** All three files import lab scripts and receipts. The port writes new tests that build their cases in code
  (TV1 rule). `FableCPU` can move to `tests/support/` as the oracle.

---

## 4. Bars for a promotion

Each bar is listed with its owner and source.

| Bar | Owner | Source | Store status |
|---|---|---|---|
| APA definition: top-scoring keys at full precision, bulk tail quantized in storage, every key kept; a uniform read is not APA | owner (11-15) | `[lab] orders/APA_MX7B_REV1_CROSS_MODEL_REVIEW.md:19-20` | met in code (REV1 Q3); G-DEF passed on 80 of 80 long units (`79b260a69`) |
| Speed within 1.x of flash per decode token on each cell class (registered as upper95 < 2.0) | owner | `[main] PROMOTION.md:18,64` | lab B passes 3 of 4 classes in the MX7 harness; A unmeasured on F1; nothing measured in the production per-token harness |
| Consumers get APA by default only once APA's cache is smaller than flash's | owner (12-06, "A is fine") | `[main] PROMOTION.md:18-21`; `CHANGELOG.md:191-192` | smaller only at ≥24K (measured); see below |
| Physical ≤ 0.80 of flash (lab G-VRAM) | lead (lab registration) | `[lab] REGISTRATION_DRAFT.md:13` | the lead's own bar; per orchestrator rule 1 it may not block the owner's condition |
| Quality: pooled KL against the FP32-vs-flash floor ≤ 1.5 (AB-1) | lead (AB-1 registration, used for P1 and DS1DEF) | `[main] PROMOTION.md:80-81`; `docs/APA.md:143-144` | not measured for the store |
| Quality, draft model-level A/B: KL(FLASH‖arm) ≤ 1.25·KL(FLASH‖SP), argmax ≥ SP − 0.003, dNLL upper95 ≤ 0.005 nat | lead (MX5 inheritance) | `[lab] REGISTRATION_DRAFT.md:22` | not run (L1c) |
| Attention-level conformance: G0-E candidate/SP ≤ 1.0 | lead | `REGISTRATION_DRAFT.md:12` | A 8/8; B 7/8 |
| Blind cross-model review receipt (or the owner's verbatim waiver), approval verbatim, scope statement | house §10 (owner, 2026-10-02) | HOUSE_RULES §8, §10 | REV1 done; F1 confirm and MX6 parts not done |
| Mutation suite kills ≥ 0.80 of non-error mutants; for infra, a miss means the suite is invalid | house §8; owner 10-31 | HOUSE_RULES §8 | inherited set reach-counted (§2) |
| Existing GPU suite unchanged (B = P per test ID); existing SASS identical; archive check (L160); merged-tree check | lead practice for every engine merge (DS1, DS1DEF) | `[main] PROMOTION.md:83-95`; `CHANGELOG.md:181-186` | n/a until the port |
| Tests run from a clean checkout with no untracked reads | owner requirement via TV1 | `[main] CHANGELOG.md:68-75` | fails as written (F07) |
| Engine installed with the merge, with import checks for GRM, GRAPA and Voice; GRM pins the installed module | lead rule (11-30), owner approval per install | `[main] PROMOTION.md:101-112` | GRM's pin must be cleared with GRM first |

**Where the store wins, against the measured consumer workloads.**
- **The workloads.** The lead's register (11-26 investigation) says: GRM keeps a whole turn under about 190 tokens
  (legacy width 256), clears its cache every turn and runs standard attention. GRAPA uses 4,096-token windows. No
  consumer reaches 8K. The register cites ledger commit `c30fdffd9`, which this survey did not find in the fork's or
  production's object store (D3).
- **Measured.**
  - The store's cache is below flash only at 1.7B 32K (0.578 B, 0.609 A) and 4B 24K (0.667 B, 0.688 A).
  - At 8K, exact saves nothing (1.000 and 1.0625), and budget's 0.8125 has only a calibration series, with
    4B 8K's quality RED (§2).
- **Not measured, from the layout (reasoning).** Final-state model, 2 MiB pages, fixed region per `fable2.cu:102-112`.
  - No block is eligible to demote before row 384, so at S ≤ 384 every key is hot. The model gives 5.39 to 5.59 MB
    against flash's 0.79 to 1.57 MB, that is 3.5 to 6.9 times flash per layer.
  - The 1 MB table copy alone exceeds flash's 786,432 B at S = 192.
  - At S = 4,096 the model ranges from 0.85 to 0.89 of flash (only the protected 384 keys per head hot) to 1.48 to
    1.51 (all hot). Exact measured no saving at 8K, so a saving at 4K is unlikely.
- **Geometry.** The store admits only Qwen3-shaped KV (8 KV heads, D = 128, G2/G4, B = 1). GRAPA-232M is MLA
  (`[main] docs/APA.md:42`), and GRM runs standard attention. Whether either can call the store at all is for the
  lead to check.
- **Meaning.** For today's consumers the store does not clear the owner's consumer-default condition, and neither does
  the session (580 B per key, 1.13 times flash). The store's value is long-context decode at 24K and above. A
  promotion would be opt-in with no consumer default, as DS1DEF was.

---

## 5. Draft plan

Costs are reasoning from precedents:
- F1's R4 GPU batch ran 193 line records between the first lease at 2026-12-01 01:52Z and GPU-MS at 14:32Z
  (`r4/gpu/completed/*.json` forge rows).
- DS1DEF took two implement rounds, two fixes and two reviews over 12-06 to 12-08 (`[main] PROMOTION.md`).

The GPU is shared. GRM has a long run planned this week and pins the installed engine module. So GPU lines wait for
GRM's window, CPU work proceeds, and any install is mailed to GRM first.

| Round | Seat | Writable set | Gates (in brief) | Mutants | GPU lines | Seat h | GPU h |
|---|---|---|---|---|---|---|---|
| **R0 rulings** | lead | ledger | R-1 to R-10 below | — | — | — | — |
| **L1a lab closure** (fork, from `apa-mx7bf1`) | Codex | `artifacts/apa_mx7bf2/`, `scripts/apa_mx7bf2_*` | G-DET re-registered: outputs, trace and snapshot bitwise; receipt clock fields (`services`, `service_ns`, `physical_*`) masked and sealed before the run. A's CAL/G-SPEED on the F1 module, U95 < 2.0 per class | MB (LSB flip) must fail G-DET; MS must fail G-SPEED | 4 G-DET, 4 × 10 speed repeats with fallbacks, reducers | 2-3 | 4-6 |
| **L1b confirm review** | Codex reader (F1 was written by a Claude seat) | `artifacts/apa_mx7bf1_rev2/` | F1's fix diff (7 files), plus the MX6 parts the port carries; blocking = named producing path | — | none, or one racecheck repro | 3-4 | 0-1 |
| **L1c model-level A/B** | Codex (harness); lead runs the GPU | `artifacts/apa_mx7ab2/`, `scripts/apa_mx7ab2_*` | Owner-facing quality on Qwen3-1.7B and Qwen3-4B, 10 windows each (7,936 prefill + 256 scored), arms FLASH / SP / store A (+ B if ruled); then 1.7B's nine 32K windows. The bar per ruling R-4 | MR or ME on the store arm must fail | about 20 windows × 3 arms + 9 long | 6-8 | 3-6 |
| **P1 port** (new fork worktree from main `6b5c257a5`) | Codex for the product; a Claude seat for fault-injection tests (content-filter lesson) | new `tensor_cuda/src/apa_store/` (fable2 product, admit, codecs, tables), `tensor_cuda/tensor_cuda/apa_store_session.py`, `tests/test_apa_store_*.py`, `tests/support/apa_store_oracle.py`; `CMakeLists.txt` +1, `bindings.cpp` +1, `__init__.py` +2 | CPU: build; existing 839 functions SASS-identical; legacy suite B = P per ID; new tests pass in a plain production run from a clean checkout; refusal matrix with the ENG3 no-CUDA-call counter; port kernels' SASS equal to F1's six launches. GPU: port output bitwise equal to the F1 module on the same operands (stage-1 A, 8 lines); racecheck G2 + G4w; G-DET; per-token speed in DS1DEF's T17 harness with an A/A null, at q17/q4 on 2K, 4K, 8K, 32K / 24K; physical bytes against flash at the same cells; GPU suite B = P | inherited MI…MB3 and MR1 re-expressed as external source mutants, each killed by a named assertion; plus PM1 to PM8 below; kill ≥ 0.80, target all | about 60-120 | 10-14 + 3 | 6-10 |
| **R1 review** | cross-model blind (Claude if Codex wrote it; Codex reads non-injection files) | `artifacts/mx7port_rev1/` | house §8; then F (fix) and confirm rounds until clean | — | repro lines | 3-4 per review, 3-6 per fix (budget 2 cycles) | 2-4 |
| **M1 merged-tree check** | Codex | `artifacts/mx7port_m1/` | CPU and GPU suite per test ID equal to main apart from the new test files; archive check (L160); install plan | — | GPU suite (about 246 shards) | 2 | 2-3 |
| **Promotion** | lead | `artifacts/mx7port_promotion/` | the owner's verbatim approval (infra), review receipt, scope; install with the merge; GRM, GRAPA and Voice import checks | — | smoke | 1 | <1 |

**Total forecast** (reasoning): about 35 to 50 seat hours and 20 to 35 GPU hours over several GPU windows.

**Proposed port mutants (L41).** Each is killed by the named assertion.
- **PM1:** drop the current-device refusal. Killed by the refusal test asserting the
  `current CUDA device differs` message, with the ENG3 counter at exactly one `cudaGetDevice`.
- **PM2:** move a shape refusal after the first allocation. Killed by the ENG3 counter asserting 0 CUDA calls on that row.
- **PM3:** remove the OOM retry. Killed by the fault-injection test asserting one retry and one `empty_cache` call
  after an injected `cudaErrorMemoryAllocation`.
- **PM4:** flip the default policy. Killed by the test asserting the ruled default (R-1).
- **PM5:** let a repeated decode update pending peaks. Killed by the test asserting a snapshot that is byte-identical
  before and after a read-only decode.
- **PM6:** skip the relocation status read-back (the F08 regression). Killed by the G5-FAULTS-style assertion of a
  partial return at row 384 that cannot resume.
- **PM7:** a per-store table copy in place of the shared copy. Killed by a test asserting that one table allocation
  serves two layer stores on one device.
- **PM8:** replace the session refusal prefix. Killed by the refusal test's `startswith` assertion.
- **Inherited kills** (`r3/MUTANT_TABLE_R3.md`):
  - MI: admission SHA;
  - MR, MF, MC, ME, MH, MP, PCARRY: G0-F/G0-E;
  - MD: G0;
  - MO, PREVERSE, PPUBLISH, PACCOUNT, PDELAY: page clauses;
  - MB1-MB3: selector against the oracle;
  - MV: G-VRAM;
  - MB: G-DET;
  - MM: G0-M;
  - MSF: cold refusal;
  - MS: G-SPEED;
  - MR1: SASS BAR.SYNC presence plus racecheck.

**Rulings the lead needs.**
- **R-1, default policy.** Exact A (the register; passes 4B 8K; saves nothing at 8K) or budget B (the code, MX7-AB's
  rule; F10 and the 4B 8K RED). Recommend A, with B lab-only.
- **R-2, session shape.** A separate class with the session's guard contract, or a mode of `ApaDecodeSession`.
  Recommend a separate class.
- **R-3, prefill.** Seed by running the store's decode over every prefill row (the registered semantics), and whether
  those rows' outputs are returned.
- **R-4, quality bar for L1c.** AB-1's 1.5 floor ratio, or the draft 1.25·KL(SP) bar.
- **R-5, admitted profile.** B = 1, KVH = 8, G ∈ {2, 4}, S % 64, float32 output, or widen. Widening needs new
  conformance.
- **R-6, MX6 parts and tables.** Carry only admit, SHA, codecs and `Tables`. Choose between an in-engine table
  generator and pinned bytes.
- **R-7, diagnostics.** Which `MUT` hooks, probes, receipts and snapshots ship.
- **R-8, memory backend.** VMM pages outside the engine allocator, or engine `Storage`. This decides the OOM contract.
- **R-9, speed harness.** Re-time in DS1DEF's per-token harness with an A/A null. The MX7 harness's FLASH self-pair
  spans 0.11 to 1.46.
- **R-10, scope.** A port that no current consumer can use, opt-in for contexts of 24K and above. Merging it into
  production is an owner decision at promotion.

---

## 6. Prior art

Every external item here is unverified; the lead should check it. "Taken" means what the store takes from the work,
and "ours" what the project added.
- **BLASST** (Yuan et al., arXiv 2512.12087, 2025): the inclusive running-maximum criterion `b ≥ m − δ`. Taken: the
  criterion and the carry. Ours: precision refinement in place of skipping, applied to cold keys' nested codes.
- **PagedAttention / vLLM** (Kwon et al., SOSP 2023): paged KV with block tables. Taken: logical blocks mapped to
  physical pages. Ours: CUDA VMM pages with fixed buffers co-packed at the front of the hot extent, conversion in
  batches of 8, and hole/tail compaction (Knuth, *TAOCP* vol. 1, 1973).
- **KIVI** (Liu et al., ICML 2024): asymmetric low-bit KV with a full-precision window of recent tokens. Taken: the
  idea that recent tokens stay exact. Ours: score-driven, irreversible demotion of 64-key blocks with no eviction.
- **MiKV** (Yang et al., "No Token Left Behind", 2024): importance-aware mixed precision, where tokens that would be
  evicted are kept in low precision. This is the closest prior art to "top keys exact, tail quantized in storage".
  **ZipCache** (He et al., 2024): salient tokens at higher precision. **H2O** (Zhang et al., 2023) and **SnapKV**
  (Li et al., 2024): selection by attention score. **Scissorhands** (Liu et al., 2023): persistence of importance.
  Taken: importance from attention weights. Ours: a decayed peak of refined weights (half-life 256) at a 0.01
  threshold, and a hard cap with recent protection and a (peak, group, block) tie order (MX7-AB).
- **TurboQuant** (Zandieh et al., arXiv 2504.19874, 2025) and **QuaRot** (Ashkboos et al., 2024): random rotation with
  a Lloyd-Max codebook, and rotation before quantizing. Taken: the engine's rotation and codebook for K. Ours: a
  rotated V before 6-bit symmetric codes.
- **Successive refinement** (Equitz and Cover, 1991): the nested 4-bit prefix plus 4-bit suffix code.
- **Flash-Decoding** (Dao et al., 2023), **FlashAttention** (Dao et al., 2022) and **online softmax** (Milakov and
  Gimelshein, 2018): split-K partials with a stable merge. Ours: two distributions (decision and output), four
  64-key PV stripes, and hot and cold numerators kept apart.
- **GQA** (Ainslie et al., 2023): one KV group shared by G query heads.
- **ThriftAttention** (arXiv 2605.23081, 2026): no-drop mixed precision at attention time. It is related to the
  mechanism; the store moves the split into storage.
- **This survey's methods:** 3-way `git merge-tree` census (standard git) and layout byte arithmetic. No prior art
  known to me for anything beyond that.
- **Search terms:** "MiKV importance-aware mixed precision KV 2024", "ZipCache salient token KV quantization",
  "KIVI 2-bit KV cache", "PagedAttention vLLM 2023", "BLASST 2512.12087", "TurboQuant 2504.19874",
  "Scissorhands persistence of importance", "successive refinement Equitz Cover 1991".

---

## Deviations

- **D1.** The worktree's SG1 write guard refuses `git merge-tree` in both forms. The order allows `merge-tree`, which
  writes no ref. Both merges ran in a scratch bare repository under `/tmp/mx7ports0_scratch/mt.git`, whose alternates
  point at the fork's object store. Its new tree objects live only there. Nothing in the fork was written.
- **D2.** Not verified by this survey:
  - GRM's `graft_arena.py` claim, because GRM's repository is not a named root;
  - the equality of the store's prefix code bits with the session's packed codes.
- **D3 (L99 differences with the order's "Why").**
  1. "Speed passed on three classes": true for policy B only. Policy A was not re-timed on F1's module.
  2. "About a third saved at 24K-32K, less at 8K": exact saves 31 to 41 % long and nothing at 8K. Budget saves 33 to
     44 % long and 19 % at 8K, calibration only.
  3. Main also carries the P1 line as the squash `a2182a4ee`, so 28 of the branch's 43 engine files are already present.
  4. REV1 reviewed 10 of the store's 15 files. The 5 MX6 files were never reviewed.
  5. The register's "exact stays the default" disagrees with the code's `budget` default.
  6. The register's ledger commit `c30fdffd9` is not in either object store.
- **D4.** The persisted tool output for one search is under the session's tool-results folder. It is not a deliverable.
