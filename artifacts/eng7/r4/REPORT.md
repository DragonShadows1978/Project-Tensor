# ENG7-PX Amendment 3 — host seat PASS

H1 passed **261 of 261 site checks across 20 lines**. G0 recorded the registered exit **78 on all 20 re-staged lines**. G6 passed. The 193 other commands and their pinned inputs match round 3. GPU acceptance is pending the lead's 18 mixed and two suite runs. [H1](HARNESS_HOST_CHECK_A3.json) · [G0 and input comparison](G0_A3.json) · [G6](G6_STATUS.txt)

## Harness changes

| Finding | Fix and evidence |
|---|---|
| A3.1 mixed control and M04 baseline | The A3 mixed path reads `artifacts/eng7/r3/device/<arm>/gpu/positive_float32/result.json` and requires `CONTROL_DETECTED`. M04 matches the corresponding B mixed result. It reuses the round-3 workload and PX1 comparator. The failed B smoke left an empty line directory. A3 can use that directory and still creates the saved-output directory and receipts exclusively. [Path and contracts](../../../scripts/eng7_a3.py#L105) · [Mixed step](../../../scripts/eng7_a3.py#L163) |
| A3.2 ordering and refusal | The launcher checks result prerequisites before dispatch and reports the exact missing file and producer. The step rechecks them before use. P's suite also requires B's completed per-ID result. Seven CPU refusal probes returned exit 1 with no dispatcher output. The registered dry environment logs the refusal and still obtains dispatcher's exit 78 without a lease. [Launch check](../../../scripts/eng7_a3.py#L271) · [Refusal transcripts](G0_A3.json) |
| A3.3 suite lease check and PATH | The launcher pins the dispatcher, interpreter, wrappers and checker at staging. The suite starts the pinned absolute checker inside bubblewrap, verifies its digest there and requires a held lease before engine import. The checker path comes from the staging pin file. [Pinning](../../../scripts/eng7_a3.py#L69) · [Namespace](../../../scripts/eng7_a3.py#L203) · [Suite check](../../../scripts/eng7_suite.py#L23) · [Pins](PINS_A3.json) |
| A3.4 host proof | The CPU harness enters both affected paths through `eng7_cpu_gate.py H1`. It prepares all seven seeded cases per mixed line and stops at the blend boundary. It prepares both G4 invocations inside CPU bubblewrap up to engine loading. The same real checker returned exit 3, `FORGE_GPU_LEASE is not set`, in both namespaces with `PATH=/usr/bin:/bin`. [CPU entry](../../../scripts/eng7_cpu_gate.py#L75) · [Full call-site census](OPERAND_CALL_CENSUS_A3.md) · [H1 receipt](HARNESS_HOST_CHECK_A3.json) |

The original B control read reproduced `FileNotFoundError`. On this host the B export's PX1 artifact directory was a symlink into B's device directory. The prerequisite was absent through both spellings at reproduction. At H1, all three positive controls existed and gave `CONTROL_DETECTED`. The bare checker separately reproduced `FileNotFoundError: [Errno 2] No such file or directory: 'forge-gpu-lease-check'` with the restricted PATH. [Fault reproduction](FAULT_REPRO_A3.txt)

| H1 step | Lines | Passing rows | Observed dependencies |
|---|---:|---:|---|
| Mixed | 18 | 222/222 | 18 successful positive-control reads and six B mixed results mapped to their producer lines. |
| Suite | 2 | 39/39 | Both nested lease executables resolved. P's B result mapped to `eng7-G4-B`. |

## Re-staging and dependencies

| Lines | `after` | Dry exits |
|---|---|---:|
| `eng7-B-mixed-<key>` | `eng7-B-positive_float32` | 6 × 78 |
| `eng7-P-mixed-<key>` | `eng7-positive_float32` | 6 × 78 |
| `eng7-M04-mixed-<key>` | `eng7-M04-positive_float32`, `eng7-B-mixed-<key>` | 6 × 78 |
| `eng7-G4-B` | `[]` | 78 |
| `eng7-G4-P` | `eng7-G4-B` | 78 |

The six keys are `legacy_float32`, `legacy_bfloat16`, `legacy_float16`, `legacy-sink_float32`, `legacy-sink_bfloat16` and `legacy-sink_float16`. The new manifest records each actual command, lease command, prior verdict and `after` list. Every re-staged line reads the A3 launcher and its pin file. The suite lines also read the new staged suite and its staged tool pins. The changed suite source feeds those staged suites and the historical G1 and G4 CPU entry. The prior G1 and G4 CPU results were carried forward. H1 alone reads the new host-check module through the CPU harness entry. The legacy bind action can also copy the suite source. [Final manifest](GPU_LINES.json) · [L118 per-line input list](G0_A3.json)

The affected commands have a dedicated A3 entry because the round-3 launcher and step are shared with the 193 concurrent lines. The 193 retain their round-3 commands, dry receipts, operands, builds and verdicts. Their `after` metadata describes existing dependencies. The shared launcher, step, A02 and A04 helpers, witness copies, round-3 manifest, build receipts and patches were compared byte for byte against the round-3 Git blobs. The tracked product diff from `8ffb84047` is empty. [Manifest and input comparison](G0_A3.json) · [G6 inventory](G6_STATUS.txt)

## Deviations and scope

Two of three script repairs were used. The first H1 attempt failed on 12 rows with `ValueError: wrong A04 operand or module binding` after the single host process cached B's registry. The CPU entry now isolates that import per line. The preliminary suite exposed a selectable checker path on its standalone CLI. The final suite sources its checker exclusively from the staging pins and checks its hash. The preliminary pin file, manifest, H1 receipt and staged harness were moved intact to `/tmp/eng7_scratch/r4/preliminary/`. The initial read-only discovery commands used the tool bound without a shell timeout. All gate commands used a shell timeout and hid CUDA. No product edits, GPU operations, git writes or deletions were performed. [Ledger](LEDGER.md) · [Instruments](preflight_L01_A3.txt) · [File dispositions](G6_STATUS.txt)

The lead can repeat H1 on its archive using the pinned ENG7 scratch exports and staged files. From that archive's root, set `CUDA_VISIBLE_DEVICES=`, `FORGE_GPU_DRY_RUN=1`, `FORGE_GPU_RUN_LOG=/tmp/eng7_scratch/forge.log` and `TMPDIR=/tmp/eng7_scratch`, then run `timeout 1800 nice -n 19 python3 -B -P scripts/eng7_cpu_gate.py H1 /tmp/eng7_scratch/r4/H1_L160.json`. Absent device results in the archive are checked against their registered producers.

## Prior art

PX1-R1 and ENG7 A1 (2026) supply the fixtures and saved-word comparison. ENG6 (2026) supplies the chunked per-ID suite. SystemOps GW6 and GW8 (2026) supply the held-lease contract. POSIX make (IEEE Std 1003.1-2017) supplies explicit prerequisite ordering. A3 maps prerequisites to the real device results, pins the executables and checks their resolution through the CPU entry. External citation unverified — lead to check “POSIX.1-2017 make target prerequisites”.

## CHANGELOG

2026-12-01, ENG7-PX Amendment 3, commit pending lead review. Mixed A04 witnesses use explicit same-arm device controls and matching Build B baselines. Device suites run the staging-pinned lease checker inside bubblewrap. The affected staging records declare prerequisites and are checked by H1.
