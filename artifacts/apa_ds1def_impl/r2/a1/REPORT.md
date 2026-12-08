# APA-DS1DEF-I1 round 2 A1

**RED for live launch.** The new manifest and SHA256 sidecar are published. The rail comparison passed, and all 625 CPU launcher dry runs exited 78 with `would_start=true` and 40 seconds of budget above `--min`. The live step's `check_seal()` rejects the new digest because the existing `STAGED_AMENDMENT_01.json` binds the earlier harness correction to the original manifest. Live GPU timing is unverified. [Rail comparison](RAIL_DIFF.json) · [Dry-run receipts](DRY_RUN.jsonl) · [Seal check](SEAL_CHECK.log)

Manifest SHA256 `d7bcc7314ab65078aa3c6c811f123753efecbed728ff7f88fced0837f1968128`. The checker compared against the lead's original seal, `57240774509b8536859cf96d5ee1898f1f5e193539d3f205bc0defd3ea4cba13`. It verified the four authorized rail positions, every other row field and argv element, line order, all other top-level values and 37 other script pins. The register pin moved from `875a5161…` to `c3f71d86…` and the manifest records HEAD `ac2bc1ca8ca5d77904743b5191e10d29644683c3`. [SHA256 sidecar](../STAGED_MANIFEST.sha256) · [Mechanical check](RAIL_CHECK.log)

## Rails and totals

Each line uses `T = max(registered timeout, ceil(2 × est) + 60)`, with outer timeout, `limit_s` and `--min` all equal to `T`, and `--max` equal to `T + 40`. Every row changed at least one rail. The censused G6 path stages zero `cost` rows. [Register](../../../../scripts/apa_ds1def_register.py#L153) · [Per-line old and new values](RAIL_DIFF.json)

| Step | Lines | Σ est (s) | Σ T (s) | T changed |
|---|---:|---:|---:|---:|
| identity | 3 | 231.00 | 1,440 | 0 |
| pitch | 37 | 3,996.55 | 14,889 | 13 |
| mutant | 4 | 90.00 | 798 | 3 |
| contract | 4 | 229.12 | 1,780 | 1 |
| copy | 5 | 455.00 | 2,400 | 0 |
| speed | 60 | 11,172.00 | 36,312 | 12 |
| quality | 20 | 4,190.00 | 10,565 | 11 |
| suite | 492 | 2,831.16 | 231,240 | 0 |
| **Total** | **625** | **23,194.83** | **299,424** | **40** |

The largest `T` is 1,026 seconds on `speed-q17-32768-01` through `-12`. All 12 use the cell's measured r15 maximum of 483 seconds at block `-11`. The prior timeout on `pitch-03` was 85 seconds. Its three-arm estimate is 130 seconds and its new `T` is 320 seconds. [Per-line bases and arm counts](ESTIMATES.json)

## Estimate sources

R15 whole-line times use runner `end - start` for matching completed runs, grouped by model and context where present. Model/window keys use the exact window index. Speed uses the maximum over the 12 blocks in each model/context. Each r15 receipt includes the actual runner line and the step script location that establishes the arm count. The estimates use A1's arm-count scaling and preserve the measured time precision for the rail calculation. [DS1 r15 runner](../../../../../tensor_fork_apa_wt_ds1port/lead/r15_queue/RUNNER_R15.jsonl) · [DS1 arm dispatch](../../../../../tensor_fork_apa_wt_ds1port/scripts/apa_ds1port_step.py#L169) · [Estimate table](ESTIMATES.json)

| DS1DEF line family | Timing basis |
|---|---|
| identity | DS1 r15 aggregate `identity`, 77 s for two arms, as a proxy for each split row. |
| pitch keys 01–10 | A1's T16 run 2 fit with each `GEOMETRIES` H and S, evaluated for three arms. |
| pitch distinct | DS1 r15 `distinct` shares the two geometries. Its 23 s for two arms scales to 34.5 s for three. |
| pitch nonfinite | Original 85 s timeout. A timing receipt for the seven-scenario worker was unavailable. |
| pitch model/context | Matching DS1 r15 `logit-cell`, scaled from two to three arms. |
| pitch model/window | Matching DS1 r15 `logit-window`, scaled from two to three arms. |
| mutant MD1, MD4, MD5 | DS1 r15 `distinct` geometry proxy with two arms in each line. |
| mutant MD7 | DS1 r15 `copy` for `q17/2048`, scaled from four arms to one. |
| contract 01 | Original 175 s timeout. A timing receipt for the session lifecycle worker was unavailable. |
| contract 02 | DS1 r15 `status` runs the same test file. Both lines have two arms. |
| contract 03 and 04 | DS1 `tickets-r7` combined pytest group, 7.96 s on B_hooks plus 7.60 s on P_hooks. Each DS1DEF line runs a subset. |
| copy | Matching DS1 r15 `copy`, scaled from four arms to two. |
| speed | Matching DS1 r15 `speed`, three arms, using the maximum block wall time. |
| quality | Matching DS1 r15 `logit-window`, scaled from two arms to all five registered arms, including metrics. |
| suite | DS1 per-arm pytest wall summaries for the same build and exact ordered shard IDs. The maximum eligible summary is used where retries provide several. |
| cost | R9 selects census. The timing analogue for a staged cost line would be the matching DS1 r15 `compact-timing` tri group. |

The suite summaries measure pytest wall time. The original 470 s timeout remains `T` for every suite row, including the largest measured shard at 121.51 s. Contract 03 and 04 share a whole-group pytest proxy. The `pitch-distinct` and mutant estimates use matched geometry receipts with different execution routes. [Estimate table](ESTIMATES.json)

## Execution and deviations

- With CUDA hidden, `PYTHONPATH=./scripts python3 -B -P scripts/apa_ds1def_register.py r2-a1` wrote the new pair to A1 scratch and exited 0. The comparison script verified it against the lead copy before publishing. Historical G0 receipts, including its TSV, retain the original registration. [Register output](REGISTER.log) · [Comparison output](RAIL_CHECK.log)
- Each command in the published argv ran once with `FORGE_GPU_DRY_RUN=1` and `FORGE_GPU_RUN_LOG=/tmp/ds1def_impl_r2a1_scratch/forge.log`. All 625 used the wrapper's observed `halted` window and passed both exit and budget checks. The commands produced no live output directories. [Per-line log](DRY_RUN.jsonl) · [Dry-run summary](DRY_SUMMARY.log)
- `PYTHONPATH=./scripts python3 -B -P -c 'from apa_ds1def_step import check_seal; print("New check_seal accepted", len(check_seal()["lines"]), "lines")'` exited 1 with `AssertionError` at `assert amendment["original_manifest_sha256"] == expected`. The original seal passed the same check before the registration edit. The published manifest and sidecar match. An independent audit confirmed all 38 script hashes with the existing amendment's script mapping, all eight receipt pins, and the product patch and inputs. The existing amendment digest binding remains the blocker. Rebinding its `original_manifest_sha256` to the published digest requires separate authorization under A1. [Baseline check](PREFLIGHT.log) · [Failing check](SEAL_CHECK.log) · [Independent audit](FINAL_AUDIT.log) · [Seal checker](../../../../scripts/apa_ds1def_step.py#L25)
- Instrument probe `forge-gpu-run --version` reproduced the G0 exit 64, `unrecognized arguments: --version`. During read-only discovery, `timeout command -v` failed because `command` is a shell builtin, the initial DS1 inventory assumed a `head` key that DS1's manifest lacks, and the local Git lookup for `a7fb2d835` returned `unknown revision or path not in the working tree`. The estimates came from the runner, pytest logs and registered calibration. No repairs were used and the free-space stops were clear at the final check. [Preflight](PREFLIGHT.log) · [Final audit](FINAL_AUDIT.log)

## Operand census

- `scripts/apa_ds1def_step.py:215` passes `limit_s` to each worker subprocess. The register reads it as the old registered limit and writes the new one. The requested grep found no other `limit_s` consumer in the listed files. [Worker invocation](../../../../scripts/apa_ds1def_step.py#L215) · [Grep output](OPERANDS.log)
- `lead/ds1def_gpu/ds1def_lead_lines.py:61,84` reads and launches the sealed `argv`. `scripts/apa_ds1def_cpu.py:146,150` runs and records it for G0. `forge-gpu-run` uses `--min` and `--max` for admission, passes the command after `--` to supervision, and exposes that command in dry-run JSON. GNU `timeout` consumes the duration in the command. The L167 source grep found zero references to the register by name and the manifest grep found one, its script pin. [Lead runner](../../../../lead/ds1def_gpu/ds1def_lead_lines.py#L61) · [G0 dry driver](../../../../scripts/apa_ds1def_cpu.py#L146) · [Operand log](OPERANDS.log)

## Prior art

Project-Tensor L79 and Forge GPU Window GW3 (2026) supply the admission interface and dry-run receipt. DS1 r15 (2026) supplies whole-line timing evidence and arm counts. A1 supplies the geometry fit, arm scaling and timeout formula. No prior art known to me for the exact formula. Unverified — lead to check `benchmark-derived timeout fixed multiplier and additive margin`. [Code annotation](../../../../scripts/apa_ds1def_register.py#L162) · [Ledger](LEDGER.md)

## CHANGELOG entry

2026-12-06 · APA-DS1DEF-I1 round 2 A1 · Re-register all 625 staged lines' worker and launcher time rails under A1.1–A1.3 using T16 pitch measurements and DS1 timing receipts. Publish the updated manifest pair and A1 CPU verification receipts. Registered commit `ac2bc1ca8ca5d77904743b5191e10d29644683c3`. Implementation commit pending lead action.

## Files written

- `scripts/apa_ds1def_register.py`
- `artifacts/apa_ds1def_impl/r2/STAGED_MANIFEST.json` and `STAGED_MANIFEST.sha256`
- `artifacts/apa_ds1def_impl/r2/a1/ESTIMATES.json`, `RAIL_DIFF.json`, `REGISTER.log`, `RAIL_CHECK.log`, `DRY_RUN.jsonl`, `DRY_SUMMARY.log`, `SEAL_CHECK.log`, `OPERANDS.log`, `FINAL_AUDIT.log`, `PREFLIGHT.log`, `LEDGER.md`, and `REPORT.md`
- `/tmp/ds1def_impl_r2a1_scratch/estimate.py`, `compare_and_publish.py`, `dry.py`, `STAGED_MANIFEST.json`, `STAGED_MANIFEST.sha256`, and `forge.log`
