# A11 operand and caller census

Dispatch HEAD `6792e95eb8361158c63d23ca2377249900a5e5be`. Start record `20261202T143752Z-4057409`. Locations below refer to r8C unless labeled r9.

| Site | Arms and jobs | Lifetime and disposition |
|---|---|---|
| `apa_ab1_arms.py:314–325,340` | Every SP and SP-tk8 model-layer prefill in both builds and MD6. Layer 0 uses FLASH under the registered configuration. | `self.prefill_source` kept the latest cumulative compact K for the layer. Only a pitched decode after compact prefill needed it. B and P SP with `variantB` never enter that transition. G removes the model-layer hold for every arm. |
| `apa_ab1_arms.py:102–111,307–310` | Shared context staging, including prefill V input of SP-tk8 in B and P. | The shared buffer can retain the last layer's V rows for a given shape. G uses local K and V uploads during prefill. The preallocation and existing single-token staging serve the existing context and decode paths. |
| `IDENTITY_COPY.py:39,51–61` | The `identity` line, B and P, EB3 and EB4 witnesses. | `compact_k` binds and survives to the compact exact-K comparisons. `compact_v`, `compact_vi` and `compact_vs` supply the same compact oracle. P's pitched workspace appends independently starting at zero. This witness keeps the operands used by its pending comparisons. |
| `GPU.py:63–88` | `distinct`, B and P, and `MD1`–`MD5`, B and the corresponding P derivative. EB3 and EB4 witnesses. | `compact_k` is the compact workspace binding from the R3 edit. The exact compact K/V inputs `kc,vc` and quantized V feed the compact oracle. The pitched workspace starts at zero. No model-layer hold is involved. |
| `CAPACITY.py:19–23,33` | `prefix` witness in P. The linked two-device entry is excluded by the seal. | `prefill` is the one-row workspace seed and the operand for the explicit over-capacity refusal. The first append transitions from the compact seed. Both uses require the local reference. |
| `DS1_GPU_RUNNER.py:118–139,311` | Copied identity and capacity paths from the R3 edit list. The sealed identity worker calls `IDENTITY_COPY.identity` and the sealed prefix path reaches `CAPACITY.capacity`. This module's sealed worker dispatch calls its logit entry. | The duplicates keep the compact exact-K comparison inputs and transition seed for the same entry contracts. The R3 log provides the source excerpts. |
| `replay.py:174–187,225,259` from R3 log and census excerpts | Standalone prefix and ticket witnesses. Sealed prefix uses P. The ticket replay follows the P_hooks worker. | Compact K and V are retained during the paired witness. Seeds used by an intentional compact-to-pitched transition have to stay live until the call. These are bounded local operands. |
| `append_rows.py:40–41,62–76` | `append-rows` B and P, and `MD6` B and the native mutant. | `seed` is compact K for the registered transition, and source K/V feed the suffix comparisons. `kc,vc` live within the local B witness. The P and MD6 first pitched append explicitly exercises the transition contract. |
| `compact_timing.py:20`, `COVERAGE.py:9–24,27` | Compact timing, B/P EB3 and EB4, and compact coverage. | Each witness retains its compact input for the repeated attention or workspace calls that consume it. There is no per-layer forward or pitched decode transition. |

The pre-r9 model transition was reachable in P or a P derivative whenever decode was pitched. SP-tk8 always took that path in P. SP took it except when `sp_entry == 'variantB'`. B and compact P SP remained compact through decode. R9 uses the same decode route and binds P's pitched backing at the first prefill append.

`apa_ab1_arms.py:391–392,415` creates and calls the SP layer through the bridge. `apa_ab1_runner.py:51–58,86,98` wires the session and the prefill. The step calls below are from the live r8C script.

| Staged step | Lines | Builds and roles |
|---|---:|---|
| `copy` | 5 | B and P, SP and SP-tk8. `apa_ds1port_step.py:121,156`. |
| `speed` | 60 | B FLASH, P SP and P SP-tk8 in the sealed permutations. The SP roles call the layer. `apa_ds1port_step.py:121,153–155`. |
| `copy-memory` | 1 | B SP-tk8. `apa_ds1port_step.py:121,158`. |
| `sptk8-memory` | 4 | B or P SP-tk8 in each copy and speed session. `apa_ds1port_step.py:118–120,157`. |
| `logit-cell`, `logit-window` | 10 + 40 | B and P, plus the B/MD6 variants of all 25 cells/windows. Model entry `apa_ds1port_step.py:111–113`. |

All 120 labels are in `L118.json` under `spl_forward`. The A9 F census in `r8_staging/C/L118.json:f_prefill_lines` has 116 labels. The four A9.1 probes bypassed F and are the four additions to the A11 census. Suite shards, standalone identity, distinct, append-rows, compact timing, compact, prefix, recovery, status and tickets use their own operands. R9 re-runs the five additional native distinct mutants, the MD6 append-rows mutant and the one p1f1 shard, for 127 total.

The copied AB1 CLI also uses the session from `apa_ab1_jobs.py:149,234,368,423,432,486,534` for quality prefill/decode, G0, free runs, speed, ceiling and cache accounting. Those CLI jobs are outside the seal.

## Non-packed test path

The path grep command and full output are in [P1F1_PATH_GREP.txt](P1F1_PATH_GREP.txt). Direct readers are the old test at `tensor_cuda/tests/test_apa_p1f1_cpu.py:30–31,327–328` and its identical copy in each of the 11 build exports. `apa_ds1port_test_inputs.py:66–67` registered the production module and the `TEST_READS_A5.json:56–72` row pinned its four copied files. `apa_ds1port_test_inputs.py:121–138` used that row to construct the nested bind for `suite-045-01`. The matched P1F2/P1F3 scripts and registration select the test file by path for their separate runs. Their grep matches are test selectors.

R9 binds the byte-identical main test over the exported test path for the sealed shard, preserving the exported engine sources and cwd. The old fixture row and files remain historical seal pins. B gets the named skip. P gets the `P_nonpacked` receipt path and passes the test. The expected skip/pass distinction is checked and recorded by the suite step. All other test phases are compared by the existing pair oracle. [P1F1_HOST.json](P1F1_HOST.json)

## Source commands

```bash
LC_ALL=C rg -n 'prefill_source|\bcompact_[kv]\b|\bprefill\s*=' scripts/apa_ds1port_harness/{apa_ab1_arms,apa_ab1_jobs,IDENTITY_COPY,CAPACITY,GPU,append_rows,compact_timing}.py
rg -n -o 'compact_k=k.slice.{0,85}|compact_v=v.slice.{0,40}|prefill=(?:k|kt)\.slice.{0,70}|prefill_source=.{0,35}' logs/apa_ds1port_impl_r3.log
```

[HOLD_GREP.txt](HOLD_GREP.txt) contains the output. [L118.json](L118.json) has the full line and `base_ok` mapping. [L118.tsv](L118.tsv) lists all re-run, carried and excluded rows.
