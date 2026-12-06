# A9 caller census

## F

`payload/scripts/apa_ds1port_harness/apa_ab1_arms.py:304–306` is inside `SPLayer.forward`. The direct caller is the `Bridge.__call__` layer dispatch at line 415. The registered Transformers adapter invokes the bridge at lines 427–434. The runner installs it at `apa_ab1_runner.py:58`, enters the model at line 86 and calls forward for prefill at line 98. A one-token decode takes the original path. A9.1's probe sets the diagnostic observer flag before invoking that same prefill.

| Harness entry | Call sites | r8C lines executing the prefill path |
|---|---|---:|
| Copy | `apa_ds1port_step.py:121`, `replay.py:108` from r7 traceback | 5 |
| Speed | `apa_ds1port_step.py:121`, `replay.py:108` from r7 traceback | 60 |
| Legacy copy-memory | `apa_ds1port_step.py:121`, `replay.py:96` from H2 traceback | 1 |
| Logit cell and window | `apa_ds1port_step.py:111–113`, `DS1_GPU_RUNNER.py:246` from H2 traceback | 50, including 25 MD6 lines |
| A9.1 diagnostic | `apa_ds1port_step.py:118–120`, `apa_ab1_jobs.py:56–85` | 4, observes the original allocation path with F disabled |

[C/L118.json](C/L118.json) enumerates all 116 F-affected line labels under `f_prefill_lines` and all 90 r7 comparison scopes under `a9.f_content_lines` in the [C manifest](C/STAGED_MANIFEST.json). The legacy copy-memory receipt has memory observations. The r7 mutants have no accepted exit receipts or completed model-output receipts. Timing-only lines call the standalone compact timing harness. The other engine witnesses use their own operands.

The copied AB1 job CLI also reaches this runner via `apa_ab1_jobs.py:149` (quality prefill), `:234` (quality decode and G0), `:368` (free-run), `:423,432` (AB1 speed), `:486` (ceiling), and `:534` (G2 accounting). These CLI paths are outside the r8 queue. The separate P1PF2 harness imports P1Q's class. Routine bridge initialization and byte accounting are shared by each role.

## Nested mount

`payload/scripts/apa_ds1port_test_inputs.py:121–138` is called at `apa_ds1port_step.py:189` for suite, status and tickets in C (R line 191). Its reader match is based on the sealed suite target, ticket early-counter target or status target. It selects absolute external rows on 29 of 245 suite shards for both builds, and zero on tickets and status. [R7_INPUTS.json](R7_INPUTS.json) lists every matching target and per-build bind count. [H2_PREVIOUS_FAILURES.tsv](H2_PREVIOUS_FAILURES.tsv) gives the row proof for each of the 29 and the three other failed suite shards.
