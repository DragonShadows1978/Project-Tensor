# APA-DS1PORT-I1 Amendment 14, round 3: lead ruling on round 2's H2 stop (no `nvidia-smi` in the worker; CPU and load diagnostics after the worker's lease check; GPU clocks read by the lead runner around each line); re-stage r13 (Codex; no GPU)

Amends: `orders/APA_DS1PORT_I1_A14_R2_TRI_ARM_INSTRUMENT.md` (`273f1e1b6`). Round 2 (run `20261203T223601Z-2757166`,
SHIM-DONE exit 0) passed G1 to G4 and G6, then stopped at H2 under L56(b): all 360 lines failed. Each worker's lease check
in `boot()` (`port_runtime.py:38`) refused with `H2 lease refused: GPU visibility or host marker check failed`. This file
is the lead's ruling, and it is otherwise A14 round 2 unchanged. It is registered before round 3 starts and is immutable.

YOUR WRITABLE TARGET is as round 2: `artifacts/apa_ds1port_impl/r13_staging/` and scratch under `/tmp`, under the same
limits.

## Round 2's finding (lead-verified)

- H2's stand-in `forge-gpu-lease-check` (`artifacts/apa_ds1port_impl/r11_staging/host/forge-gpu-lease-check`) accepts
  only when no NVIDIA device path exists (`/dev/nvidia*`, `/dev/char/195:*`, `/dev/dri/*` and others).
- Round 2 added a start-of-arm `nvidia-smi` query that runs before `boot()`, the only change from r12's H2, which
  passed with the same environment. The likely mechanism: `nvidia-smi` invokes `nvidia-modprobe`, which can create
  `/dev/nvidia*` nodes inside the sandbox's private `/dev`, and the lease check then sees a device path. The seat's
  trace does not show which part of the predicate failed. The ruling removes the call whatever the mechanism.
- **The hazard is real, not only a test artefact.** A worker that runs `nvidia-smi` in host-proof mode can make the
  GPU visible outside a lease (L58 and L125: nothing touches the GPU before the lease check).
- **Lead order fault:** round 2 registered a GPU query in the worker "at start" without placing it after the lease
  check. Cost: one round.

## Lead ruling

- **No `nvidia-smi` and no GPU query anywhere in the worker** (`compact_timing.py`, `port_runtime.py` or the step's
  worker path).
- **The worker's diagnostics are CPU and load only,** each read from `/proc`:
  - the CPU (field 39 of `/proc/self/stat`) and `/proc/loadavg`;
  - "start" is right after `boot()` returns, which is after the worker's lease check and before the warmup;
  - "end" is right after the timed loop.
  The field names stay as round 2 registered, with the GPU-clock fields removed from the record.
- **GPU SM and memory clocks are read by the lead's runner,** once before and once after each line, with
  `nvidia-smi --query-gpu=clocks.sm,clocks.mem --format=csv,noheader`. They go into the runner's own line record. That
  is a lead-tool change, made outside the seat's writable set. They are diagnostics and are not scored.
- **Unchanged:** everything else in round 2, including the three-arm lines, 36 blocks, the scorer, the sealed rule, the
  quiet gate and r13's lines and seal mechanics.

## Work

1. Move round 2's staged files that this round replaces into `r13_staging/round2/` (move, never delete). List each with
   its sha256.
2. Make the change in the payload and re-stage r13. Re-run G1, including the stand-in diagnostics case without
   `nvidia-smi`, then G2 to G4, H1, H2 and G6.

## Gates

As A14 round 2, unchanged. H2 must now pass: every worker reaches the first CUDA call and stops with no device, as in
A14.

**Registered acceptance.** As A14 round 2.

## Mechanism & scope

- **Measures:** as A14 round 2.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1port/orders/APA_DS1PORT_I1_A6_REVIEW_FINDINGS.md`
- **Exercises:** as A14 round 2, without GPU queries in the worker.
- **Does not cover:** as A14 round 2; per-arm GPU clocks (only per-line clocks, from the runner).
- **Operand census:** as A14.
- **Baseline isolation:** as A14.
- **Lead premises (L99):**
  - the stand-in's device-path rule (lead read of the file above);
  - round 2's first-worker trace (`r13_staging/H2_FIRST_WORKER.log`: `port_runtime.py:38`, exit 3);
  - the only change from r12's passing H2 is the pre-`boot()` `nvidia-smi` call (`PORT_A14R2.patch`). The mechanism
    is likely device-node creation by `nvidia-modprobe`; the ruling does not depend on it.
- **Required evidence:** as A14 round 2; also the moved round-2 files with sha256, and a grep showing no `nvidia-smi`
  in the payload's worker path.
- **Forbidden configuration:**
  - as A14 round 2;
  - any GPU query or device access in the worker before or outside the lease check.

## Registration checklist (order-lint)

- **L16:** the cheapest pass is to skip the diagnostics in H2 mode only. Excluded: the worker has no GPU query in any
  mode (the grep above).
- **L56:** as A14.
- **L59:** the registration is this file's commit; the start record is the `SHIM-RUN` line of
  `logs/apa_ds1port_impl_a14r3.log`.
- **L99:** premises under Mechanism & scope.
- **L125:** as A14. The worker still runs `forge-gpu-lease-check --require-held` in `boot()` before any CUDA import, and
  nothing touches the GPU before it.
- **L170:** quiet gate = no Tensor seat process and 1-minute load at most 4.0 before each line, waiting up to 15
  minutes in 60-second steps; recorded load at line start and end, seats seen, and GPU clocks before and after the
  line (runner), plus each arm's CPU and load (worker); flagged lines run with `quiet: false` and are kept in the
  scoring, never dropped, and their count is reported with the verdict.
- **All other lessons:** as answered in A14 and its round 2, unchanged.

## Rules

As A14. NO git writes. NO subagents. No background waits. No deletes (`/tmp` is exempt). No GPU. Ceiling: 3 hours.

## Done

As A14 round 2; also the moved round-2 files with sha256 and the no-`nvidia-smi` grep.
