<!-- Final report of ENG-DNPF1 run 20261230T055339Z-4175877 (codex gpt-6.3-astra, effort high), filed verbatim by the lead from logs/eng_dnpf1_r1.log lines 6904-7038. -->

# ENG-DNPF1 — RED overall, implementation and GPU staging complete

K1, Q1, S1, D and the CPU mutant passed. All nine GPU lines are staged and returned dry-run rc 78. Two registration conditions remain open.

- **P0 PARTIAL.** The permitted census found 21 of the registered 24 step readers and 33 of 34 `_norm_ppf` readers. The restricted files were excluded.
- **K9 RED.** The initial worktree already contained ignored `logs/eng_dnpf1_r1.log`. It remains the sole path outside the writable set. The observed write delta passes.

No GPU work was performed. Numerical identity, accuracy, performance and device mutant kills remain unverified.

## Gate receipts

All receipt paths below are relative to `artifacts/dnpf1/`.

| Gate | Verdict | Receipt |
|---|---|---|
| P0 | PARTIAL | `P0.json`, `P0_CENSUS.json`, `P0_PREFLIGHT.txt`, `L124_CENSUS.txt` |
| K1 | PASS | `K1.json`, `BUILD_{B,E,M}.json` |
| P1 | STAGED — 78 rows | `GPU_LINES.json`, `STAGING.json` |
| P2 | STAGED — 14 rows | `GPU_LINES.json` |
| P3 | STAGED — 60 refusal cases | `HOST_PROOF.json`, `GPU_LINES.json` |
| P4 | STAGED — 74 rows | `GPU_LINES.json` |
| P5 | STAGED — 6 timing rows | `GPU_LINES.json` |
| Q1 | PASS | `Q1.json` |
| S1 | PASS | `S1_NULL.json`, `S1.json`, `S1_B2.json`, `S1_E3.json` |
| S2 | STAGED | `GPU_LINES.json` |
| M | CPU killed, device staged | `MUTANTS.json`, `mQ1.json` |
| D | PASS | `D_PORT_DIFF.json` |
| K9 | RED literal, PASS write delta | `K9.json`, `WRITE_LIST.txt` |

**Q1** matched baseline float64 bits on 2,017 distinct inputs on each backend, with one underlying computation per input.

**S1** had zero differences across 7,501 baseline IDs. The new contract test passed. Both arms retained 2,448 failures and 1,477 errors under hidden CUDA. The baseline null pair also matched exactly.

The compiled sm_89 prefill kernel reports 78 registers, zero stack bytes and zero local bytes in `REGISTERS.txt`.

The step accepts contiguous engine storage with an element offset and uses `data_ptr()` directly. It performs no additional stride conversion or rejection. Prefill follows the same convention.

## Build SHA256s

| Module | SHA256 |
|---|---|
| B | `6304c605eafd8225e26709ce22ad0081f4af661b24b66dffd865c1a0e35278b6` |
| E | `b972de1c9ae9128e5554aefe895d4736ae6dfc8e853538e3f3c2536db0d4955e` |
| Mutant | `8960594fccd26116f3c1144680bdf184dc770b9bb03c5578b669f4833d1c60f3` |

Each build receipt contains the three source-tree hash maps and archive provenance.

## GPU handoff

`GPU_LINES.json` contains the sealed argv, lead commands and corresponding verdict commands.

| Line | Coverage | Dry rc |
|---|---|---:|
| P13 | Identity, chunks, functional contract, refusals | 78 |
| P2 | B/E step identity | 78 |
| P4 | Float64 accuracy | 78 |
| P5_0 | 0.8B timing | 78 |
| P5_1 | 4B timing | 78 |
| M | Unset control and device mutants | 78 |
| S2_1 | Step, operand contracts, new tests and APA | 78 |
| S2_2 | APA | 78 |
| S2_3 | APA | 78 |

Total inner timeout budget is 990 seconds. The largest measured host memory bound was 438,571,008 bytes. The largest triple-host-time estimate was 45.28 seconds against the 120-second minimum.

All 45 constructed verdict fixtures passed. Evidence is in `DRY_RUNS.json`, `gpu_dry/`, `HOST_PROOF.json`, `LEASE_SIDE.json`, `VERDICT_FIXTURES.json`, `NAME_CHECK.txt` and `STAGING.json`.

## Mutants

| Mutant | Killing row | Status |
|---|---|---|
| mP1 | P1, 0.8B, L=2, nonzero state | STAGED |
| mP2 | P1, 0.8B, L=3, final state | STAGED |
| mP3 | P3, 0.8B, L=2, input-state bytes | STAGED |
| mP4 | P1, 4B, L=1 | STAGED |
| mP5 | P1, 0.8B, L=2, distinct gates | STAGED |
| mQ1 | Q1, adjacent probabilities spaced 1e-4 | **KILLED** |

The corrected key-only mQ1 produced nine adjacent collisions and emitted the registered marker.

## GRM port diff

- Path — `/mnt/ForgeRealm/tmp/dnpf1/port_diff/qwen35_prefill.diff`
- SHA256 — `dd1c10db5f40fc843e34ec3be4b3a0e17690bbe1b1ec120656dc6834c32f9eb2`
- Hunk — `@@ -256,34 +256,36 @@`
- Scratch `git apply --check` — rc 0

The existing decode branch at line 236 remains first. The guarded prefill branch uses the raw heads at lines 254–256, initializes the state when absent and retains the existing loop as fallback. GRM's worktree was unchanged.

## Deviations and retained failures

- The permitted P0 census fell short of the registered unrestricted counts.
- K9 retains the pre-existing ignored dispatch log.
- The initial suite startup failed with `RuntimeError: L58 child visibility change refused`. External pytest plugin autoload was disabled identically on both arms.
- Initial S1 exposed `NameError: name '_ppf_lock' is not defined` and the launch-storage audit failure. A subsequent targeted run exposed `assert 202 == 201`. The final implementation preserves the standalone quantile function and uses a shared guarded launcher. Both targeted tests and the fresh full comparison passed.
- The first cache mutant rounded the computation argument as well as its key. Its receipts remain under `stage1/`. The corrected key-only mutant was rerun and killed.
- CPU lease-side proofs stop at host storage or suite dispatch. No device results or projected talk savings are claimed.

Earlier receipts remain under `initial/`, `second/` and `stage1/`.

## Files written

The complete observed 92-file worktree inventory is in [WRITE_LIST.txt](artifacts/dnpf1/WRITE_LIST.txt). `SHA256SUMS` was verified successfully.

Product files:

- `tensor_cuda/src/kernels.cu`
- `tensor_cuda/include/tc/core.h`
- `tensor_cuda/src/bindings.cpp`
- `tensor_cuda/tensor_cuda/__init__.py`
- `tensor_cuda/tensor_cuda/quant.py`

New tests and harnesses:

- `tensor_cuda/tests/dnpf1_reference.py`
- `tensor_cuda/tests/test_dnpf1_prefill.py`
- `scripts/dnpf1_{build,gpu_line,gpu_rows,gpu_step,gpu_verdict,mutate,proof,quant,suite}.py`

All remaining worktree writes are under `artifacts/dnpf1/`. `L08_COPY.txt` records the initial byte comparisons and `L08_LINES.json` lists every changed line.

Scratch builds, exports, suite outputs, proof runs, helpers and the port diff remain under `$TMPDIR`. Their directory inventory is in `K9.json`. No git writes, installation, promotion or documentation edits were performed.

## Changelog

**2026-12-30 — ENG-DNPF1 — commit pending lead integration.** Added inference-only functional `gated_delta_prefill` with token-serial register-resident state and shared decode arithmetic. Added process-local memoization of `_norm_ppf` for repeated APA percentile calculations. Requested by the first-word and decode priorities identified in TALK-PROF1 at `0c61ec669`. Existing defaults remain unchanged.

## Prior art

- Yang, Kautz and Hatamizadeh, *Gated Delta Networks: Improving Mamba2 with Delta Rule* (2024). Adopted the recurrent gated delta formulation.
- Project-Tensor `gated_delta_step_kernel` (2026). Reused warp-column ownership, normalization, gates and decay-first arithmetic. The local contribution retains state across prompt tokens.
- Python `functools.lru_cache` (2012) and `threading.RLock`. Applied serialized memoization to the existing quantile implementation.
- Project-Tensor CARRY-I1 and ENG9 (2026), pytest JUnit reporting, mutation testing (1978) and FIPS 180-4 (2015). Adapted the existing archive, comparison, mutation and evidence patterns to this order.

External references **unverified — lead to check** using the titles, systems and years above.

