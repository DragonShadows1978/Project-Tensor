# APA-DS1DEF-I1: an engine-owned APA decode session that reads its K/V capacity in place and runs without the experimental switch; no consumer default changes (Codex; CPU gates run, GPU lines staged)

Follows: APA-DS1DEF-D (`1ea1b98d8`, receipts `19c7be498`) in this worktree.
ID reuse: none

YOUR WRITABLE TARGET is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1def`
(branch `ds1def`, from production main `6010c96e`, at the commit carrying this order). Edits, builds and dry runs there
are AUTHORIZED, limited to:
- the new product file `tensor_cuda/tensor_cuda/apa_decode_session.py`;
- the product files `tensor_cuda/tensor_cuda/__init__.py`, `tensor_cuda/include/tc/ops.h`,
  `tensor_cuda/src/bindings.cpp`, `tensor_cuda/src/apa_spo/eb3.cuh` and `tensor_cuda/src/apa_spo/packed_launcher.cuh`
  (host code only: no `__global__` or `__device__` function may change);
- new tests in `tensor_cuda/tests/test_apa_ds1def_*.py` (existing test files stay read-only);
- new `scripts/apa_ds1def_*` files and the new directory `scripts/apa_ds1def_harness/`;
- `artifacts/apa_ds1def_impl/` (new), `logs/apa_ds1def_impl_*`, build trees under `tensor_cuda/build-ds1def/`;
- scratch under `/tmp/ds1def_impl_*`. Point `TMPDIR` at it.

**Read-only:** every other file here (including `artifacts/apa_ds1def/`), the DS1 lane
`/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1port` (its harness, receipts and
`lead/`), the production repository `/mnt/ForgeRealm/Project-Tensor`, the model cache for the staged lines, and the
consumer roots `/mnt/ForgeRealm/GraftRepository`, `/mnt/ForgeRealm/GRAPA-Native-LLM` and
`/mnt/ForgeRealm/Project-Voice/engine` (read and grep only). Never walk `/`, `/mnt` or `/mnt/Shared` recursively;
search inside these roots by path, and never enter `/mnt/Shared/ForgeRealm_Link`.

## Why

The owner's decode target for APA is "within 1.x of flash". DS1 (merged into production `6010c96e`) gave EB3 and EB4
pitched entries that read K and V in place, and r15 measured EB3's pitched decode at 1.083 to 1.124x flash per token
(upper95 at most 1.153). But production's public SP decode still takes compact ordered r2, the whole SP family sits
behind `TC_APA_SP=1` (12 guards), and no consumer calls it (APA-DS1DEF-D).

The owner chose option A on 2026-12-06 (via Ember, recorded verbatim in the lead ledger): build the APA decode session
in the fork now; the engine owns the cache and reads it in place; that path runs without the experimental switch; no
consumer default changes; consumers move once APA's cache is smaller than flash's. This round builds that session.

## Lead rulings (binding)

The sealed draft is APA-DS1DEF-D's `artifacts/apa_ds1def/REGISTRATION_DRAFT.md` (sha256 prefix `227aa20daf1eedb8`)
with its design `DESIGN.md` (`78eb44d3ae635394`), option B. Everything in the draft holds unless a ruling below changes
it.

- **R1, scope (owner, option A).** One new public class, `ApaDecodeSession`, in `apa_decode_session.py`, exported from
  the package. It owns, per attention layer: the exact K and V capacity buffers, the TQ4 code and norm workspace, the
  committed visible length S, and the revision and generation bindings. Its methods: a constructor with a fixed
  capacity and geometry, `seed_prefill(k, v)`, `append(k_new, v_new)` and `decode(q)`. No consumer repository is
  edited, and no existing entry, default or signature changes. The draft's consumer parts are out of scope: owner
  points O1 to O3, G8's consumer ship gate, and every GRM or GRAPA adapter, loader or default.
- **R2, admission (L1).** The session runs without `TC_APA_SP`. It admits exactly one profile: CUDA, BF16 K/V and
  query, D = VD = 128, GQA with the H/KVH ratios EB3 accepts, B >= 1, L = 1 decode only, a contiguous causal visible
  prefix, EB3 variant 0, row carry and delta 8.1. That is AB-1's SP decode arm, called through `apa_eb3(...,
  carry='row')` variant 0 in `scripts/apa_ds1port_harness/apa_ab1_arms.py`. The delta is the session's registered
  profile, not an epsilon guarantee. Admission is a capability check at a new typed native session entry, or at a
  session-private call into one. There is no global flag rewrite, no environment mutation and no user-supplied bypass.
  Every existing entry keeps its flag-off refusal, error type and message. Anything outside the profile refuses
  before any CUDA call.
- **R3, prefill and non-finites (L2).** PF2 is not in the session. `seed_prefill(k, v)` takes the caller's post-RoPE
  compact K and V once, prepares the TQ4 store, and copies both prefixes into capacity once. That one-time handoff is
  counted separately from decode bytes. The caller computes prefill attention on its own route; in the whole-model
  harness that is AB-1's SP prefill. Non-finites:
  - session decode equals compact EB3 bitwise on the same inputs, non-finite fixtures included (G2);
  - poison in the invisible suffix (rows S to capacity) never reaches the output (G3);
  - the session's output class on visible non-finites (finite, NaN or Inf per row), next to same-dtype dense SDPA on
    the same inputs, is a report table, not a gate. Any row where the two classes differ is listed for the lead's
    ruling.
- **R4, validation order (L3).** The session's own refusals come first, all before any CUDA call. Their order and
  messages are frozen in your manifest before any gate runs. The native pitched entries keep C1/C3's order as merged.
  Existing entries' order is G1's.
- **R5, devices and lifecycle (L4).** One stream and one producer per session. Per-device tickets follow C7 and P1-S3.
  A current device that differs from the session's refuses, as C4. Capacity is fixed at construction. An append that
  fills capacity exactly is accepted; one row past refuses with nothing published. A failed enqueue publishes
  nothing. The two-device witness is not runnable here (ruling A5.4): unscored, and the report says so.
- **R6, visibility (L5).** No window, sink, mask, reorder or edit of committed rows: decode sees exactly rows 0 to S-1.
  Append is position-ordered only.
- **R7, whole-model gates use DS1's harness.** G4, G5 and G8 run Qwen3-1.7B and Qwen3-4B through AB-1's harness (as
  r15 did), with the session replacing the harness's explicit `append_pitched` and `apa_eb3_pitched` calls on the
  engaged layers. Layer 0 stays exact as in r15 (strided flash cache); G4 counts every layer's bytes.
- **R8, EB4 is out.** The session does not call EB4. `eb4.cuh` is read-only. DS1's production test keeps covering
  EB4's pitch. The session's mutants are those on its path: MD1 (K and V pitch swapped), MD4 (codes stride uses K's
  capacity), MD5 (the prepare kernel's last visible K row uses the compact pitch), each built as in DS1's
  `scripts/apa_ds1port_harness/BUILD.py`. Add MD7, a session that silently decodes from a compact copy of the prefix:
  G2 cannot see it (same bytes), G4 must (nonzero prefix bytes).
- **R9, cost (G6).** If no existing kernel changes (the SASS of every function in B and P is equal, by the M4 method)
  and the host code of every existing entry is source-identical apart from code the session alone calls (list each
  changed hunk), G6 is that census. If any existing kernel's SASS differs, G6 is r15's three-arm rule on its ten
  compact cells (A/A null first, upper95 P/B at most 1.05 per cell).
- **R10, quality (G8, the session's admission).** For each model, the 10 decode windows of AB-1:
  - pooled KL(FLASH‖session) is at most 1.5x the floor KL(F32‖FLASH) over the same windows (AB-1's rule S1, which SP
    met at 1.014x and 1.017x);
  - the session's logits equal compact EB3's bitwise on every window (G2's whole-model lines).
  Top-1 agreement and dPPL are report fields, not gates. Reason: AB-1 measured SP top-1 0.9820 against the floor's
  0.9879 on 1.7B while its KL was 1.01x the floor, and a 256-token window moves 0.39 pp per token.
- **R11, speed (G5).** As the draft: five DS1 cells (q17/2048, 8192, 32768; q4/2048, 8192), 12 whole blocks per cell,
  six role orders twice, the paired bootstrap with seed 20261130 and 50,000 resamples. The roles are FLASH, SESSION and
  the compact EB3 reference. The owner's bar is upper95(SESSION/FLASH) under 2.0 in every cell; at most 1.10x is a
  report field. Qwen3-4B at 32768 stays a known nonfit.
- **Gates on exports (L160).** Build B is a `git archive` export of `6010c96e`. Build P is a `git archive` export of
  this branch's HEAD with your product patch applied inside the export. Record the patch sha256 and every source
  sha256 in each receipt. Never gate the working tree.

## Work and gates

- **W1, the session.** Implement R1 to R8 in the writable product files. Lean code: no explanatory comments; your
  CHANGELOG entry goes in the final message. Prior-art citations at code sites are allowed.
- **W2, harness.** Copy the AB-1 harness files r15 used (`scripts/apa_ds1port_harness/`, byte for byte, sha256
  recorded) into `scripts/apa_ds1def_harness/`, then add the session route as a new arm. Rebind paths only in the copied
  files. Write `scripts/apa_ds1def_step.py` and the staged lines in the draft's form. Each step checks
  `forge-gpu-lease-check --require-held` before any engine or CUDA import, writes under its own new
  `artifacts/apa_ds1def_impl/gpu/<line>/`, and refuses to start if that exists.
- **Gates G0 to G8** are the draft's as changed by R1 to R11. You run:
  - **G0** in full: B, P and the mutants MD1, MD4, MD5 and MD7 built from exports, source maps, module hashes, the
    frozen manifest (lines, expected exits, test IDs, R4's refusal order), and one dry run of every staged line
    (`FORGE_GPU_DRY_RUN=1`, exit 78), stdout recorded;
  - the CPU parts of G1 and G3: host refusals, refusal order, zero CUDA calls before a refusal, and the flag-off
    refusals of every existing entry, with `CUDA_VISIBLE_DEVICES` empty;
  - **R9's census** (SASS of every function in B and P, and the host-code hunk list);
  - **G7's CPU lane**: production's TensorCUDA and tc_signal suites per test ID, B against P, on the exports.
  Every device part of G1 to G8 is staged as lines for the lead, with expected exits as the draft's table gives (MD7:
  worker exit 1 on G4's copy check, judge exit 0).
- **W3, report:** each ruling's implementation with file:line; the session API; the CPU gate receipts; R9's census
  result and the G6 path it selects; the staged line list with dry-run exits; deviations; prior art; the CHANGELOG
  entry; and the file list (L160).

**Registered acceptance:** your part passes when G0, the CPU parts of G1 and G3, R9's census and G7's CPU lane pass,
and every line is staged and dry-runs clean. The round is accepted when the lead's GPU lines pass and the lead's re-run
on a git archive of the lead's commit passes. Then a blind cross-model review of the session.

## Mechanism & scope

- **Measures:** whether an engine-owned session, admitted without the experimental switch for one registered profile,
  decodes from its K/V capacity in place with no prefix copy, bitwise equal to compact EB3, within the owner's speed bar
  and AB-1's quality rule, with every existing entry unchanged.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1def/artifacts/apa_ds1def/REGISTRATION_DRAFT.md`
  with `DESIGN.md` in the same folder.
- **Exercises:** the session, the pitched EB3 and append host paths it calls, the bindings, the copied harness, the
  production suites on CPU, and the staged GPU lines.
- **Does not cover:**
  - any consumer default, adapter or loader (owner, option A);
  - EB4 in the session;
  - PF2 in the session;
  - the public SP route and every other experimental entry, which stay behind the flag;
  - an epsilon guarantee for the session's delta;
  - multi-stream use and the two-device witness;
  - GPU runs (the lead's);
  - promotion.
- **Operand census:** APA-DS1DEF-D's `ROUTE_MAP.json` and `CONSUMERS.json`. Recheck every caller of each native entry
  you change and record any new one.
- **Baseline isolation:** main `6010c96e` is Build B; nothing else is merged.
- **Required evidence:** under `artifacts/apa_ds1def_impl/`: the patch and its sha256, source maps, build receipts, the
  SASS census, CPU gate receipts, the staged manifest with dry-run exits, the harness copy map, and the report.
- **Forbidden configuration:**
  - any consumer default change;
  - a change to any existing entry's outcome, flag-off refusal, signature or default;
  - a change to a `__global__` or `__device__` function;
  - a gate on the working tree;
  - edits outside the writable set;
  - git writes;
  - GPU use;
  - deletes.

## Seat and rules

Codex gpt-6.2-sol, xhigh effort. Read `/mnt/Shared/HOUSE_RULES.md` and `/mnt/ForgeRealm/Project-Tensor/AGENTS.md`
first. This order is immutable.
- NO git writes (read-only git and `git archive` are fine), no subagents, no background waits. Every command runs under
  a `timeout` (a build under 60 minutes, anything else under 30).
- **No deletes:** never `rm`, `rmdir`, `unlink`, `git clean`, `find -delete` or an inline delete call. Leave and list.
  `/tmp` scratch may be left in place.
- **No GPU:** every command runs with `CUDA_VISIBLE_DEVICES` empty. Call `forge-gpu-run` only with
  `FORGE_GPU_DRY_RUN=1` and `FORGE_GPU_RUN_LOG=/tmp/ds1def_impl_scratch/forge.log`. Never run `compute-sanitizer`.
- **Machine:** at most one CPU-busy job at a time, builds at most `-j4` under `nice -n 19`, each started only with at
  least 12 GB MemAvailable. The lead launches you in a `MemoryMax=14G` scope; never start a systemd scope.
- Stop below 40 GB free on `/mnt/ForgeRealm` or 20 GB on `/tmp`.
- **Wall:** 7 hours. Your final message is the report; also write `artifacts/apa_ds1def_impl/REPORT.md`.
- **Prior art:** follow `AGENTS.md`. Known: row pitch for strided tensors (NumPy strides, cuBLAS leading dimensions);
  in-place KV caches (FlashAttention's `flash_attn_with_kvcache`, Dao 2023; vLLM, Kwon et al. 2023; static caches in
  Hugging Face Transformers); paired bootstrap (Efron and Tibshirani 1993).
- The remote is public: no personal names, no raw quotes, home paths as `$HOME/...`.

## Preflight

- creates: /tmp/ds1def_impl_scratch/

## Registration checklist (order-lint)

- **L01:** git (read-only), patch, python3, cmake, nvcc (compile only), cuobjdump (R9), pytest and `forge-gpu-run`
  (dry run only). Run each with `--version` first and record the outputs in `artifacts/apa_ds1def_impl/INSTRUMENTS.log`.
- **L02:** each staged line's smoke is its one dry run; the lead's first real line is a G2 geometry line.
- **L03:** n/a (no share is gated).
- **L08:** copy each harness file byte for byte first and record its sha256 in the copy map; rebind paths only.
- **L09 / L10:** identity compares exact integer views of full-width bytes with equal shapes and keys, under the
  draft's comparator rules. Clock files: timings and run records (timing keys, elapsed seconds, pids, paths) are
  excluded from every identity comparison.
- **L16:** the cheapest pass would be a session that keeps a compact copy and calls compact EB3: G2 passes, the speed
  may pass at short contexts. Excluded: G4 counts prefix bytes on every layer and step, and MD7 must fail it.
- **L17:** n/a (no visual or experiential output).
- **L21:** `*.json` is git-ignored here; the lead force-adds receipts after screening.
- **L31:** the owner's bar (upper95 under 2.0x) is unchanged; R10 drops the draft's top-1 gate for the reason stated
  there, and keeps AB-1's KL rule.
- **L35:** a gate that cannot run as written is reported unscored with the reason, never dropped.
- **L38:** existing tests stay frozen; new tests are new files.
- **L41 / L47:** MD1, MD4, MD5 and MD7 and their expected exits are frozen in G0's manifest before any line runs; each
  runs after its non-mutant controls pass.
- **L48:** every staged line runs as written from the worktree root through the real `forge-gpu-run`.
- **L56:** (a) tool slips go under Deviations: re-run into a fresh path and continue; (b) at most 3 repairs of your own
  scripts before any gate judges data, none changing a registered rule. A gate FAIL stops. The STOP list is the
  free-space stops, the wall and a gate FAIL.
- **L58:** every CPU command runs with `CUDA_VISIBLE_DEVICES` empty; GPU visibility comes only from the lease.
- **L59:** the registration is this order's commit; the start record is the `SHIM-RUN` line of
  `logs/apa_ds1def_impl_r1.log`.
- **L64:** reads are this worktree, the DS1 lane, production (read-only git), the model cache and the consumer roots.
- **L65:** no deletes, in the leave-and-list form.
- **L67:** builds and exports stay under `tensor_cuda/build-ds1def/` and `/tmp/ds1def_impl_*`, about 8 GB for six
  builds. Free space at sealing: 94 GB on `/mnt/ForgeRealm` and 54 GB on `/tmp`.
- **L74:** filter risk low (an engine feature with refusal tests, as DS1's rounds ran on Codex). If the provider's filter
  stops the run, the lead re-routes the rest to a Claude seat.
- **L76:** the lead writes nothing in the writable set while you run.
- **L79:** `FORGE_GPU_DRY_RUN=1` returns 78 without a device check; each staged line uses it once.
- **L82:** product writes are the six files named above; grep your diff for any other product path before reporting.
- **L99:** the lead's readings at sealing: the draft's and design's sha256 prefixes above; main `6010c96e`; 12
  `TC_APA_SP` guards; AB-1's SP decode row (KL 1.04e-3 and 7.97e-4; top-1 0.9820 and 0.9898; the FLASH floor rows 0.9879
  and 0.9871) in `docs/APA_AB1_T1_REPORT.md`. Re-check them first and record any difference.
- **L109:** helpers run as `python3 -B -P`; none shares a standard-library module name.
- **L114:** big jobs seat launched in a MemoryMax=14G scope; none needs systemd in the seat.
- **L117:** n/a (no gradient).
- **L118:** every gate, line and test that reads the changed files is in the manifest, with whether it runs here or is
  staged.
- **L125:** every step script checks `forge-gpu-lease-check --require-held` before any engine or CUDA import.
- **L128:** n/a (no arm-swapping runner; A1, A2 and P run in separate processes if R9 selects the timing path).
- **L160:** list new files (`git status --porcelain -uall`); the lead re-runs G0's source-map match and G7's CPU
  comparison on a git archive of the lead's commit.
- **L164:** floors guard builds and suite arms (jobs over 1 GB: 12 GB MemAvailable); on miss: wait 30 min in 60-second
  steps, then STOP.
- **L170:** quiet gate = a hard wait (60-second steps, up to 15 minutes) before each timed line until no Tensor seat
  process and no running unit matching `*-seat*`, `*-l160-*` or `*-lead-*`; recorded 1-minute load at line start and
  end, seats and units seen, GPU clocks before and after the line, and each arm's CPU and load; flagged lines (Tensor
  work still present, or start load above 4.0) run with `quiet: false`, are kept in scoring, never dropped, and their
  count is reported with the verdict.
- **L174:** DS1's speed scorer (copied in W2, SESSION role added) reads a hand-made speed cell with SESSION/FLASH set to
  1.500 -> 1.500, and re-scores r15's `SPEED_R15.json` rows to r15's values
  (`artifacts/apa_ds1def_impl/G0_SCORER_SYNTH.json`).
- **L19, L25, L32, L40, L55, L90, L103, L105:** as answered in the sealed draft's "Draft order-lint answers", with
  R5's capacity bound for L32 (fill exactly, refuse one row past).

## Done

Your final message gives, verbatim:
- each ruling's implementation with file:line, and the session API;
- G0's results (builds, hashes, manifest, dry-run exits);
- the CPU parts of G1 and G3, R9's census and G7's CPU lane, with commands, exits and summaries;
- the staged line list with expected exits;
- R3's non-finite report table plan;
- the deviations;
- prior art;
- the CHANGELOG entry;
- every file written.
