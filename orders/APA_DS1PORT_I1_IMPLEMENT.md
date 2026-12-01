# APA-DS1PORT-I1: port DS1's K/V row pitch onto production main under the lead's contract rulings; CPU gates run, GPU lines staged (Codex Astra; no GPU)

Follows: APA-DS1PORT-D (`74217ff0d`, receipts `f00f8faa7`) in this worktree.
ID reuse: none

YOUR WRITABLE TARGET is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1port`
(branch `apa-ds1port`, at the commit carrying this order). Edits, builds and dry runs there are AUTHORIZED, limited to:
- the product files `tensor_cuda/include/tc/ops.h`, `tensor_cuda/src/bindings.cpp`,
  `tensor_cuda/src/apa_spo/{eb3,eb4,packed,packed_launcher}.cuh` and `tensor_cuda/tensor_cuda/__init__.py`;
- new `scripts/apa_ds1port_*` files and directories (step scripts, the copied harness, host checks);
- new tests in `tensor_cuda/tests/test_apa_ds1port_*.py` (existing test files stay read-only);
- `artifacts/apa_ds1port_impl/` (new), `logs/apa_ds1port_impl_*`, build trees under `tensor_cuda/build-ds1port/`;
- scratch under `/tmp/ds1port_impl_*`. Point `TMPDIR` at it.

**Read-only:** every other file here (including `artifacts/apa_ds1port/`), the worktrees
`/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_apa2p` (DS1, A1 to A7b and their
receipts) and `.../tensor_fork_apa_wt_apa2pprod`, the production repository `/mnt/ForgeRealm/Project-Tensor`, and the
consumer roots `/mnt/ForgeRealm/Project-Voice/engine`, `/mnt/ForgeRealm/GRAPA-Native-LLM` and
`/mnt/ForgeRealm/GraftRepository` (grep only). Never walk `/`, `/mnt` or `/mnt/Shared` recursively; search inside these
roots by path, and never enter `/mnt/Shared/ForgeRealm_Link`.

## Why

The owner asked for APA decode speed within 1.x of flash. Main still copies the K/V prefix every decode step (AB-1: 31.7
of 39.7 ms at 32K on Qwen3-1.7B). DS1 removed the copy in the lab and measured SP at 1.08 to 1.16x flash per token with
bitwise logits, and its review chain closed clean. The design round found DS1 does not apply to main as is (49 hunks:
22 apply, 19 conflict, 8 present) and drafted this round's registration. This round implements the port.

## Lead rulings (binding)

The design order's rulings 1 to 3 hold: DS1 only (no MEM1); default behaviour unchanged for every caller passing no
pitch; main's newer contracts win. The draft `artifacts/apa_ds1port/REGISTRATION_DRAFT.md` (sha256 prefix
`d45d396dcd438791`) is sealed as this round's registration with these rulings on its dispositions:

- **C1 and C3, validation order.** As proposed. For an input invalid in more than one way, every refusal Build B gives
  for it comes first, with B's type and message; the pitched-descriptor checks follow; `valid_rows` comes last.
  Refusals before the device make zero CUDA calls.
- **C2, status seam.** As proposed. The visible prefix advances only after a successful enqueue; a refusal or a failed
  status leaves it where it was.
- **C4, tickets and devices.** As proposed. On a pitched entry, a current device that differs from the operand device
  gets the same treatment as main's compact path of that entry (switch and restore, or refuse, whichever main does).
  Record the rule per entry. The stream contract is main's: one legacy default stream per operand device and one
  serialized producer per cache.
- **C5, TQ4 prepare.** As proposed: only the K load address changes. PF2's canonical NaN norm and score handling stay
  byte for byte; finite inputs, visible NaN/Inf, a computed norm overflow and poisoned unused rows are tested
  separately.
- **C6, launcher checks.** As proposed.
- **C7, binding.** The backing capacity Tensor is the bound source object; the logical S is the visible prefix. The first
  pitched decode after a compact prefill copies the prefill rows into the capacity buffer once (a prefill write, outside
  G5's zero-copy assertion) and binds source object, revision and generation to the backing buffer. Each engine append
  advances S and the revision through main's existing generation mechanism. A write by any other writer must use main's
  existing revision mechanism; if main has none for that case, the pitched binding refuses a revision it did not
  produce. No new public API beyond the pitched entries. The compact no-op stays free of a native call; the obsolete
  first packed alias is omitted.
- **C8, entries.** Separate strict pitched entries. Legacy entry signatures, defaults and outcomes are untouched,
  including calls that pass metadata to a compact API today. `valid_rows` is required on the pitched entries only.
  Stock `packed_run` and EB2b do not accept pitched operands. The governor's PF2 and SPQ4 r2 routing stays; the
  production route is not replaced to get the EB3/EB4 numbers. Making pitched decode the default is a later round.
- **Timing estimator:** sealed as the draft proposes (12 whole blocks per cell, six orders twice, ratio of arithmetic
  mean block ms/token, paired bootstrap seed 20261130 with 50,000 resamples, upper one-sided 95 % bound). Hardware: the
  one RTX 4070 SUPER 12 GB. The owner's bar is the upper bound under 2.0x in every cell; the point estimate against
  1.10x is a report field, not a gate.
- **Gates on exports (L160).** Build B is a `git archive` export of `7a21f68e`. Build P is a `git archive` export of
  this branch's HEAD with your product patch applied inside the export. Record the patch sha256 and every source
  sha256 in each receipt. Never gate the working tree.

## Work and gates

- **W1, the port.** Implement C1 to C8 in the writable product files, hunk by hunk from `HUNK_MAP.json`, keeping
  main's code where a ruling says main wins. Lean code: no explanatory comments; your CHANGELOG entry goes in the final
  message. Prior-art citations at code sites are allowed.
- **W2, harness.** Copy the draft's named tools (AB-1 at `60f5815d7`, the A5 runner, A6 `BUILD.py` edits, A7
  `IDENTITY_COPY.py` and `COVERAGE.py`, A7b `b/CAPACITY.py`) into `scripts/apa_ds1port_harness/` with each source
  sha256 recorded. Rebind paths only. Write `scripts/apa_ds1port_step.py` and the staged lines as the draft lays out.
  Each step checks `forge-gpu-lease-check --require-held` before any engine or CUDA import, writes under its own new
  `artifacts/apa_ds1port_impl/gpu/<line>/`, and refuses to start if that exists.
- **Gates G0 to G8** are the draft's, with its comparator, pairing and mutant rules (MD1 to MD5 as A6 built them,
  run after the non-mutant lines pass). You run:
  - **G0** in full: B, P, the hooks twins and the five mutants built from exports, source maps, module hashes, the
    frozen manifest, and one dry run of every staged line (`FORGE_GPU_DRY_RUN=1`, exit 78), stdout recorded;
  - the CPU parts of G3 and G7 (host refusals, refusal order, zero CUDA calls, ENG3 host paths) with
    `CUDA_VISIBLE_DEVICES` empty;
  - **G8's CPU lane**: production's TensorCUDA and tc_signal suites per test ID, B against P, on the exports.
  Every device part of G1 to G8 is staged as lines for the lead, with expected exits as the draft's table gives.
- **W3, report:** each ruling's implementation with file:line, the hunk map's final state (applied, adapted, kept from
  main), the CPU gate receipts, the staged line list with dry-run exits, the per-entry device rule (C4), deviations,
  prior art, the CHANGELOG entry, and the file list (L160).

**Registered acceptance:** your part passes when G0, the CPU parts of G3 and G7 and G8's CPU lane pass and every line
is staged and dry-runs clean. The round is accepted when the lead's GPU lines pass and the lead's re-run on a git
archive of the lead's commit passes. Then a blind cross-model review of the port.

## Mechanism & scope

- **Measures:** whether DS1's head-row pitch, ported onto main under main's newer contracts, lets EB3/EB4 decode and
  packed append read capacity buffers in place with compact calls unchanged.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1port/artifacts/apa_ds1port/REGISTRATION_DRAFT.md`
- **Exercises:** the six product files, compact and pitched packed append and EB3/EB4, the bindings, ticket ownership,
  the copied harness, the production suites on CPU, and the staged GPU lines.
- **Does not cover:** MEM1; making pitched decode the default; multi-stream use; model quality beyond logit identity on
  the registered inputs; GPU runs (lead); promotion.
- **Operand census:** `CALLERS.json` (51 product, 41 test and 90 script call edges); recheck every caller of an entry
  you change and record any new one.
- **Baseline isolation:** main `7a21f68e` is Build B; DS1 `60f5815d7` is the source of the change; nothing else.
- **Required evidence:** under `artifacts/apa_ds1port_impl/`: the patch and its sha256, source maps, build receipts,
  CPU gate receipts, the staged manifest with dry-run exits, the harness copy map, and the report.
- **Forbidden configuration:** a pitched decode as the production default; a change to any legacy entry's outcome; a
  gate on the working tree; edits outside the writable set; git writes; GPU use; deletes.

## Seat and rules

Codex gpt-6.2-astra, high effort. Read `/mnt/Shared/HOUSE_RULES.md` and `/mnt/ForgeRealm/Project-Tensor/AGENTS.md`
first. This order is immutable.
- NO git writes (read-only git and `git archive` are fine), no subagents, no background waits. Every command runs under
  a `timeout` (a build under 60 minutes, anything else under 30).
- **No deletes:** never `rm`, `rmdir`, `unlink`, `git clean`, `find -delete` or an inline delete call. Leave and list.
  `/tmp` scratch may be left in place.
- **No GPU:** every command runs with `CUDA_VISIBLE_DEVICES` empty. Call `forge-gpu-run` only with
  `FORGE_GPU_DRY_RUN=1` and `FORGE_GPU_RUN_LOG=/tmp/ds1port_impl_scratch/forge.log`. Never run `compute-sanitizer`.
- **Machine:** at most one CPU-busy job at a time, builds at most `-j4` under `nice -n 19`, each started only with at
  least 12 GB MemAvailable. The lead launches you in a `MemoryMax=14G` scope; never start a systemd scope.
- Stop below 40 GB free on `/mnt/ForgeRealm` or 20 GB on `/tmp`.
- **Wall:** 7 hours. Your final message is the report; also write `artifacts/apa_ds1port_impl/REPORT.md`.
- **Prior art:** follow `AGENTS.md`. Known: row pitch for strided tensors (NumPy strides, cuBLAS leading dimensions);
  paged and in-place KV caches (vLLM, Kwon et al. 2023); paired bootstrap (Efron and Tibshirani 1993).
- The remote is public: no personal names, no raw quotes, home paths as `$HOME/...`.

## Registration checklist (order-lint)

- **L01:** git (read-only), patch, python3, cmake, nvcc (compile only), pytest and `forge-gpu-run` (dry run only).
  Record each with `--version` (for `forge-gpu-run`, `--status` with the scratch log) in
  `artifacts/apa_ds1port_impl/INSTRUMENTS.log`.
- **L02:** each staged line's smoke is its one dry run; the lead's first real line is the compact line.
- **L03:** n/a (no share is gated).
- **L09 / L10:** identity compares exact integer views of full-width bytes with equal shapes and keys, under the
  draft's comparator rules, and checks each real comparison array is nonconstant before comparing.
- **L16:** the cheapest pass would be a fast speed number from a route that falls back to copies or a wrong build.
  Excluded: G5's zero-copy census with a positive control on B, route and source hashes, and G4's bitwise logits.
- **L17:** n/a (no visual or experiential output).
- **L21:** `*.json` is git-ignored here; the lead force-adds receipts after screening.
- **L31:** the owner's bar (upper bound under 2.0x) is unchanged; no arm tests an alternative to it.
- **L35:** a gate that cannot run as written is reported unscored with the reason, never dropped.
- **L38:** existing tests stay frozen; new tests are new files.
- **L41 / L47:** MD1 to MD5 and their expected exits come from the draft, sealed before any run.
- **L48:** every staged line runs as written from the worktree root through the real `forge-gpu-run`.
- **L56:** (a) tool slips go under Deviations: re-run and continue; (b) at most 3 repairs of your own scripts.
- **L58:** every CPU command runs with `CUDA_VISIBLE_DEVICES` empty; GPU visibility comes only from the lease.
- **L59:** the registration is this order's commit; the start record is the `SHIM-RUN` line of
  `logs/apa_ds1port_impl_r1.log`.
- **L64:** reads are this worktree, the two named worktrees, production (read-only git), the model cache for staged
  lines, and the consumer roots (grep).
- **L65:** no deletes, in the leave-and-list form.
- **L67:** builds and exports stay under `tensor_cuda/build-ds1port/` and `/tmp/ds1port_impl_*` (about 12 GB for eight
  builds). Free at sealing: 88 GB on `/mnt/ForgeRealm`, 66 GB on `/`. Staged logit and speed lines check free space
  before each write and stop below 25 GB.
- **L74:** filter risk none (an engine port with invalid-argument refusal tests, as DS1-A7 and A7b ran on Codex; no
  fault injection). On `SHIM-DONE exit=69` the lead re-routes to a Claude seat.
- **L76:** the lead writes nothing in the writable set while you run.
- **L79:** `FORGE_GPU_DRY_RUN=1` returns 78 without a device check; each staged line uses it once.
- **L82:** product writes are the six files named above; grep your diff for any other product path before reporting.
- **L99:** the lead's readings at sealing: `REGISTRATION_DRAFT.md` sha256 prefix `d45d396dcd438791`, `HUNK_MAP.json`
  `4e6d25872f33f23d`, `CONTRACTS.md` `62b384b73324cc9c`, `CALLERS.json` `f57b02918ed691b2`; this branch's product files
  equal main `7a21f68e`. Re-check these first.
- **L109:** helpers run as `python3 -B -P`; none shares a standard-library module name.
- **L114:** big jobs seat launched in a MemoryMax=14G scope; none needs systemd in the seat.
- **L117:** n/a (no gradient).
- **L118:** every gate, line and test that reads the changed files is in the manifest, with whether it runs here or is
  staged.
- **L125:** every step script checks `forge-gpu-lease-check --require-held` before any engine or CUDA import.
- **L128:** n/a (no arm-swapping runner).
- **L08:** copy each named harness file byte for byte first and record its sha256 in
  `artifacts/apa_ds1port_impl/COPY_DEPS.json`; before copying, grep each source for `__file__`, `with_name`, `dirname`,
  relative opens and the token family `rg -n 'apa_2p|apa_ds1|apa_ab1|wt_apa2p'`, and list every executable hit by
  file:line with its re-binding; then re-bind with a recorded diff per file. Executables only, never the source rounds'
  receipts. After re-binding, the leftover grep shows only the recorded read-only references.
- **L09 clock files:** speed timings and run records (timing keys, elapsed seconds, pids, paths) are excluded from every
  identity compare; identity compares the saved output arrays only, under the draft's comparator.
- **L19, L25, L41, L47, L55, L90, L103, L105:** as answered in the sealed draft's "Draft order-lint answers"
  (full-width arrays checked nonconstant; one host thread and pinned settings per arm; mutant reach shown with distinct
  addresses; expected values from DS1/A5/A6/A7 receipts; the constructed walks across rows 63/64 and 255/256; roles per
  caller in `CALLERS.json`; full source maps against each module; the speed bar is one-sided against FLASH).
- **L26:** you read `tensor_fork_apa_wt_apa2p` and `tensor_fork_apa_wt_apa2pprod`; the lead neither moves nor retires
  either while this round and its GPU lines run.
- **L32:** the capacity buffers are the bounded buffers: G3 fills one exactly to capacity and refuses one row past it,
  with no prefix advance and unchanged destination bytes. No sizing figure goes to a consumer in this round.
- **L40:** the suites run inside the exports, so their side effects (for example `test_terrain_render.py`'s
  `artifacts/wo*.ppm` writes) land there; each step writes only under its own `gpu/<line>/`; any other write you find
  goes under Deviations.
- **L160:** new files listed by the seat (git status --porcelain -uall); lead re-runs G0's source-map match and G8's CPU
  lane on git archive of the lead's commit.

## Done

Your final message is W3's report, with receipts verbatim: each ruling's code with file:line, the hunk map's final
state, G0 and the CPU gate results, every staged line with its dry-run exit, the C4 per-entry device rule, deviations,
prior art, the CHANGELOG entry, and every file written (`git status --porcelain -uall`, marked commit or scratch).
