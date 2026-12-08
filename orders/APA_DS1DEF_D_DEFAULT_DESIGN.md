# APA-DS1DEF-D: map what "pitched decode by default" means on production main, and draft the switch round's registration (Codex; read and CPU probes only)

Follows: APA-DS1PORT-I1 (merged into production main `6010c96e` on 2026-12-06), whose ruling C8 says "Making pitched
decode the default is a later round". This is that round's design step.
ID reuse: none

YOUR WRITABLE TARGET is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1def`
(branch `ds1def`, from production main `6010c96e`, at the commit carrying this order). Writes are AUTHORIZED, limited
to:
- `artifacts/apa_ds1def/` (new): the maps, the census, the design, the draft registration and the report;
- new `scripts/apa_ds1def_*.py`;
- `logs/apa_ds1def_*`;
- scratch under `/tmp/ds1def_*`. Point `TMPDIR` at it.

**Read-only:**
- every product file in this worktree (this round edits no product code);
- the DS1 lane `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1port` (DS1's
  harness, receipts and lead records);
- the production repository `/mnt/ForgeRealm/Project-Tensor` and its installed engine;
- the consumer roots `/mnt/ForgeRealm/GraftRepository`, `/mnt/ForgeRealm/GRAPA-Native-LLM` and
  `/mnt/ForgeRealm/Project-Voice/engine` (read and grep only, for callers).

Never walk `/`, `/mnt` or `/mnt/Shared` recursively; search inside these roots by path, and never enter
`/mnt/Shared/ForgeRealm_Link`.

## Why

The owner's decode target for APA is "within 1.x of flash". DS1 is now on production main: the pitched entries
`apa_eb3_pitched`, `apa_eb4_pitched` and `ApaSpq1Workspace.append_pitched` read K and V in place from a capacity-sized
buffer, and on the GPU the module now installed measured 1.08 to 1.12x flash per token at 32K on Qwen3-1.7B (upper95
at most 1.153). The owner approved the merge on 2026-12-06 with option A, "merge and install now ... then start the
default-switch round".

Nothing reaches that speed by default yet. The lead's readings on `6010c96e`, to be checked first (L99):
- The public SP entry `apa_selective_attention_sp` (`tensor_cuda/tensor_cuda/apa_sp2.py:109`) sends packed keys
  (`PackedSpKeys`) to `packed_attention` (`apa_packed.py:488`). Decode (L == 1) takes the ordered packed-r2 route;
  prefill (L > 1) takes PF2's `packed_prefill`. Neither calls a pitched entry.
- The whole SP family is experimental: it refuses unless `TC_APA_SP=1` (`apa_sp2.py:141`, `apa_packed.py:506`,
  `spq4.cuh:372`, `spq6.cuh:199`, `eb3.cuh:927`, `eb4.cuh:692`, `packed_prefill.cuh:209`, `launcher.cuh:156`).
- No consumer production code calls the SP family. GRM's model cores call the earlier entries
  (`apa_selective_attention`, `apa_selective_attention_int4`, `apa_gemm_selective_attention`, the blend and sink
  entries, `apa_quant_attention`: 14 call sites in 5 files under `core/`). GRAPA calls `apa_selective_attention`,
  `apa_selective_train` and `apa_quantize_gather` (3 sites in `grapa/attention.py` and `grapa/codebooks.py`). Voice's
  engine makes no APA call.

So "the default" has three layers: which native path production's SP decode route takes, whether that route leaves
experimental status, and whether consumers' attention reaches it. This round maps all three and drafts the switch
round. It changes no product code.

## Lead rulings (binding)

1. **The owner's requirement ships as the default** (orchestrator rule 1). The design must reach a default that a
   consumer's decode actually runs. A pitched path that only an opt-in flag reaches, or a default inside a route no
   consumer calls, does not meet it. Say plainly which layer each option reaches.
2. **Existing callers keep their results** unless the design names the change. The compact entries, the legacy
   (`zthr`) entries and every current consumer call keep their signatures, defaults and outcomes; DS1's
   compact-default identity is the model. Where the default switch needs a consumer's numerics to change (for example,
   a move from a `zthr` entry to the SP route's epsilon margins), the design lists it as a change for that consumer,
   with what it changes, and marks it as needing a decision. It does not resolve it.
3. **Production's contracts hold** where the design meets them: PF2's prefill and non-finite decode clause, the SPQ4
   r2 decode route, P1-S3's per-device ticket ownership under a single stream, ENG5's host-operand guard and status
   checks, ENG7's causal-visibility fixes, BWD's operand checks, and DS1's rulings C1 to C7. Where the design and one of
   these cannot both hold, record both sides with file:line. The lead rules.
4. **Consumer repositories are not edited.** Their adoption is their leads' work; this round says what each would
   change.

## Work

- **W1, route map** (`artifacts/apa_ds1def/ROUTE_MAP.json`). On `6010c96e`, for each public APA entry that serves
  attention at inference (dense and packed SP, EB2b, EB3, EB4, their pitched forms, and the earlier entries that
  consumers call), give:
  - the native entry and kernel family each case reaches, for decode (L == 1) and prefill (L > 1), by file:line;
  - where K and V come from at each decode step, and every place a contiguous prefix is materialized or copied
    (file:line, bytes per step as a formula in S, heads and head dim);
  - which entries DS1's speed lines called (AB-1's SP and SP-tk8 arms, `scripts/apa_ds1port_harness/apa_ab1_arms.py`
    and the files it imports), so the measured speed is tied to named entries.
- **W2, experimental status** (`artifacts/apa_ds1def/EXPERIMENTAL.md`). For each `TC_APA_SP` guard above: what it
  guards, the evidence each guarded family has on file (identity, quality, speed, reviews; cite commits or receipt
  paths), and what is missing before the family can run without the flag. Do not judge whether it should; list what
  is missing.
- **W3, consumer census** (`artifacts/apa_ds1def/CONSUMERS.json`). For every production call site in GRM `core/` and
  `scribe/`, GRAPA `grapa/` and Voice `engine/` that reaches an APA entry: file:line, the entry, its role (decode,
  prefill, training), how the caller holds K and V across steps (a growing tensor, a preallocated buffer, a
  re-concatenation each step), its numeric knob (`zthr`, epsilon, refine percentile), and what moving it onto the
  default the design proposes would change for it, under ruling 2. Re-count the lead's 14 and 3 and record any
  difference.
- **W4, design** (`artifacts/apa_ds1def/DESIGN.md`). At least these options, each with its API, what changes for
  existing callers, its exit from experimental status, each consumer's migration from W3, risks and cost:
  - (a) the public SP decode route calls the pitched EB3 or EB4 entry when the caller's K and V are capacity-backed,
    with the object that owns V's capacity named;
  - (b) a decode-session object in `tensor_cuda` that owns K and V capacity buffers, prefill, append and decode,
    calling the pitched entries;
  - any other option you find, or a reason none exists.
  Give a recommendation with its reasons. Mark every point that needs the owner's decision (a consumer's numerics,
  scope or priority) as such, separately from the points the lead can rule on.
- **W5, draft registration** (`artifacts/apa_ds1def/REGISTRATION_DRAFT.md`) of the implementation round for the
  recommended option, for the lead to seal. It names:
  - the writable set;
  - the rulings it needs (from W4), each marked lead or owner;
  - **gates**, at least these:
    - identity for every caller that does not opt in: Build B (main) against Build P (main plus the round), bitwise;
    - pitched equals compact bitwise on the new default route, including DS1's distinct-capacity cases and its five
      stride mutants;
    - zero prefix bytes copied per decode step on the new default route;
    - speed: whole-model decode ms per token through the new default route against flash on DS1's cells, under the
      owner's bar (upper one-sided 95 % bound under 2.0x), with at most 1.10x reported;
    - the cost of every path that does not change, P against B, upper95 at most 1.05 per cell, as DS1's r15 rule;
    - production's suite per test ID, Build B against Build P;
    - for each consumer whose call moves, a parity or quality line on its own model, stated as a proposal for the lead;
  - the staged GPU lines in the house form (below), with expected exits;
  - its own registration checklist answers (order-lint lessons), in draft.
- **W6, report** (`artifacts/apa_ds1def/REPORT.md`): W1's route table, W2's missing evidence per family, W3's counts,
  W4's options and recommendation with the owner and lead points, and W5's gate list.

## Mechanism & scope

- **Measures:** what "pitched decode by default" requires on production main: the route production's SP decode takes,
  the SP family's experimental status, and the consumers' attention calls; and what the switch round must register.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1def/orders/APA_DS1PORT_I1_IMPLEMENT.md`
  (rulings C1 to C8), with `docs/APA.md` in the same worktree.
- **Exercises:** main's code at `6010c96e`; DS1's harness and receipts; the consumer call sites; CPU probes of the
  installed engine's signatures with CUDA hidden.
- **Does not cover:**
  - any edit to product code in a repository;
  - consumer repositories (read only);
  - GPU runs;
  - the switch round itself;
  - promotion.
- **Operand census:** every public APA inference entry and its native route (W1); every `TC_APA_SP` guard (W2); every
  consumer call site (W3).
- **Baseline isolation:** main `6010c96e` is the base; nothing is merged or built.
- **Required evidence:** `ROUTE_MAP.json`; `EXPERIMENTAL.md`; `CONSUMERS.json`; `DESIGN.md`; `REGISTRATION_DRAFT.md`;
  `REPORT.md`; `INSTRUMENTS.log`.
- **Forbidden configuration:**
  - edits outside the writable set;
  - git writes of any kind (including object writes);
  - GPU use;
  - deletes.

## Seat and rules

Codex gpt-6.2-sol, xhigh effort.

**Rules:** read `/mnt/Shared/HOUSE_RULES.md` and `/mnt/ForgeRealm/Project-Tensor/AGENTS.md` first. This order is
immutable.
- No git writes, no subagents, no background waits. Every command runs under a `timeout` of at most 30 minutes.
- **No deletes:** never `rm`, `rmdir`, `unlink`, `git clean`, `find -delete` or an inline delete call. Leave and list.
  `/tmp` scratch may be left in place.
- **No GPU:** every command runs with `CUDA_VISIBLE_DEVICES` empty. Never call `forge-gpu-run` except with
  `FORGE_GPU_DRY_RUN=1`. Never run `compute-sanitizer`.
- No builds. A CPU probe that imports the engine runs with `CUDA_VISIBLE_DEVICES` empty, under an `RLIMIT_AS` of at most
  8,000,000,000 bytes, and only with at least 12 GB MemAvailable. Never start a systemd scope.
- Stop below 40 GB free on `/mnt/ForgeRealm`.
- **Wall:** 5 hours. Your final message is the report; also write `artifacts/apa_ds1def/REPORT.md`.
- **Prior art:** follow `AGENTS.md`. Known: row pitch for strided tensors (NumPy strides, cuBLAS leading dimensions);
  in-place and paged KV caches (vLLM, Kwon et al. 2023; FlashAttention's `flash_attn_with_kvcache`, Dao 2023; static
  KV caches in Hugging Face Transformers). Write "no prior art known to me" where none applies.
- The remote is public: no personal names, no raw quotes, home paths as `$HOME/...`.

**Staged-line form for the draft** (W5): `forge-gpu-run --min <seconds, at most 480> --max 540 --label ds1def-<line>
-- timeout <≤500>s ...`. Each step script runs `forge-gpu-lease-check --require-held` before any engine or CUDA import
and refuses on a non-zero exit. Each line writes under its own new directory and refuses to start if it exists.

## Registration checklist (order-lint)

- **L01:** the instruments are git (read-only), grep or rg, and python3 (CPU probes with CUDA hidden). Run each with
  `--version` first and record the outputs in `artifacts/apa_ds1def/INSTRUMENTS.log`.
- **L02:** n/a (no GPU lane runs in this round; the draft names each staged line's smoke as its dry run).
- **L03:** n/a (no share is gated).
- **L09:** n/a (no identity gate runs here; the draft states its compare rules).
- **L10:** n/a (no identity gate runs here).
- **L16:** the cheapest passing design would flip a flag inside the SP route, which no consumer calls, and call that
  the default. Excluded: ruling 1 requires each option to say which layer it reaches, and W3 maps every consumer call
  site to what it would change.
- **L17:** n/a (no visual or experiential output).
- **L21:** `*.json` is git-ignored here; the lead force-adds the receipts after screening. This order is the
  registration, tracked under `orders/`.
- **L31:** ruling 1 keeps the owner's speed requirement as the default; an option that keeps it opt-in is reported as
  such, not chosen silently.
- **L35:** if a question cannot be answered as written, say why and answer what can be.
- **L38:** n/a (no test is edited).
- **L41:** n/a (no mutants run; the draft carries DS1's five stride mutants).
- **L45:** n/a (no GPU line runs).
- **L56:** (a) tool slips go under Deviations: re-run into a fresh path and continue; (b) at most 3 repairs of your own
  probe scripts, none changing what a work item asks; the STOP list is the free-space stop and the wall.
- **L58:** every command runs with `CUDA_VISIBLE_DEVICES` empty.
- **L59:** the start record is the `SHIM-RUN` line of `logs/apa_ds1def_r1.log`.
- **L64:** reads are this worktree, the DS1 lane, production (read-only git) and the consumer roots (read and grep).
- **L65:** no deletes, in the leave-and-list form.
- **L67:** writes are text receipts under `artifacts/apa_ds1def/` and probe scratch under `/tmp/ds1def_*`, well under
  1 GB. Free space at sealing: 49 GB on `/mnt/ForgeRealm`; stop below 40 GB. `/tmp` is on the root disk (58 GB free);
  stop below 20 GB there.
- **L79:** `FORGE_GPU_DRY_RUN=1` returns 78 without a device check; the draft says each staged line uses it once.
- **L82:** n/a (no product file is writable).
- **L99:** the lead's readings before sealing are the three bullets under Why: the SP route's entries and lines, the
  eight `TC_APA_SP` guards, and the consumer counts (GRM 14 sites in 5 `core/` files, GRAPA 3 in 2 files, Voice 0).
  Re-check them first and record any difference.
- **L109:** helpers run as `python3 -B -P`; none shares a standard-library module name.
- **L114:** big jobs rlimit 8000000000 bytes (CPU probes only); none needs systemd in the seat.
- **L117:** n/a (no gradient in this round; W3 records training call sites without changing them).
- **L118:** the consumers of the entries the switch would change are W3's census (product callers, tests, consumer
  sites).
- **L125:** n/a (no GPU line is staged to run in this round; the draft requires `--require-held` in each step script).
- **L128:** n/a (no arm-swapping runner).

## Done

Your final message gives, verbatim:
- W1's route table for decode and prefill, with every per-step copy and the entries DS1's speed lines called;
- W2's missing evidence per guarded family;
- W3's counts and each consumer's change;
- W4's options, the recommendation, and the owner and lead points;
- the draft's gate list;
- the deviations;
- every file written.
