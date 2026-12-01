# ENG7-PX: fix the five causal-visibility defects PX1 confirmed on device, proven by PX1's own witnesses (Codex Astra; CPU; GPU lines staged)

Follows: PX1-R1 (Codex; order `eb5847e54`, analysis `ed32d4dba`, device receipts `1749b75cf` on branch `px1`). Base:
ENG6 at `be1ef7b55` (the engine merge candidate; ENG6's operand contracts hold here).
ID reuse: none

YOUR WRITABLE TARGET is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng7px` (branch
`eng7px`, at the commit carrying this order). Edits, builds and dry runs there are AUTHORIZED, limited to:
- product files `tensor_cuda/src/*` and `tensor_cuda/src/apa_spo/*` as the fixes need, `tensor_cuda/include/tc/*` and
  `tensor_cuda/tensor_cuda/nn.py`;
- new tests `tensor_cuda/tests/test_eng7_px_*.py` (existing test files stay read-only);
- new `scripts/eng7_*` files, `artifacts/eng7/` (new), `logs/eng7_*`, build trees `tensor_cuda/build-eng7/`;
- scratch under `/tmp/eng7_*`. Point `TMPDIR` at it.

**Read-only:** every other file here; the PX1 worktree
`/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_px1` (its `artifacts/px1/` report, `LEAK.md`,
`CENSUS.json`, CPU edges, `GPU_LINES.json`, device `gpu/*/result.json`, and `scripts/px1_*.py`); the production
repository (read-only git); and the consumer roots `/mnt/ForgeRealm/Project-Voice/engine`,
`/mnt/ForgeRealm/GRAPA-Native-LLM` and `/mnt/ForgeRealm/GraftRepository` (grep only). Never walk `/`, `/mnt` or
`/mnt/Shared` recursively.

## Why

PX1 found, and then confirmed on device, five paths where an earlier row of a causal forward depends on later inputs.
All are on production main; none is on a current consumer's traced path.
- **A01:** `nn.TransformerEncoderLayer(is_causal=True)` passes the flag into the `attn_mask` slot, so the layer is not
  causal (all 32 rows differ under the content test).
- **A02 / A03:** masked P@V (dense SDPA, composed APA) and the BK4 tile multiply zero weights by future V. A future
  Inf or NaN turns earlier rows into NaN.
- **A04:** the legacy and sink blends with `Lq = 0` keep a sentinel-masked key in both denominators. A future value gets
  weight at the sentinel score (max 0.58).
- **A05:** sparse GEMM APA allocates refinement slots chunk-wide from one shared atomic cursor. Later rows can displace
  an earlier row's refinement, and the result depends on arrival order.

## Lead rulings (binding)

- **A01:** pass `is_causal` by keyword so the layer is causal. `TransformerDecoderLayer` is the reference for the call
  form.
- **A02 / A03:** a masked key contributes nothing to the value sum, even when its V is non-finite. Mask by selection
  (the masked V term becomes an exact zero before it is added), keeping the summation order. On finite inputs, outputs
  stay bitwise equal to Build B. Any difference must be only the sign of an exactly zero output, and must be listed.
- **A04:** in the `Lq = 0` prebiased mode, a key at or below the sentinel (`bk <= -5000`) is masked everywhere: selection
  statistics, both denominators and the numerator. Inputs with no visible score at sentinel level stay bitwise equal to
  Build B.
- **A05:** refinement capacity is allocated per row (or per row and head), so no row can take another row's slots, and
  the result no longer depends on arrival order. Where the shared cap was never reached, results stay bitwise equal to
  Build B. Where it was, the change is intended; list it with its witness.
- **R1:** no input production serves correctly changes result or is refused, other than the listed intended changes
  (`artifacts/eng7/INTENDED_CHANGES.json`, written before any after-run).
- **Out of scope:** PACKED-CURRENT-DEVICE (it waits for the DS1 port, which touches the same launcher), the packed-SP
  carry convention (PX1-SP-CARRY), ENG-NARROW-RESIDUALS, and any length-invariant mode.
- **Gates on exports (L160):** Build B is a `git archive` export of `be1ef7b55`. Build P is an export of HEAD with your
  patch applied inside the export. Record the patch sha256 and every source sha256 in each receipt. Never gate the
  working tree.

## Gates

- **GW, PX1's witnesses (the acceptance test).** Copy `scripts/px1_witness.py` and `scripts/px1_lines.py` unchanged from
  the PX1 worktree, with their sha256 recorded. Bind them to Build P's module by path; the only change allowed is the
  module path and its sha256 pin, recorded as a diff. Stage every PX1 line against Build P under new IDs `eng7-<line>`.
  The registered reading is PX1's own:
  - the 19 lines PX1 scored BLOCKER must give NO_CONTENT_DIFFERENCE;
  - the 75 must stay NO_CONTENT_DIFFERENCE;
  - the 4 controls must still give CONTROL_DETECTED, the positive control first.
- **G1 (CPU):** new tests per finding, where a CPU path reaches it: A01 is checked at the call into attention; A04's
  sentinel rule is checked in a host reference. Each is killed by a mutant that reverts its fix.
- **G2 (staged):** Build B against Build P, bitwise, on finite inputs for every route the fixes touch: SDPA,
  causal-softmax and composed APA in three dtypes; BK4; the legacy blends without sentinel scores; and sparse GEMM APA
  below its cap.
- **G4 (CPU and staged GPU):** production's suite per test ID, Build B against Build P. Outcomes match, except the
  listed intended changes.
- **G5, mutants** (append only, registered before they run): one per finding that reverts its fix. Each must turn its
  GW lines back to BLOCKER, and the A01 and A04 mutants must also fail G1.
- **G6:** writes only in the writable set; no GPU; no git writes; nothing deleted.
- **Cost:** stage a timing line for each changed route, Build B against Build P on PX1's shapes, and report the change.
  Not a gate.

**Registered acceptance:** your part passes when G1, G4's CPU half and G6 pass, the mutants are built and staged, and
every line is staged and dry-runs clean. The round is accepted when the lead's GW, G2, G4 GPU and mutant lines pass and
the lead's L160 re-run passes. Then a blind cross-model review (Claude or Gemini).

## Mechanism & scope

- **Measures:** whether the five confirmed causal-visibility defects are fixed, judged by PX1's own device witnesses,
  with accepted results unchanged.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_px1/artifacts/px1/LEAK.md`
- **Exercises:** the attention routes named above, `nn.TransformerEncoderLayer`, the copied witnesses, the suite, and the
  staged lines.
- **Does not cover:** the out-of-scope items above; GPU runs (the lead runs them); promotion.
- **Operand census:** every caller of each changed entry (grep, file:line), with roles (product, test, script).
- **Baseline isolation:** Build B is ENG6 at `be1ef7b55`; production main `7a21f68e` is the consumer baseline.
- **Required evidence:** under `artifacts/eng7/`: the patch and its sha256, source maps, build receipts, G1 and G4 CPU
  receipts, `INTENDED_CHANGES.json`, the witness copy map, the staged manifest with dry-run exits, the mutant registry,
  and the report.
- **Forbidden configuration:** a gate on the working tree; editing a copied witness beyond its module binding; a knob
  that turns a fix off; a refusal of an input production serves correctly.

## Seat and rules

Codex gpt-6.2-astra, high effort. Read `/mnt/Shared/HOUSE_RULES.md` and `/mnt/ForgeRealm/Project-Tensor/AGENTS.md` first.
This order is immutable. NO git writes, no subagents, no background waits. Every command under a `timeout` (a build
60 minutes, anything else 30). **No deletes:** never `rm`, `rmdir`, `unlink`, `git clean`, `find -delete` or an inline
delete call; leave and list (`/tmp` scratch may stay). **No GPU:** `CUDA_VISIBLE_DEVICES` empty; `forge-gpu-run` only with
`FORGE_GPU_DRY_RUN=1 FORGE_GPU_RUN_LOG=/tmp/eng7_scratch/forge.log`; never `compute-sanitizer`. At most one CPU-busy job
at a time under `nice -n 19`, builds at most `-j4`, each started with `MemAvailable` at or above 12 GB; never start a
systemd scope. Stop below 40 GB free on `/mnt/ForgeRealm` or 20 GB on `/tmp`. Lean code: no explanatory comments; your
CHANGELOG entry goes in the final message. **Wall:** 6 hours. **Prior art:** follow `AGENTS.md` (known: FlashAttention's
causal masking, Dao et al. 2022; online softmax normalizer, Milakov and Gimelshein 2018). The remote is public: no
personal names, no raw quotes, home paths as `$HOME/...`.

## Registration checklist (order-lint)

- **L01:** git (read-only), patch, python3, cmake, nvcc (compile only), pytest and `forge-gpu-run` (dry run only;
  `--status` with the scratch log); versions in `artifacts/eng7/INSTRUMENTS.log`.
- **L03:** n/a (no share is gated).
- **L08:** copy each PX1 script byte for byte first, with its sha256 in `artifacts/eng7/COPY_DEPS.json`. Grep each for
  `__file__`, `dirname`, `bd0070a4` and `wt_px1`, and list every hit by file:line with its re-binding. Executables only.
- **L09 / L10:** GW compares PX1's saved output arrays as full-width integer views, rows ≤ i only, as PX1 sealed; G2
  compares all saved outputs bitwise. Run records and timings are excluded.
- **L16:** the cheapest pass would special-case PX1's witness shapes. Excluded: G2 covers each changed route at other
  shapes, G4 runs the suite, and the mutants must flip GW back.
- **L17:** n/a (no visual or experiential output).
- **L21:** `*.json` is git-ignored; the lead force-adds receipts after screening.
- **L41 / L47:** each mutant's expected failure comes from this order; the 19/75/4 split comes from PX1's device
  receipts (`1749b75cf`).
- **L48:** every staged line runs as written from the worktree root through the real `forge-gpu-run`.
- **L55:** selection masking keeps the summation order, so finite results are bitwise equal by construction, except
  the sign of an exactly zero sum; construct one such case and list it.
- **L56:** (a) tool slips go under Deviations: re-run and continue; (b) at most 3 repairs of your own scripts.
- **L58:** every CPU command runs with `CUDA_VISIBLE_DEVICES` empty.
- **L59:** the registration is this order's commit; the start record is the `SHIM-RUN` line of `logs/eng7_r1.log`.
- **L64:** reads are this worktree, the PX1 worktree, production (read-only git) and the consumer roots (grep).
- **L67:** builds and exports under `tensor_cuda/build-eng7/` and `/tmp/eng7_*` (about 10 GB for B, P and the mutants);
  free at sealing about 50 GB on each disk; staged lines check free space and stop below 25 GB.
- **L74:** filter risk none (masking and allocation fixes with differential witnesses; no fault injection or
  memory-safety review). On `SHIM-DONE exit=69` the lead re-routes to a Claude seat.
- **L76:** the lead writes nothing in the writable set while you run.
- **L79:** `FORGE_GPU_DRY_RUN=1` returns 78 without a device check; each staged line uses it once.
- **L103:** every staged line loads its build's module by path and refuses a sha256 other than the registered one
  before the lease.
- **L109:** helpers run as `python3 -B -P`; none shares a standard-library module name.
- **L114:** big jobs seat launched in a MemoryMax=14G scope; none needs systemd in the seat.
- **L117:** n/a (no gradient).
- **L118:** list every gate, line and test that reads the changed files, and say whether each runs here or is staged.
- **L125:** every step script checks `forge-gpu-lease-check --require-held` before any engine or CUDA import.
- **L160:** new files listed by the seat (git status --porcelain -uall); lead re-runs G1 and G4 CPU on git archive of the
  lead's commit.
- **L162:** oracle PX1's sealed verdict rule for the copied witnesses, Build B's observed outcome for every unchanged
  input; adaptations: the module path and sha256 pin only; refusal order n/a (no refusal changes).

## Done

Your final message is the report: each finding's fix with file:line, G1 and G4 CPU receipts, the witness copy map, the
staged lines (GW, G2, G4 GPU, mutants, cost) with dry-run exits, the intended-change list, deviations, prior art, the
CHANGELOG entry, the patch path, and every file written (`git status --porcelain -uall`, marked commit or scratch).
