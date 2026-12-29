# CARRY-S0: design survey for a length-invariant SP running-max carry (Codex seat; CPU only; no product edits)

**Dispatched 2026-12-26** on branch `carry-s0` at `0e3fecfe0` (production main). This is a reading and design order.
You write a census, a CPU model on captured activations, and a design with a draft A/B registration. The lead
registers any A/B and any implementing round from your draft. You change no product file.

## The question (register row PX1-SP-CARRY)

SP selection refines key j when its 4-bit bulk score is at least `running_max - delta`. Two conventions for the running
maximum ship today:
- **Decode** (L = 1, the public packed route) uses `carry="partition"`: the maximum resets at each contiguous 2048-key
  partition (`tensor_cuda/src/apa_sp1_1.cuh:2-3`; `tensor_cuda/tensor_cuda/apa_packed.py:548`).
- **Prefill** (L > 1) carries the whole-row maximum from key 0 (`tensor_cuda/src/apa_spo/packed_prefill.cuh:5-6`;
  `apa_packed.py:494-497,531`; the dense prefill kernel in `kernels.cu` likewise).
- `ApaDecodeSession` runs EB3 with row carry, and the packed decode already accepts `carry="row"`
  (`tensor_cuda/src/apa_spo/launcher.cuh:150,217`). `docs/APA.md:126-127` says the two conventions agree only for
  S ≤ 2048.

So the same absolute query can select different keys depending on how a call splits (L, S). PX1-R1's exact-arithmetic
example: with a 2048-token past, (L, S) = (1, 2049) and (2, 2050) share the query at position 2048; decode resets at
key 2048 and refines it, prefill does not; ideal outputs 0.00356 and 0.00048. Source:
`git -C /mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa show ed32d4dba:artifacts/px1/LEAK.md`, the section
"SP and block selection". The survey `docs/ENG9_S0_BACKLOG_SURVEY.md` section 14 lists three options:
- (i) decode adopts row carry;
- (ii) prefill adopts partition carry by absolute key index (reset at multiples of 2048);
- (iii) keep both and document the selection as (L, S)-dependent beyond 2048 keys (today's state).

## What you deliver

1. **Census** (`artifacts/carry_s0/CENSUS.json`, and a table in `DESIGN.md`): every engine site that forms an SP refine
   decision, with file:line, its carry convention, whether it is a default route, and which entry reaches it. Cover at
   least `kernels.cu`, `apa_sp1_1.cuh`, `apa_spo/launcher.cuh`, `packed_launcher.cuh`, `packed_prefill.cuh`, `d1.cuh`,
   `eb2b.cuh`, `eb3.cuh`, `eb4.cuh`, `baseline_dump.cuh`, `bindings.cpp`, `apa_packed.py` and `apa_decode_session.py`.
   Then grep (read-only) the consumer roots `/mnt/ForgeRealm/Project-Voice/engine`, `/mnt/ForgeRealm/GRAPA-Native-LLM`
   and `/mnt/ForgeRealm/GraftRepository/core` for callers of each entry, and say which consumer reaches a partition-carry
   route by default.
2. **CPU model** (`scripts/carry_s0_model.py`, receipt `artifacts/carry_s0/CPU_MODEL.json`): on captured Q and K, compute
   per (model, layer, KV head, query position) the refined-key set under partition carry and under row carry, with the
   bulk score and `delta` exactly as the route computes them (use the package's CPU reference arithmetic where one
   exists, cite it; otherwise a NumPy model of the cited kernel lines, labelled as a model). Report:
   - the fraction of query positions whose refined set differs, and the mean and p95 symmetric difference in keys;
   - the refined-key count under each convention (the cost proxy);
   - for query positions past 2048 only, since below that the two agree by construction (check that they do: a
     self-check row);
   - PX1's exact-arithmetic example reproduced as a fixed row.
   Inputs (read-only, census the files first and record their sha256):
   - `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_spq3/artifacts/apa_spq3/captures/`
     (Qwen3-1.7B and Qwen3-4B, one 8,192-token wikitext-2 sequence, 6 layers per model; `docs/APA_SPQ3_REPORT.md`);
   - `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_mx4cap/artifacts/apa_mx4cap/`
     (32K captures; read its own README or registration first to find the arrays). If either set lacks what the model
     needs, say so and use the other; synthetic inputs only as a labelled supplement.
3. **Design** (`artifacts/carry_s0/DESIGN.md`): for each of options (i), (ii), (iii): the code sites that change, the
   extra work (for (i), the prefix maximum over earlier chunk maxima per head), the selection change measured by the
   CPU model, the consumer-visible effect, and which existing tests pin the current convention (find them by
   `rg -l`; see the filter list below for what you may open).
4. **Draft A/B registration** (a section of `DESIGN.md`, for the lead to register): arms, the quality measure, the
   speed measure, data, seeds, the sealed decision rule, mutants or controls, GPU lines with time estimates, and the
   cheapest result that would pass while missing the objective. Use the house quality harness and bar: KL(flash ‖ APA)
   over the FP32-vs-flash floor, bar 1.5 times the floor (AB-1's rule; `docs/APA.md:142-144` and `:205-216`, receipt
   path cited there). The rule keeps today's conventions unless the length-invariant option clears the stated bars.
5. **Prior art** heading in `DESIGN.md` (Prior Art Directive in `AGENTS.md`): at least BLASST (arXiv 2512.12087), the
   running-max refine criterion; Flash-Decoding (2023), split-KV partitions; Thinking Machines Lab (2025),
   batch-invariant kernels. Mark anything you cannot verify "unverified, lead to check" with search terms.

## Writable target

YOUR WRITABLE TARGET is this worktree's `artifacts/carry_s0/`, `scripts/carry_s0_*.py` and `scratch/carry_s0/`
(scratch, not committed). Writes there are AUTHORIZED. Every other path is read-only, including all product files,
every other worktree and the capture folders. Point `TMPDIR` at `scratch/carry_s0/`.

## House rules (you are not covered by Claude hooks; these bind you)

- **No deletes:** never remove, truncate or overwrite-to-empty any file or folder, anywhere. Superseded files of your own
  go under `artifacts/carry_s0/superseded/`.
- **No git commands that write** (no commit, add, checkout, stash, reset, branch, worktree). Read-only `git show`,
  `git diff`, `git log` are fine. **No subagents.** No background waits: run each step to completion.
- **No GPU:** never run `forge-gpu-run`, `compute-sanitizer` or anything that initialises CUDA. Set
  `CUDA_VISIBLE_DEVICES=99` for every Python process. No builds.
- Never kill a process you did not start. Never walk `/`, `/mnt` or `/mnt/Shared` recursively; name repo roots in every
  search.
- **Memory:** load captures one layer at a time (memory-map where possible) and keep each process under 4 GB resident.
  Check `MemAvailable` before each model run and stop if it is under 12 GB. Run Python with `nice -n 19` and
  `python3 -B`.
- **Write as if public:** no personal names; home paths as `os.path.expanduser('~/…')` or `$HOME/…`; other projects'
  code cited as file:line, never copied into receipts.
- **Lean code:** no comment says what a section does or why; docstrings one line at most. The why goes in `DESIGN.md`.
- **Files you must not open** (list names with `rg -l` only, never read their contents): anything under `tc_signal/`,
  `tensor_cuda/tests/support/`, and any test or script that imports `ctypes` or names `LD_PRELOAD`. Before opening a
  test or script, run `rg -l 'ctypes|LD_PRELOAD' <file>`; if it matches, do not open it, and note it in `DESIGN.md` as
  "not read (filter)".
- A result you could not get is reported as not run, with the reason. A failed self-check is a result, reported with
  its receipt.

## Mechanism & scope

- **Measures:** how often partition and row carry select different keys on real captures past 2048 keys, what each
  option costs, and a registrable A/B that settles PX1-SP-CARRY without the owner.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/docs/ENG9_S0_BACKLOG_SURVEY.md`
- **Exercises:** engine sources by reading; the CPU model on the SPQ3 and MX4CAP captures; consumer roots by grep.
- **Does not cover:**
  - any GPU run, build or product edit;
  - speed on the device (the draft only estimates it);
  - EB2b/EB4 block-precision selection, which is a different rule (census it, do not model it);
  - the memory line.
- **Operand census:** the captured Q/K arrays (shapes, dtypes, sha256) and the `delta` each route uses, with file:line.
- **Baseline isolation:** today's conventions at `0e3fecfe0` are the baseline; the CPU model's self-check row shows the
  two agree for S ≤ 2048.
- **Required evidence:** `artifacts/carry_s0/CENSUS.json`, `CPU_MODEL.json`, `DESIGN.md`, and
  `scripts/carry_s0_model.py`.
- **Forbidden configuration:** GPU use, builds, product edits, writes outside the writable target, deletes, git writes,
  and opening the filtered files.

## Registration checklist (order-lint)

- **L01:** instruments are `python3` with NumPy and `rg`; confirm each with `--version` before the first run.
- **L09:** clock files none: a read-only design order.
- **L16:** the cheapest passing artifact is a design that asserts a difference rate without measuring it; excluded by
  the required `CPU_MODEL.json` with per-position rows and the S ≤ 2048 self-check.
- **L19:** the model checks each loaded capture array is nonzero and non-constant before use.
- **L58:** `CUDA_VISIBLE_DEVICES=99` for every process; compute-sanitizer is never run.
- **L59:** the registration is this file's commit; the start record is the shim's SHIM-RUN line.
- **L64:** reads are this worktree, the two capture folders, the fork's history by `git show`, and the consumer roots
  by grep.
- **L74:** filter risk <files not opened: everything under `tc_signal/` and `tensor_cuda/tests/support/`, and every
  test or script matching `rg -l 'ctypes|LD_PRELOAD'` (checked per file before opening)> on a Codex seat
  (gpt-6.3-astra).
- **L79:** n/a (no forge-gpu-run lines are staged or run).
- **L102:** n/a (no product edits).
- **L114:** big jobs: each process stays under 4 GB, with a 12 GB `MemAvailable` floor checked before each model run.
- **L127:** n/a (Codex seat; the seat writes its own `DESIGN.md`).
- **L178:** n/a (no Required step builds or edits).
- **L186:** n/a (no test outcome changes).
- **L196:** scratch is the worktree's `scratch/carry_s0/`; no exports, archives or suite copies are made.
- **All other lessons:** n/a (no gates, no product writes, no staged commands).

## Done

End with a final message that gives, verbatim:
- the census table (site, file:line, carry, default route, consumers reaching it);
- the CPU model's headline numbers per model and layer, with the self-check result;
- the option table (sites, extra work, selection change, consumer effect, tests pinning today's convention);
- the draft A/B registration;
- the files you read, the files you did not open (filter), and the commands with exit codes;
- the prior art.
