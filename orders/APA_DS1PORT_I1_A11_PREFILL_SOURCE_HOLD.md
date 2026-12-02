# APA-DS1PORT-I1 Amendment 11: the 32K SP-tk8 out-of-memory comes from the harness holding every layer's compact prefill K; stop the hold, remove F, carry main's current p1f1 test, stage r9 (Codex; no GPU; harness only)

Amends: `orders/APA_DS1PORT_I1_A9_SPTK8_32K_MEMORY.md` (`0ad3b4251`) and A10 (`c8eda85ea`). The live tree is r8C as the
lead applied it (`99052c058`); the r8 GPU receipts and A9.5's receipt are committed up to `3256ee0af`. A9 and A10 stand except where this
amendment changes them. This file is registered before the round starts and is immutable. This is repair 1 of A9's
allowance of 2 (L56).

YOUR WRITABLE TARGET is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1port`,
limited in this round to `artifacts/apa_ds1port_impl/r9_staging/` and scratch under `/tmp`. Edits, scratch exports and
dry runs there are AUTHORIZED. Every change to a live file is staged there as payload, never written live. No product
edit, no rebuild, no GPU. The live seal files (`STAGED_MANIFEST.json`, `STAGED_MANIFEST.sha256`), every file the live
seal hashes, and `gpu/` stay untouched. Write documents with quoted heredocs or with Python, never by shell-expanding
text that contains commands.

## Why

- **A9's result.** A9.2 ruled C (torch's cached-unallocated bytes, 765,686,784, exceeded every probe's 47,513,600-byte
  shortfall). With F applied, the r8 GPU run still failed all 13 32K lines at the same call (`Vt.slice(2, 0, nk)`,
  `apa_ab1_arms.py:314`, `cudaMallocAsync failed: out of memory`). F did not rescue the cell, so A9's acceptance fails.
  A9.5 passes: 247 of 247 receipts on 69 lines equal r7 (`artifacts/apa_ds1port_impl/A95_R8C.json`), so F changed no
  output.
- **What the A9.1 receipts show when every device byte is accounted** (lead analysis of
  `gpu/sptk8-memory-*-q17-32768-r8/memory.json`; total 12,450,922,496 bytes):
  - torch's reserved bytes stay flat at 4.40 GB through the prefill;
  - the arm's store (`nbytes()`, 5,190,094,336 bytes) is allocated at arm start and does not change;
  - the rest, total − free − torch reserved − store, rises from 815,559,168 bytes at arm start to 2,843,505,152 bytes at
    the failing allocation: +2.03 GB, about 134 MB per 2,048-token chunk;
  - the rise is the same in both builds and both jobs.

  So the growing consumer is outside torch and outside the declared store. F could not reach it.
- **The cause candidate.** `SPLayer.forward`'s prefill branch keeps `self.prefill_source = kp`
  (`apa_ab1_arms.py:316`). `kp` is the engine slice `Kt.slice(2, 0, nk)`, a compact copy of the layer's K up to the
  current position.
  - Every layer holds its copy until the next chunk replaces it with a larger one, so the hold grows by 2,048 bytes per
    token per layer: about 1.7 GB of the 2.03 GB rise at the failing sample (28 layers × 30,720 or 28,672 rows ×
    2 KB). The rest is allocator rounding and the current layer's transients.
  - Round 3 added the hold (`197d67aab`, log `logs/apa_ds1port_impl_r3.log:9118`). DS1's harness on `apa-2p`
    (`60f5815d7`) has no such hold.
- **Why round 3 added it (main's contract, read by the lead).**
  - `ApaSpq1Workspace` binds its exact K source through a weak reference (`apa_packed.py:194-198`, `:208-229`; P1R-F08 R8).
  - The first `append_pitched` after compact appends is a transition. It refuses unless the bound compact prefill
    source is still alive (`tensor_cuda/tensor_cuda/__init__.py:1785-1793`, "pitched transition requires the bound
    compact prefill source").
  - The native pack then copies that compact prefill into the capacity backing
    (`tensor_cuda/src/apa_spo/packed_launcher.cuh:234`, `if(prefill)copy_rows(k,*prefill,0)`).
  - So P's arms whose decode is pitched (`apa_ab1_arms.py:300`: tk8, or `sp_entry` other than `variantB`) need the
    compact source alive until their first decode append. Build B never takes the transition, so for B the hold does
    nothing.
  - The harness already writes every prefill row into the backing itself (`Kv`, `Vv`), so for the harness the
    transition's copy is redundant.
- **`suite-045-01`, the one other r8 failure** (`gpu/suite-045-01-r8/`): both builds fail
  `test_r9_non_packed_module_raises_clear_error_before_allocating` the same way, and the pair differs only in the
  failure text's module entry list.
  - The port's copy of `tensor_cuda/tests/test_apa_p1f1_cpu.py` (from `7a21f68e`) hard-codes production's installed
    engine (`/mnt/ForgeRealm/Project-Tensor/tensor_cuda/tensor_cuda/_tensor_cuda.cpython-312-x86_64-linux-gnu.so`)
    as the non-packed module.
  - Production installed a packed build on 2026-12-01 at 14:14 (sha256 `e6b35ed3…`; it no longer holds "built without
    TC_APA_PACKED"), after the seal.
  - TV1 (production main `ed346be0`) already changed the test to read `APA_P1F1_NON_PACKED_MODULE` and to skip by name
    when it is absent. At the port's merge, main's version is what lands.
- **Lead registration gaps behind A9.** A9.2's rule tested torch's cached bytes, a necessary condition for F to help but
  not a sufficient one. Its probes bypassed F, so the rule never saw F act. It also ruled before the residual bytes were
  accounted. This amendment's rule observes the fix acting and accounts every byte.

## Amendment A11

- **A11.1, census (L118, before any edit).**
  - Every harness site that keeps a K or V source alive beyond its own step: `prefill_source`, and round 3's
    `prefill=` and `compact_k=` holds in the copied harness scripts (`IDENTITY_COPY.py`, `CAPACITY.py`, and any other
    from the r3 log's edit list). For each, give file:line, which arms, builds and jobs execute it, and whether the
    contract above needs it.
  - Which arms take the pitched transition (P, decode pitched) and which never do (B; P with `variantB` and no tk8).
  - Every staged line that executes `SPLayer.forward` (the re-run set; compare it with the F-caller lines in r8C's
    re-run list and explain any difference).
- **A11.2, fix G (harness only, the operand-lifetime and call-shape allowance of Amendment 1).**
  - **The constraint:** after any layer's prefill step returns, no compact K or V copy of that layer remains referenced
    by the harness, in either build.
  - **B:** no hold.
  - **P arms whose decode is pitched:**
    - Append the prefill through `append_pitched` from the first chunk, the way the pitched decode branch already does
      (`apa_ab1_arms.py:331-340`): the engine writes the new K and V rows into the capacity backing, and the harness
      does not write them itself. The workspace then binds the backing, never a compact source, so no transition
      occurs.
    - Contract facts for the call (from `__init__.py:1748-1801`; quoted so you need not open that file, see L74):
      - signature `append_pitched(k, *, rows, S, k_row_stride, valid_rows, v=None, v_rows=None)`;
      - `S == start + rows.shape[2]`;
      - `rows` and `v_rows` must not share storage with the backing;
      - on the first append (`start == 0`, no backing bound) it binds `k` as the exact source;
      - later appends refuse any `k` that is not that backing at its bound revision.
    - The prefill attention may read transient slices or views of the backing; none outlives its layer step.
  - **P arms whose decode is compact:** compact append without a hold.
  - **If no harness design meets the constraint without a product edit, stop and report.** That is a product ruling
    for the lead.
  - **Port note:** in the report, give one line for the promotion record. Callers that prefill compact and decode
    pitched hold a compact K copy (2 bytes × D per row per KV head per layer) until the transition.
- **A11.3, remove F.** Remove A9's `torch.cuda.empty_cache()` (`apa_ab1_arms.py:304-306`) and the probe's bypass of it.
  Its test failed. The A9.1 probe instrumentation stays unchanged.
- **A11.4, the decision rule (sealed now; the lead applies it to the r9 probe receipts, which run first).**
  - Re-run the four A9.1 probe lines with G as `-r9` lines.
  - For each probe, the residual is total − free − torch reserved − Σ store bytes. Its rise is the residual at the last
    sample minus the residual at arm start. In r8 the rise was 2,027,945,984 bytes.
  - **G acts:** all four probes end `prefill_complete`, and each rise is ≤ 300,000,000 bytes. That bound covers one
    layer's transient K and V slices and TQ4 reconstruction at S = 32,768 (about 0.2 GB) plus allocator rounding. The
    lead then runs the rest of the r9 queue.
  - **Residency:** a probe fails and its rise is ≤ 300,000,000 bytes. The lead stops the queue before the 32K lines,
    rules the cell a capacity limit under L165, and asks for the r8R-style limitation as a new amendment, with the
    owner's every-cell conflict reported.
  - **G does not act:** any rise > 300,000,000 bytes. The lead stops the queue before the 32K lines and diagnoses. No
    further fix is guessed.
- **A11.5, carry main's p1f1 test.**
  - Stage `tensor_cuda/tests/test_apa_p1f1_cpu.py` byte-identical to production main `ed346be0`'s copy (sha256 of
    `git show ed346be0:tensor_cuda/tests/test_apa_p1f1_cpu.py` starts `0f1695c8`).
  - The suite step sets `APA_P1F1_NON_PACKED_MODULE` per arm to that build's non-packed export where one exists. P has
    one: `tensor_cuda/build-ds1port/P_nonpacked`, module sha256 `6715a339…`. For a build without one, the test takes
    its named skip in that arm; state which.
  - Re-seal the shards that hold this file under the seal's rules.
  - Census (L118) every consumer of the old hard-coded path, with the grep command and output.
- **A11.6, content check.** Extend A9.5's script (`scripts/apa_ds1port_a9_content.py`, staged) to accept `r9`. Every
  arm that completed in r7 on an r9 re-run line must give content equal to r7, timing excluded.
  - Dry-run it on the r7 receipts against themselves (exit 0) and against a deliberately edited copy (non-zero).
  - The 32K SP-tk8 arms never completed before. Their content oracle is the line's own B and P checks inside its
    registered exit.
- **A11.7, the r9 re-seal (one alternative).**
  - **Re-run with `-r9` folders:**
    - the four probes;
    - every line from A11.1's `SPLayer.forward` census;
    - the shards from A11.5;
    - the mutants.
  - **Carried over:** every other line keeps its accepted folder (r7 or r8).
  - **Seal mechanics:** `base_ok` points at accepted folders, and the step script's line-name rule accepts `-r9`. The
    seal re-hashes builds, modules, CPU receipts and inputs; any digest that differs from r8C outside this round's diff
    is a stop.
  - **Dry runs:** every re-run line dry-runs to exit 78 (`FORGE_GPU_DRY_RUN=1`).
  - **Run order for the lead:** the four probes, then the 32K copy and speed lines, then the rest. Timing lines keep
    their quiet-CPU hold. Mutants run last and only if every `base_ok` folder holds its registered exit.
  - **Staging:** the payload, manifest, sidecar, `APPLIED.sha256` and `APPLY_R9.md` go under `r9_staging/`. Do not
    execute it.

## Gates

- **G1, census:** A11.1 complete with file:line and the grep commands and outputs.
- **H1:** as A5.6, unchanged script; every row passes in a scratch export with r9 applied.
- **H2:** as A8.2, for every runnable r9 line, with no wrapper of the sealed tools and the NVIDIA device nodes absent.
  The `suite-045-01` row and every re-run row pass.
- **G2, host proof of G:**
  - On the host path (torch CPU stand-in or the A7 tracer), after each prefill layer step no compact K or V copy of
    that layer is still referenced. Show it by weak reference or a live-object count, in both builds, for the copy and
    speed jobs' SP and SP-tk8 arms.
  - P's pitched-decode arms reach decode without calling the transition (no `prefill=` operand).
  - Every output H1 compares is unchanged.
- **G3, diff:** product files and build trees are byte-identical to the live tree at the dispatch commit (HEAD when you
  start; record its hash first). Compare each payload file with its live counterpart there; `git status --porcelain
  --ignored` at the end shows nothing new outside `r9_staging/` beyond the start listing. The r9 payload touches only:
  - `apa_ab1_arms.py`, plus any harness file A11.1 names;
  - the step and seal scripts' suffix and env rules;
  - A11.6's script;
  - the carried test file, byte-identical to `ed346be0`'s.

  Show it as `PORT_A11.patch`.
- **G4, re-seal:** the r9 manifest is staged; every re-run line dry-runs to exit 78 in the scratch export; the carried
  list matches its receipts (exit and folder); A11.6's dry runs give 0 and non-zero as stated.
- **G6:** writes only in this round's writable set; the live seal files and every file they hash are byte-identical
  before and after (sha256 at start and end); no GPU; no git writes; nothing deleted.

**Registered acceptance.** Your part passes when G1 to G4, H1, H2 and G6 pass. The round is accepted when all of the
following hold:
- the lead applies r9 and its L160 passes;
- A11.4 rules "G acts";
- every r9 re-run line gives its registered exit on the GPU;
- A11.6 passes.

DS1PORT-COMPACT-TIMING (A6.1's bar) stays an acknowledged defect for a later amendment; it is not in this round.

## Mechanism & scope

- **Measures:**
  - whether the 32K SP-tk8 cells fit this card once no layer holds a compact prefill copy;
  - where every device byte goes during that prefill;
  - whether the carried p1f1 test runs as main runs it;
  - the mutants.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1port/orders/APA_DS1PORT_I1_A9_SPTK8_32K_MEMORY.md`
- **Exercises:**
  - `SPLayer.forward`'s prefill and decode branches (`apa_ab1_arms.py`);
  - the copy and speed jobs' sessions (`apa_ab1_jobs.py`);
  - the A9.1 probe;
  - `append_pitched` from the first prefill chunk;
  - the suite step's environment;
  - the content check, H1, H2 and the r9 seal.
- **Does not cover:**
  - product behaviour (unchanged), including the transition's copy and its R8 checks;
  - A6.1 compact timing;
  - A1.2's two-device witness (A5.4);
  - ENG-STALE-LAST-ERROR;
  - promotion.
- **Operand census:** A11.1 (holds, transition arms, `SPLayer.forward` lines) and A11.5 (consumers of the hard-coded
  non-packed path).
- **Baseline isolation:** as the order: main `7a21f68e` is Build B; the r7 build trees are reused unchanged.
- **Required evidence:**
  - the census;
  - `PORT_A11.patch`;
  - G2's host proof;
  - H1 and H2 receipts;
  - the r9 manifest, sidecar and `APPLY_R9.md`;
  - the re-run and carried lists;
  - the dry-run exits;
  - A11.6's dry runs;
  - live seal hashes before and after;
  - the report.
- **Forbidden configuration:**
  - any product edit or rebuild;
  - any change to the model, prompts, S, chunk size, decode steps, arm lists or expected exits;
  - any change to the transition's checks;
  - a wrapper, shim or hook that changes a tool or call the sealed code makes during H2;
  - a write to the live seal files or to `gpu/`;
  - executing `APPLY_R9.md`.

## Registration checklist (order-lint)

- **L01:** as A5; append versions to `artifacts/apa_ds1port_impl/preflight_L01_A5.txt` (bwrap included).
- **L16:** the cheapest passes, and what excludes each:
  - Drop the 32K SP-tk8 arm, or shrink S or the chunk. Excluded: forbidden configuration.
  - Delete the hold and let P's transition refuse, or catch the refusal. Excluded: G2's host proof, and the lines'
    registered exits on the GPU.
  - A G that changes content. Excluded: A11.6 against r7.
  - A G that frees nothing. Excluded: A11.4's rise bound, sealed before the run.
- **L17:** n/a (no visual or experiential output).
- **L31:** the owner's bar (upper bound under 2.0x FLASH in every cell) is unchanged. The residency branch reports a
  missing cell to the owner as a conflict.
- **L36 (timing):** n/a; this amendment has no timing gate. G moves P's prefill appends and removes the transition copy
  from P's first decode step. The speed lines re-run and the lead scores them under the owner's bar. Report whether the
  first decode step falls inside the timed region.
- **L48:** every staged line runs as written from the worktree root through the real `forge-gpu-run`; H2 runs the same
  argv on the host.
- **L56:** this is repair 1 of A9's allowance of 2.
- **L59:** the registration is this amendment's commit; the start record is the `SHIM-RUN` line of
  `logs/apa_ds1port_impl_a11.log`.
- **L67:** NVMe floor 20 GB with a wait (L164); `/tmp` 20 GB stop; no rebuild; the scratch export is about 2 GB.
- **L74:** filter-risk files not opened:
  - `scripts/apa_ds1port_harness/replay.py`, `recovery.py`, `apa_ab1_interop.py`, `DS1_GPU_RUNNER.py`,
    `apa_ab1_common.py` and `scripts/apa_ds1port_host.py`;
  - `tensor_cuda/tensor_cuda/__init__.py` (8 hits; the contract facts are quoted above);
  - every native source under `tensor_cuda/src/`.

  They are run by their existing commands and hashed, never opened, printed or diffed. Grep of the files this round
  edits or reads (`apa_ab1_arms.py`, `apa_ab1_jobs.py`, `apa_ds1port_step.py`, `apa_ds1port_seal.py`,
  `apa_ds1port_a9_content.py`, `apa_ds1port_test_inputs.py`, `tensor_cuda/tensor_cuda/apa_packed.py`, and both copies
  of `test_apa_p1f1_cpu.py`) for `ctypes|CDLL|cudaMalloc|cudaMemcpy|cudaFree|data_ptr`: 0 hits each. Grep
  `IDENTITY_COPY.py` and `CAPACITY.py` the same way before opening them; on a hit, list them as not opened and take
  their holds from the r3 log. On `SHIM-DONE exit=69` the lead re-routes to a Claude seat.
- **L76:** the lead writes nothing in the writable set while you run; the lead's GPU runs write only under `gpu/`.
- **L79 host proof:** G2 and H1 prove the hold is gone and the outputs are unchanged on the host. The GPU proves the
  memory (A11.4) and the engine's acceptance of the pitched prefill appends. Staged lines dry-run with
  `FORGE_GPU_DRY_RUN=1` (exit 78, no lease). Multi-device or large lines: none beyond A5.4's (1 GPU, 12 GiB).
- **L81:** source records: A11.4's r8 numbers come from `gpu/sptk8-memory-*-q17-32768-r8/memory.json` (committed
  `1a32b3006`, sha256 in that commit's message). The carried test comes from `git show ed346be0:…`.
- **L114:** a big-jobs seat is launched in a MemoryMax=14G scope; none needs systemd in the seat.
- **L118:** consumers of the prefill K source: A11.1's census of holds, transition arms and `SPLayer.forward` lines.
  Consumers of the non-packed module path: A11.5's grep. Each is governed by G, or is carried unchanged with the reason.
- **L160:** new files listed by the seat (`git status --porcelain -uall`). The lead re-runs H1 and H2 on a git archive
  of the lead's commit after applying r9, with build trees bound read-only and the NVIDIA device nodes absent. Gates
  that rewrite sealed files in place run after every gate that checks the seal, or write to scratch.
- **L162:** oracle as Amendment 2. Adaptations: call shape and operand lifetime of the prefill appends only. Cases,
  expected values and assertions never change. Refusal order as Amendment 2.
- **L165:** 32K SP-tk8 fails under B and P (`gpu/sptk8-memory-{copy,speed}-{B,P}-q17-32768-r8`,
  `gpu/copy-q17-32768-r8`, `gpu/speed-q17-32768-{01..12}-r8`); split: torch reserved 4,401,922,048 / allocated
  3,636,235,264, engine pool not exposed (residual total − free − torch reserved − store 2,843,505,152, rising
  2,027,945,984 over the prefill), device free 15,400,960 (`gpu/sptk8-memory-copy-B-q17-32768-r8/memory.json`);
  measured by A11.4 before ruling. The cell is not ruled a capacity limit here; only A11.4's residency branch leads to
  a ruling.
- **All other lessons:** as answered in the order and Amendments 1 to 10, unchanged.

## Rules

As the order. Read `/mnt/Shared/HOUSE_RULES.md` and `/mnt/ForgeRealm/Project-Tensor/AGENTS.md` first. NO git writes. NO
subagents. No background waits. No deletes (`/tmp` is exempt). No GPU. No walks of `/` or `/mnt`. Never write into
Project-Voice or production Project-Tensor (read `ed346be0`'s test file with `git show` only). RED honesty. Lean code:
no explanatory comments; the CHANGELOG entry goes in your final message. Prior Art Directive applies. Ceiling: 3 hours.

## Done

Your final message is the report:
- A11.1's census with file:line, and G with file:line; `PORT_A11.patch`;
- G2's host proof; H1's result; H2's table summarized by step, with every re-run row and every failing row listed;
- the r9 seal, the re-run and carried lists, and the dry-run exits; A11.6's script and its dry runs;
- A11.5's census and which arms run or skip the carried test;
- the port note; whether P's first decode step is inside the timed region;
- live seal hashes before and after; every file you created (`git status --porcelain -uall`);
- deviations, prior art and the CHANGELOG entry.
