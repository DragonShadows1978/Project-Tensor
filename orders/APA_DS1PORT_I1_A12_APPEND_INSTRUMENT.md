# APA-DS1PORT-I1 Amendment 12: the r9 logit lines fail because the logit step's append instrument assumes every append_pitched call is one decode row; census every consumer of the call, make the instrument account A11's prefill chunks, stage r10 (Codex; no GPU; harness only)

Amends: `orders/APA_DS1PORT_I1_A11_PREFILL_SOURCE_HOLD.md` (`6792e95eb`), A9 (`0ad3b4251`) and A10 (`c8eda85ea`). The
live tree is r9 as the lead applied it (`baf37ac5e`, seal `ff68cfdb`); the lead's L160 is `25b3fe769`. The r9 GPU
receipts, and the lead's list of r9 timed lines to re-run, are committed before dispatch; the commit named
`DS1 port r9 GPU receipts` is the base for G3 (record HEAD when you start). A9 to A11 stand except where this
amendment changes them. This file is registered before the round starts and is immutable. **This is repair 2 of A9's
allowance of 2, the last (L56).**

YOUR WRITABLE TARGET is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1port`,
limited in this round to `artifacts/apa_ds1port_impl/r10_staging/` and scratch under `/tmp`. Edits, scratch exports and
dry runs there are AUTHORIZED. Every change to a live file is staged there as payload, never written live. No product
edit, no rebuild, no GPU. The live seal files (`STAGED_MANIFEST.json`, `STAGED_MANIFEST.sha256`), every file the live
seal hashes, and `gpu/` stay untouched. Write documents with quoted heredocs or with Python, never by shell-expanding
text that contains commands.

## Why

- **r9's result.** A11.4 ruled G_ACTS: all four 32K SP-tk8 probes reached `prefill_complete`, with a residual rise of
  182,452,224 bytes each against the bound of 300,000,000 (r8: 2,027,945,984). `copy-q17-32768` and the twelve
  `speed-q17-32768` lines give exit 0. So G frees the hold, and the 32K cell runs.
- **The failure.** Every logit line (logit-cell and logit-window, q17 and q4) gives exit 2 against its registered 0.
  The P arm's log ends in `AssertionError` at `scripts/apa_ds1port_harness/append_rows.py:18`. Because `base_ok` then
  fails, the r9 mutants are skipped.
- **Cause (lead reading).** G sends P's pitched prefill through `append_pitched` one chunk at a time
  (`apa_ab1_arms.py:322`), so a call can carry many rows. The logit step wraps `ApaSpq1Workspace.append_pitched` with
  `observe` (`append_rows.py:6-26`) for the whole decode pass, prefill included. `observe` asserts that every call is
  one row (`rows.shape[2]==1`) and advances `valid_rows` by one (`append_rows.py:18-19`). The copy and speed jobs use
  `observe` only around decode steps after the prefill, so they still pass.
- **Downstream of `observe` (quoted so you need not open the file; see L74).** `DS1_GPU_RUNNER.py`'s `logits` step, as
  it stands:

  ```
  250    from append_rows import observe
  252    with torch.inference_mode(), observe(tc) as appends:
  253        info, output=J.decode_pass(R,'SP',ids,S0=S0,N=N)
  254    if not baseline:
  255        counts=Counter(pos for pos,size in appends)
  256        assert counts=={p:R.cfg.num_hidden_layers-1 for p in range(S0,S0+N)}
  257        save(ART/(arm_name()+'-logit-appends.json'),dict(entry='append_pitched',positions=counts,
  258             k_bytes=sum(size for pos,size in appends),v_bytes=sum(size for pos,size in appends)))
  ```

  The count check and the saved receipt describe decode appends only, and A11.6 compares `P-logit-appends.json` with
  r7's.
- **Lead registration gap behind A11.** A11's L118 census named the consumers of the prefill K source (holds,
  transition arms, `SPLayer.forward` lines). G also changed which call P's prefill makes and that call's shape. The
  census had to include every instrument that wraps, counts or asserts on that call. This amendment's census does.

## Amendment A12

- **A12.1, census (L118, before any edit).** Every consumer of `append_pitched` in the scripts the seal hashes or the
  staged lines run:
  - the grep, recorded with its output:
    `git ls-files scripts | grep '\.py$' | xargs grep -n -E 'append_pitched|packed_append_pitched|observe\(|from append_rows|logit-appends|CopyCensus|self\.w\.append'`;
  - for each hit: the kind (call, wrapper or monkeypatch, counter, assertion, site census, receipt reader), which r9
    lines, gates (H1, H2, G-scripts) and host checks run it, whether G's prefill calls reach it (P arms whose decode is
    pitched), and the action: changed by H, or carried unchanged with the reason;
  - for the lines that hit a filter-risk file (L74), classify them from the grep line alone; never open the file;
  - **mutant reach (L41):** for each mutant MD1 to MD6, the check that kills it and whether G or H changes its path.
    MD6 changes the native pack's `copy_rows(k,rows,start)` to `start-1` (`artifacts/apa_ds1port_impl/BUILD_MD6.json`).
    Under G its logit lines take that path on every prefill chunk, starting at `start == 0`, where before they took it
    first at the decode transition. Its 25 logit lines are registered at exit 1 (logit mismatch,
    `apa_ds1port_step.py:116-119`).
- **A12.2, fix H (harness only).** `observe` accounts G's prefill chunks separately from decode appends:
  - **Decode calls** (one row) keep today's checks (`rows.shape==values.shape`, `rows.shape[2]==1`, `valid_rows` up by
    one, bfloat16), and they alone go into the yielded list, with the same `(start, size)` entries. So the count check
    and the saved receipt above keep their r7 meaning, unchanged.
  - **Prefill chunk calls** (more than one row) are checked, never skipped: `rows.shape==values.shape`, both bfloat16,
    `valid_rows == start + rows.shape[2]`; per workspace, chunks are contiguous from `start == 0`, and no prefill chunk
    follows a decode call. Record them where the existing list's meaning is unchanged (for example an attribute of the
    yielded list); no edit to `DS1_GPU_RUNNER.py` or `replay.py`.
  - **One-row prefill chunks.** From the configuration values, printed by running Python and never by opening a
    filter-risk module, state each logit line's S0, N and prefill chunk sizes, and show that no prefill chunk has one
    row. If one does, a one-row chunk would count as a decode append, and the count check at line 256 fails loudly. In
    that case stop and report; the fix needs a lead ruling.
  - Any other consumer A12.1 finds that G's prefill calls reach gets the smallest change of the same kind, with its
    receipt meaning unchanged.
- **A12.3, host proof of H (L79).** On the host, with CUDA hidden:
  - `observe`'s wrapper and the `logits` step's post-call code (lines 254-258 quoted above, run from a copy or by
    import, never edited) are fed the call sequence P's SP arm makes under G for each logit line class (logit-cell and
    logit-window, q17 and q4). Record that sequence from A11's G2 host route (torch CPU stand-in or the A7 tracer), or
    build it from the configuration values when the host route cannot reach that S0; state which. Both pass, and the
    receipt fields equal what the same sequence without the prefill chunks gives.
  - **Controls, each must fail with its own message:** a one-row call that advances `valid_rows` by two; a prefill
    chunk whose start leaves a gap; a prefill chunk after a decode call; rows and values of different shapes; a decode
    call at a position outside `[S0, S0+N)` (caught by the line 256 check).
- **A12.4, content check.** A9.5's script (`scripts/apa_ds1port_a9_content.py`) accepts `r10`. Every arm that completed
  in r7 on an r10 re-run line must give content equal to r7, timing excluded, `P-logit-appends.json` included. Dry-run
  it on the r7 receipts against themselves (exit 0) and against a deliberately edited copy (non-zero).
- **A12.5, the r10 re-seal (one alternative).**
  - **Re-run with `-r10` folders:**
    - every logit line (all failed in r9);
    - every line whose sealed inputs H changes, by the seal's own hashing;
    - every r9 line that did not reach its registered exit or did not run;
    - every r9 timed line listed in `lead/r9_overlap/RERUN_TIMED.json` (they ran while another seat used the CPU);
    - the mutants.
  - **Carried over:** every other line keeps its accepted folder (r7, r8 or r9). A11.4's verdict stands on the r9
    probes, which carry.
  - **Seal mechanics:** as A11.7, with `-r10` accepted by the step script's line-name rule. The seal re-hashes builds,
    modules, CPU receipts and inputs; any digest that differs from r9 outside this round's diff is a stop.
  - **Dry runs:** every re-run line dry-runs to exit 78 (`FORGE_GPU_DRY_RUN=1`).
  - **MD6 logit rule (registered now):** an MD6 logit line counts as the mutant killed when it exits 1 (logit
    mismatch, as registered), or when it exits 2 with a CUDA error whose traceback in its log passes through
    `append_pitched`. Any other exit fails the line. The lead applies this rule from the log. Expected exits in the
    manifest stay as they are.
  - **Run order for the lead:** the logit lines first, then the rest; timing lines keep their quiet-CPU hold; mutants
    last, and only if every `base_ok` folder holds its registered exit.
  - **Staging:** the payload, manifest, sidecar, `APPLIED.sha256`, `LIVE_BEFORE.sha256` and `APPLY_R10.md` go under
    `r10_staging/`. Do not execute it.

## Gates

- **G1, census:** A12.1 complete, with the grep command and output and one row per hit.
- **H1:** as A5.6, unchanged script; every row passes in a scratch export with r10 applied.
- **H2:** as A8.2, for every runnable r10 line, with no wrapper of the sealed tools and the NVIDIA device nodes absent.
  Every re-run row passes.
- **G2, host proof:** A12.3, with every control failing as stated.
- **G3, diff:** product files and build trees are byte-identical to the live tree at the dispatch commit (record
  `git rev-parse HEAD` first; compare with `git diff --name-only <that hash>` and `git status --porcelain --ignored`). Compare each
  payload file with its live counterpart there; `git status --porcelain --ignored` at the end shows nothing new outside
  `r10_staging/` beyond the start listing. The r10 payload touches only:
  - `scripts/apa_ds1port_harness/append_rows.py`, plus any file A12.1 marks for change;
  - the step and seal scripts' suffix rules;
  - A12.4's script.

  Show it as `PORT_A12.patch`.
- **G4, re-seal:** the r10 manifest is staged; every re-run line dry-runs to exit 78 in the scratch export; the carried
  list matches its receipts (exit and folder); A12.4's dry runs give 0 and non-zero as stated.
- **G6:** writes only in this round's writable set; the live seal files and every file they hash are byte-identical
  before and after (sha256 at start and end); no GPU; no git writes; nothing deleted.

**Registered acceptance.** Your part passes when G1 to G4, H1, H2 and G6 pass. The round is accepted when all of the
following hold:
- the lead applies r10 and its L160 passes;
- every r10 re-run line gives its registered exit on the GPU;
- A12.4 passes.

A failure after this repair is not repaired under A9's allowance; the lead re-registers. DS1PORT-COMPACT-TIMING (A6.1's
bar) stays an acknowledged defect for a later amendment (A13); it is not in this round.

## Mechanism & scope

- **Measures:** whether the logit lines, the mutants and the re-run timing lines give their registered exits once the
  append instrument accounts G's prefill chunks; whether content stays equal to r7.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1port/orders/APA_DS1PORT_I1_A11_PREFILL_SOURCE_HOLD.md`
- **Exercises:** `observe` and the `logits` step's post-call checks; every `append_pitched` consumer A12.1 finds; the
  content check, H1, H2 and the r10 seal.
- **Does not cover:** product behaviour (unchanged); G itself (r9's A11.4 verdict); A6.1 compact timing; A1.2's
  two-device witness (A5.4); promotion.
- **Operand census:** A12.1.
- **Baseline isolation:** as the order: main `7a21f68e` is Build B; the r7 build trees are reused unchanged.
- **Required evidence:** the census; `PORT_A12.patch`; G2's host proof with the controls; H1 and H2 receipts; the r10
  manifest, sidecar and `APPLY_R10.md`; the re-run and carried lists; the dry-run exits; A12.4's dry runs; live seal
  hashes before and after; the report.
- **Forbidden configuration:**
  - any product edit or rebuild;
  - any change to the model, prompts, S, chunk size, decode steps, arm lists or expected exits;
  - a decode check made weaker than today's, or a prefill call skipped instead of checked;
  - an edit to `DS1_GPU_RUNNER.py` or `replay.py`;
  - a wrapper, shim or hook that changes a tool or call the sealed code makes during H2;
  - a write to the live seal files or to `gpu/`;
  - executing `APPLY_R10.md`.

## Registration checklist (order-lint)

- **L01:** as A5; append versions to `artifacts/apa_ds1port_impl/preflight_L01_A5.txt` (bwrap included).
- **L16:** the cheapest passes, and what excludes each:
  - Drop the assertions in `observe`, or skip multi-row calls. Excluded: forbidden configuration and G2's controls.
  - Count prefill chunks into the decode list and loosen line 256. Excluded: `DS1_GPU_RUNNER.py` is not edited, and
    A12.4 compares the receipt with r7.
  - Re-run only the logit lines. Excluded: A12.5's re-run set and the mutants.
- **L17:** n/a (no visual or experiential output).
- **L31:** the owner's bar (upper bound under 2.0x FLASH in every cell) is unchanged.
- **L36 (timing):** n/a; no timing gate here. The timed lines in `RERUN_TIMED.json` re-run under the quiet-CPU hold, and
  the lead scores them under the owner's bar.
- **L48:** every staged line runs as written from the worktree root through the real `forge-gpu-run`; H2 runs the same
  argv on the host.
- **L56:** this is repair 2 of A9's allowance of 2, the last.
- **L59:** the registration is this amendment's commit; the start record is the `SHIM-RUN` line of
  `logs/apa_ds1port_impl_a12.log`.
- **L67:** NVMe floor 20 GB with a wait (L164); `/tmp` 20 GB stop; no rebuild; the scratch export is about 2 GB.
- **L74:** filter-risk files not opened: `scripts/apa_ds1port_harness/replay.py` (3 hits), `DS1_GPU_RUNNER.py`
  (1 hit), `recovery.py`, `apa_ab1_interop.py`, `apa_ab1_common.py`, `scripts/apa_ds1port_host.py`,
  `tensor_cuda/tensor_cuda/__init__.py` and every native source under `tensor_cuda/src/`. They are run by their existing
  commands and hashed, never opened, printed or diffed; the lines this round needs are quoted above. Grep of
  `append_rows.py`, `apa_ds1port_step.py`, `apa_ds1port_seal.py`, `apa_ds1port_a9_content.py`, `apa_ds1port_bind.py`
  and `apa_ds1port_a4_check.py` for `ctypes|CDLL|cudaMalloc|cudaMemcpy|cudaFree|data_ptr`: 0 hits each. Grep any other
  file A12.1 marks the same way before opening it. A census grep prints only the matching line; do not print context
  from filter-risk files. On `SHIM-DONE exit=69` the lead re-routes to a Claude seat.
- **L76:** the lead writes nothing in the writable set while you run; the lead's GPU runs write only under `gpu/`.
- **L79 host proof:** G2 proves the instrument on the host on both call shapes, with controls. The GPU proves the
  logit lines' registered exits. Staged lines dry-run with `FORGE_GPU_DRY_RUN=1` (exit 78, no lease). Multi-device or
  large lines: none beyond A5.4's (1 GPU, 12 GiB).
- **L81:** source records: the failure from `gpu/logit-*-r9/P-logit-cell.log` and the r9 runner's exits (committed with
  the r9 receipts); the quoted lines from `DS1_GPU_RUNNER.py` at the live seal.
- **L114:** big jobs seat launched in a MemoryMax=14G scope; none needs systemd in the seat.
- **L118:** consumers of `append_pitched`: A12.1's grep, one row per hit, each changed by H or carried unchanged with the
  reason.
- **L41:** the mutants' killing checks and their reach under G and H are part of A12.1; MD6's logit lines take the
  mutated copy on the prefill chunks under G (rule in A12.5).
- **L126:** parity runs while the lead's r9 runner is stopped (it is stopped and its receipts committed before
  dispatch; no GPU run writes during the round).
- **L154:** G2 and the logit lines: `append_pitched` calls on `ApaSpq1Workspace` -> `append_rows.py:13` and `:22`
  (the class method is replaced for the `with` block on every arm but B, so every instance call, prefill and decode,
  passes through it),
  sees each call's `rows`, `v_rows` and `valid_rows` before (`start`) and after the engine call.
- **L166:** `append_pitched` (G sends P's pitched prefill through it in multi-row chunks): grep `git ls-files scripts | grep '\.py$' | xargs grep -n -E 'append_pitched|packed_append_pitched|observe\(|from append_rows|logit-appends|CopyCensus|self\.w\.append'` -> 75 hits (lead pre-count at the live seal; the seat records its own count); changed `append_rows.py` `observe` (H), plus any hit A12.1 marks; carried `DS1_GPU_RUNNER.py:256-258` and `replay.py:120` (decode-only list meaning kept; `replay.py` applies `observe` only after the prefill), every other hit with its reason in A12.1; host proof G2 (`r10_staging/`, A12.3) (control: a prefill chunk with a gap, a prefill chunk after a decode call, a one-row call advancing `valid_rows` by two, mismatched shapes, a decode call outside `[S0, S0+N)` each fails); mutants MD6: its 25 logit lines now reach the mutated copy on every prefill chunk from `start == 0`, re-registered by A12.5's MD6 logit rule (exit 1, or exit 2 with a CUDA error through `append_pitched`); MD1 to MD5 and the MD6 `append-rows` line: exit holds unless A12.1 shows G reaches them.
- **L160:** new files listed by the seat (`git status --porcelain -uall`). The lead re-runs H1, H2 and G2 on a git
  archive of the lead's commit after applying r10, with build trees bound read-only and the NVIDIA device nodes absent.
  Gates that rewrite sealed files in place run after every gate that checks the seal, or write to scratch.
- **L162:** oracle as Amendment 2. Adaptations: the instrument's accounting of prefill chunk calls only. Cases, expected
  values and assertions on decode appends never change.
- **L165:** n/a (no capacity or memory ruling in this round; A11.4 ruled G_ACTS on r9).
- **All other lessons:** as answered in the order and Amendments 1 to 11, unchanged.

## Rules

As the order. Read `/mnt/Shared/HOUSE_RULES.md` and `/mnt/ForgeRealm/Project-Tensor/AGENTS.md` first. NO git writes. NO
subagents. No background waits. No deletes (`/tmp` is exempt). No GPU. No walks of `/` or `/mnt`. Never write into
Project-Voice or production Project-Tensor. RED honesty. Lean code: no explanatory comments; the CHANGELOG entry goes in
your final message. Prior Art Directive applies. Ceiling: 3 hours.

## Done

Your final message is the report:
- A12.1's census (grep and rows) and H with file:line; `PORT_A12.patch`;
- the configuration values and chunk sizes of A12.2; G2's host proof and each control's message;
- H1's result; H2's table summarized by step, with every re-run row and every failing row listed;
- the r10 seal, the re-run and carried lists, and the dry-run exits; A12.4's script and its dry runs;
- live seal hashes before and after; every file you created (`git status --porcelain -uall`);
- deviations, prior art and the CHANGELOG entry.
