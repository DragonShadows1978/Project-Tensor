# DOCS-STREAMLINE-REV1: cross-model review of the docs streamline (Gemini seat via agy; read-only; no GPU)

**Dispatched 2026-12-24** from branch `docs-streamline` at `3118206b1`, one commit on production main `5a1d4859a`. You
are a blind reviewer. A different model (Claude) wrote this change at the repository owner's request: streamline the
public repository, update the README and changelog, put the most advanced APA path front and center, and tidy the
repository root. The change is documentation plus file moves:
- `README.md` rewritten to lead with Adaptive Precision Attention and its newest path, `tensor_cuda.ApaDecodeSession`;
- a new project `CHANGELOG.md`, one entry per production merge;
- `docs/APA.md` section 9 (the decode session), a note in `docs/ENGINE_BUILD_LOG.md`, a line in
  `docs/LEGACY_TENSOR_GPU_V2.md`, the status line of `tensor_cuda/README.md`;
- 20 CuPy-era files moved from the root to `legacy/` with `git mv`, plus `legacy/README.md`;
- `pyproject.toml`: the license field changed from MIT to AGPL-3.0, matching `LICENSE`.

The repository is public. The change merges into production only after this review.

YOUR WRITABLE TARGET is `artifacts/docs_streamline_rev1/` in this worktree, plus the scratch directory
`/tmp/docsrev1_scratch/`. Writes there are AUTHORIZED. Nothing else in any worktree is writable. Point `TMPDIR` at the
scratch directory for every command.

## Preflight

- creates: /tmp/docsrev1_scratch/

## What you review

This worktree: `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_docs`. Read it in place.

**The diff:**

```
git -C /mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_docs diff -M 5a1d4859a 3118206b1
```

**The records the new text cites** (read what each claim needs):
- the promotion records `artifacts/*_promotion/PROMOTION.md`, above all `artifacts/ds1def_promotion/`,
  `artifacts/ds1port_promotion/` and `artifacts/eng9_promotion/`;
- the quality receipt `artifacts/apa_ds1def_impl/f1/r2/GPU_QUALITY_SCORE.json`, if present in the tree;
- the commit messages of the merge commits the changelog names (`git log --first-parent 5a1d4859a`, `git show -s`);
- the per-order logs `tensor_cuda/CHANGELOG.md` and `tc_signal/CHANGELOG.md`;
- any other file a changed line links to.

## Questions (each with file:line and evidence)

1. **No behaviour change:**
   - Does any tracked code, test, script, build file or packaging rule import, execute, collect or package one of the
     20 moved files by its old root path? Search production's tracked tree (`git grep` at `3118206b1`, all of it), and
     grep the consumer roots `/mnt/ForgeRealm/Project-Voice`, `/mnt/ForgeRealm/GRAPA-Native-LLM` and
     `/mnt/ForgeRealm/GraftRepository` for imports of `tensor`, `tensor_gpu`, `reproduce_bugs` and
     `validate_turboquant` as top-level modules.
   - Does `pyproject.toml` change anything besides the license text? Does package discovery still find what it found
     before?
   - Is every non-Markdown change a pure rename (100% similarity)?
2. **Accuracy:** does every number and factual claim in the new or changed text match the record it cites? Check at
   least:
   - the decode-session table in `README.md` and `docs/APA.md` section 9 (speed ratios, upper bounds, KL ratio,
     perplexity deltas, prefix lengths, the 1.96x figure, the 580 and 512 bytes per key);
   - every changelog entry's commit hash: it must be a merge or commit on main's first-parent history whose message
     supports the entry's text;
   - the ENG9 entry and the `docs/ENGINE_BUILD_LOG.md` note (installed sha256 prefixes, replaced modules);
   - the "How APA got here" dates.
3. **Front and center:** does the README put the newest APA path first, and does it state its registered limits
   plainly (opt-in, one profile, no memory win over flash yet)? Does any sentence overstate a result, or present an
   older result as current?
4. **Claims about the moved files:** are `legacy/README.md`'s statements true ("None of these is part of any current
   test run"; other code imports `tensor_gpu_v2` from the root; the root `pyproject.toml` anchors the test runner)?
5. **Public safety:** does any added line carry a credential, token or key, a local home or scratch path, a personal name
   other than the existing license holder line, or private details of another project beyond what the repository
   already said publicly?
6. **Links:** does every relative link and `#anchor` in the changed Markdown files resolve at `3118206b1`?
7. **Anything else wrong** in the diff.

## Severity

- **BLOCKING:** a behaviour change (an import, test collection, build or packaging change caused by the moves or the
  `pyproject.toml` edit); a number that contradicts its record; a credential, token, key or private path.
- **MAJOR:** a claim that overstates a result or omits a registered limit; a changelog hash that names the wrong
  commit; a broken link from the README.
- **MINOR:** a small inaccuracy with limited reach; a broken link elsewhere.
- **NIT:** wording.

A finding without evidence (a file:line and the record it contradicts) is a question.

## How you may check

- Read-only everywhere except your writable target. `git` read commands are fine (`show`, `log`, `grep`, `diff`,
  `ls-tree`, `cat-file`).
- No test runs and no builds are needed; you may run `python3 -c` probes that read files.
- Every command runs under `timeout` (at most 10 minutes) and `nice -n 19`.
- **No GPU:** never run `forge-gpu-run` or `compute-sanitizer`.
- **No git writes. No subagents. No deletes:** never remove any file, anywhere.
- Never kill a process you did not start.
- Never walk `/`, `/mnt` or `/mnt/Shared` recursively; name repo roots in every search.
- A check you could not run is reported as not run, with the reason.
- Write as if public: no personal names; home paths as `os.path.expanduser('~/…')` or `$HOME/…`; other projects' code
  cited as file:line, never copied into receipts.

## Mechanism & scope

- **Measures:** whether the docs streamline changes no behaviour, states only what its cited records support, and is
  safe to publish.
- **Mechanism doc:** none (a documentation and file-move change at the owner's request, with no design to follow)
- **Exercises:** the diff `5a1d4859a..3118206b1`, the cited records, and grep over the tracked tree and the consumer
  roots.
- **Does not cover:**
  - the engine, its tests and its builds (unchanged by this diff);
  - the accuracy of older text this diff does not touch;
  - whether the cited records themselves are correct;
  - promotion.
- **Operand census:** the importers and runners of the 20 moved files, by old root path and by module name, in the
  tracked tree at `3118206b1` and the three consumer roots. List them, or state that there are none.
- **Baseline isolation:** the prior tree is production main `5a1d4859a`; the change is `3118206b1`.
- **Required evidence:** `artifacts/docs_streamline_rev1/REPORT.md` and `artifacts/docs_streamline_rev1/findings.json`.
  - `findings.json` is a list of `{id, severity, file, line, summary, evidence}`.
  - `REPORT.md` gives the findings by severity, an answer per question, the commands you ran with exit codes, and the
    files you read.
- **Forbidden configuration:** GPU use, writes outside the writable target, git writes, deletes.

## Registration checklist (order-lint)

- **L09:** clock files none: a read-only review.
- **L59:** the registration is this file's commit; the start record is the agy shim's SHIM-RUN line.
- **L64:** reads are this worktree's tree and git history, plus the consumer roots (grep only).
- **L74:** n/a (no crash, injection or lifecycle code; Gemini is the second model for a Claude-written change).
- **L79:** n/a (no forge-gpu-run lines are staged or run).
- **L102:** n/a (no edits).
- **L114:** big jobs: none over 1 GB (git reads and grep only).
- **L127:** n/a (agy seat; the seat writes its own report at `artifacts/docs_streamline_rev1/REPORT.md`).
- **L178:** n/a (no Required step builds or edits).
- **L186:** n/a (no test outcome changes: a read-only review).
- **All other lessons:** n/a (no gates, no product writes, no staged commands).

## Done

Write `artifacts/docs_streamline_rev1/REPORT.md` and `findings.json`. Then end with a final message that gives,
verbatim:
- the findings table by severity, with file:line;
- an answer to each of questions 1 to 7;
- the commands you ran, with exit codes;
- the files you read.
