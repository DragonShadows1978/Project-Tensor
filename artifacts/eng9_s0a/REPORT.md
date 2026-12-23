# ENG9 S0-A report (Claude Opus 5.5 Agent seat; filed verbatim by the lead)

Order: `orders/ENG9_S0_AUTOGRAD_SURVEY.md` (`8e12723eb`).

Lead naming note: the survey's draft calls its two rounds "ENG9-A (items 2 and 3)" and "ENG9-B (item 1)". ENG9-B is
already the backlog round from S0-B (`885ad380c`), so the lead registers the item-1 round as ENG9-C.

---

# ENG9 S0-A report: all three autograd defects are still present at 6f23891f7

All three items are live on production main `6f23891f7`: ENG-SAVED-VERSION, ENG-FROZEN-ACCUM and ENG-GRADMODE-GLOBAL. Each one was shown by reading the source with `file:line` cites and by a CPU probe run with the GPU hidden. No product code, test or GPU was touched, and nothing was deleted.

**Survey:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0y/docs/ENG9_S0_AUTOGRAD_SURVEY.md`
sha256 `41aad3dfa9057dc6348202ec683d87f0902b66d6dbb226443b495155a68231a4` (734 lines)

## Gate lines and proofs
- **Cite checks:** each cite was checked against the base sources by matching a token on the cited line.
  - Tables: `ITEM13_ENGINE_TABLES.json`, 83 cites, 0 failed.
  - Prose: `DOC_CITE_CHECK.json`, 91 cites, 0 failed.
- **Build:** one out-of-tree build from `git archive 6f23891f7`, in its own scope (`systemd-run`, MemoryMax=12G).
  - Configure exit 0, build exit 0, 3 min 26 s.
  - At start: MemAvailable 24.9 GB, 53.9 GB free on the NVMe.
  - Module sha256 `9885ed30aadc47e320f70f14d1c47b655a75af6dda3464ec409a8f180852d047`. Build dir `tensor_cuda/build-eng9s0a/` (47 MB).
- **Probes:** `probes/PROBES_r3.json` (final), 17 rows, all exit 0.
  - Run with `CUDA_VISIBLE_DEVICES=99` and the repo's host-memory stand-in (`tests/support/eng8_fakert.c`) preloaded.
  - Under the stand-in, kernels are recorded but not run. So the probes show which steps refuse and which `.grad` handles exist, not gradient values.
- **L01 instruments:** Python 3.12.3, GNU grep 3.11, cmake 3.28.3, nvcc 12.6.85, gcc 13.3.0.
- **L58:** `CUDA_VISIBLE_DEVICES` appears only in `tensor_cuda/tests`; no probe imports one of those files.

## Per item

### 1. ENG-SAVED-VERSION: live
- **Where it acts:** `ops.cpp:75`. The `mul` backward reads `b.data()` at backward time. `from_op` (`autograd.cpp:105-126`) records no revision, and `backward_impl` (`:261-271`) runs the closure without a check.
- **Probe:** after `scale_` bumps `b`'s revision from 0 to 1, the backward completes with no error. The same happens for an external write plus `mark_modified()` and for a write to `exp`'s output. The `attach_vjp` and `checkpoint` controls do raise.
- **Census of closures:**
  - 62 closures accumulate gradients; 42 of them read storage the caller can still write.
  - 40 of those 42 have no check: 24 read an input, 6 the output, 1 an alias of an input, 7 an extra tensor that is not a graph input, 2 are the `apa_selective_train` variants.
  - 20 accumulating closures read no such storage.
- **Census of in-place entries:** 17 in total. 11 bump the revision; 2 bump only some of what they write (the two APA appends: codes and scales are not bumped); 4 never bump (`packed_append`, DLPack export, `data_ptr`, DLPack import).
- **Producing path:** none found in Voice, GRAPA or GRM, but any caller can reach it.
- **Witness:** CPU with the stand-in. `y = a*b; b.mark_modified(); y.backward()` must raise. A control row with `add` must not raise.
- **Rulings needed:**
  - R-S1 (changes what consumers see): check each op's saved slots only, or every input of every op. Recommended: saved slots only.
  - R-S2: error type and text.
  - R-S3 (consumer-visible): writes that never bump the revision stay outside the check.
  - R-S4 (consumer-visible): no new refusal of in-place writes to leaves that require grad, because the optimizers do exactly that.
  - R-S5: `nan_to_num` keeps its forward-time mask.
  - R-S6: checkpoint replays record their own revisions.

### 2. ENG-FROZEN-ACCUM: live
- **Where it acts:** `ops.cpp:61` (`a.v->accumulate_grad(g)`). `accumulate_grad` (`autograd.cpp:86-95`) never tests `requires_grad`.
- **Probe:** a frozen leaf under `add` or `mul` gets `.grad`, and so does a frozen non-leaf. Both freeze/unfreeze orders between forward and backward also give `.grad`. The `attach_vjp` control does not.
- **Census:** 76 `accumulate_grad` call sites in 62 closures. Only 2 check first (`attach_vjp`, `checkpoint`); 60 closures with 74 sites do not. The L82 grep finds 82 lines in total.
- **Trained tensors per consumer (L117):**
  - Voice: the weight views, `s_d`, and intervention operands.
  - GRAPA: `model.parameters()`.
  - GRM scribe: the student's parameters.
- **Who reads `.grad` of a frozen tensor today:**
  - Voice `grad.py:276` sees a different value after the fix, but its check's outcome does not change.
  - GRM scribe: the frozen reader-model weights hold weight-sized gradients today; the fix drops those buffers.
  - `optim.py` updates a parameter frozen after the optimizer was built.
- **Existing tests (L118):** `test_eng8h_host_guard.py:755` must flip from `is not None` to `is None`, by ruling. The two ENG8H-F2 frozen rows still raise on the base, from `b`'s accumulation (`reduce: out must be a CUDA tensor`), so skipping `a` should leave their outcome as it is.
- **Witness:** CPU with the stand-in. `(a + b).backward()` with `a` frozen, then assert `a.grad is None`.
- **Rulings needed:**
  - R-F1 (consumer-visible): which rule decides that an operand gets a gradient.
    - A, the order's framing: the edge was active at the forward.
    - B, recommended: active at the forward and `requires_grad` at backward. B is the predicate traversal already uses (`autograd.cpp:228`).
  - R-F2: one central check through a thread-local "running node", rather than editing 60 closures.
  - R-F3 (consumer-visible): flip the test row above.
  - R-F4: leave root seeding as it is.

### 3. ENG-GRADMODE-GLOBAL: live
- **Where it acts:** the mode is one global atomic (`autograd.cpp:17`). Thread B's `from_op` at `:108` reads the value thread A set.
- **Probes (deterministic, ordered by barriers):**
  - Another thread's `no_grad` turns grad off for this thread, and its op records no graph.
  - Another thread leaving `no_grad` undoes this thread's own setting.
  - Checkpoint's forward makes other threads see False; checkpoint's replay makes them see True.
- **Census, C++:** 24 rows. 2 decisions read the mode twice (`attach_vjp` at 152/108; `checkpoint` at 158/108). 4 places write the global (`bindings.cpp:187`, `:214`, `NoGradGuard`, the self-test guard). 10 inference-only refusals read it once.
- **Census, Python product:** 7 reads; `tc_signal:62` decides on 3 reads.
- **Threads:** no engine path or consumer runs autograd on more than one thread. The only in-repo case is `test_bwd_r1_review.py:141`.
- **Consumers:** 0 consumer calls to `set_grad_enabled`; every consumer `no_grad` is a same-thread context manager.
- **Witness:** CPU, no device work. A barrier forces the order; after the fix, thread B must read True while thread A is inside `no_grad`.
- **Rulings needed:**
  - R-G1 (consumer-visible): grad mode per thread, with new threads on, as in PyTorch. Recommended.
  - R-G2: keep the callback override.
  - R-G3: no Python API change.
  - R-G4 (consumer-visible): checkpoint replay becomes invisible to other threads. Voice reads it on the same thread, so it is unaffected.

## Draft orders (section 5 of the survey)
- **ENG9-A (items 2 and 3):**
  - Scope: about 30 lines in `autograd.cpp`/`autograd.h`, plus one ruled test line.
  - Gates and mutants: GA0–GA6; 6 mutants, each named with the assertion that kills it.
  - Cost: 2 builds plus 6 mutant builds of about 4 minutes each; CPU suite about 1 h; seat 2–3 h; GPU lease about 30 min.
- **ENG9-B (item 1):**
  - Scope: a saved-slot list added to `from_op`, filled in by the 40 closures, and one check in `backward_impl`. It is cut from ENG9-A's merged base.
  - Gates and mutants: GB0–GB6, including a host-time cost line; 6 mutants.
  - Cost: seat 4–6 h; GPU lease about 45 min.
- Both drafts include `## Mechanism & scope` and a registration checklist for the lead to finish.
- Review routing: send the review to Gemini via agy, or keep the stand-in and barrier files out of a Codex read set, because of the Codex content filter.

## Deviations
1. The order names `/mnt/ForgeRealm/GraftRepositoryMemory` as GRM's root; it does not exist. I searched `/mnt/ForgeRealm/GraftRepository` instead.
2. L56(a) slip: probe r0 used `fill_`, which needs `cudaPointerGetAttributes`, a call the stand-in lacks. Four rows exited 1. Repair 1 of 3 switched to `scale_` plus a `data_ptr` + `mark_modified` row; r1 onward all exit 0.
3. Logic fixes to my own helpers, not exceptions:
   - two closure-census regexes;
   - the caller census's skip rule and its import test;
   - 10 wrong line numbers, caught by the cite checkers and corrected;
   - the home path in `CALLER_CENSUS.json` redacted to `$HOME`.
4. Harness counts in `CALLER_CENSUS.json` include this seat's own probe file.

## Files written
- **Survey:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0y/docs/ENG9_S0_AUTOGRAD_SURVEY.md`
- **Receipts:** under `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0y/artifacts/eng9_s0a/`
  - `LEDGER.txt`, `preflight_L01.txt`, `L58_CENSUS.txt`
  - `build/BUILD_LOG_HEAD.txt`, `build/configure.log`, `build/build.log`
  - `probe_autograd.py`, `run_probes.py`
  - `probes/PROBES_r0.json`, `PROBES_r1.json`, `PROBES_r2.json`, `PROBES_r3.json`
  - `census_closures.py`, `ITEM12_CLOSURE_CENSUS.json`
  - `census_callers.py`, `CALLER_CENSUS.json`
  - `census_tables.py`, `ITEM13_ENGINE_TABLES.json`
  - `doc_cite_check.py`, `DOC_CITE_CHECK.json`
- **Build tree:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0y/tensor_cuda/build-eng9s0a/`, with a module copy in `module/`.
- **Scratch left in /tmp:** `/tmp/eng9s0a_src`, `/tmp/eng9s0a_tmp`, `/tmp/eng9s0a_standin`.
- Nothing was written outside these paths; the other seat's paths were not touched.
- CHANGELOG entry: none, since there is no product change.

## Prior art
- **Item 1:** PyTorch saved-tensor version counters (Paszke et al., 2019).
  - Taken: record the version when a tensor is saved, compare it when backward uses it, share the counter across views, keep per-op saved sets.
  - Ours: reusing TensorCUDA's per-Storage revision, a saved list passed to `from_op`, and a single check site in `backward_impl`.
  - Considered and not taken: JAX's immutable arrays (Bradbury et al., 2018).
  - Unverified, lead to check: "SavedVariable unpack version_counter modified by an inplace operation".
- **Item 2:** PyTorch's forward-time next-edges (`collect_next_edges`), and `AccumulateGrad` checking `requires_grad` when it runs.
  - Unverified, lead to check: "accumulate_grad.cpp AccumulateGrad::apply requires_grad".
  - Ours: one predicate shared with traversal (`parent_active`, ENG8H-F3), enforced through a thread-local running node. PyTorch may have a similar current-node mechanism; unverified, lead to check: "torch autograd engine get_current_node thread_local".
- **Item 3:** PyTorch `GradMode`/`AutoGradMode`, a per-thread mode with new threads enabled.
  - Taken: that semantics. Ours: keeping the VJP callback override on top of it.
  - Unverified, lead to check: "torch GradMode thread_local new thread default enabled".
- **Barrier-forced test interleavings:** ordinary practice. CHESS (Musuvathi et al., 2008) is related and not used; unverified, lead to check.
- **Censuses, cite checkers, probes:** no prior art known to me. They use regular expressions, grep and the repo's own LD_PRELOAD stand-in. Each helper carries this statement as a comment at its code site.
