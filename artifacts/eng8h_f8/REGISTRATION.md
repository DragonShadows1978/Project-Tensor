# ENG8H-F8 gate registration

Baseline `72c3a0c6f`, lint SHA-256 `5806a3b905167ccf034e7817e75ca57a5ccab87d946e996e123bb8bc40c6d304`. The dispatch order is immutable. Run gates in order on CPU. A mismatch on H3 means stop at GHM2 and record the changed row and source line.

- GHM0 replays the seven primary scratch pairs before any lint edit. All seven must have the exact F7 PASS verdict, statement rows and diff rows.
- GHM1 checks each primary and sibling for an exact file-level lexical refusal class, LF line and named construct on both paths. The constructed cases independently cover the forbidden bytes, attached splice, malformed directive, both header-name openers, and every literal-prefix define and undefine. All candidate/base pairs differ. The binary fixture has NUL only in the base so binary reporting is independent of candidate lexical refusal. Both conditional fixtures require `FAIL_no_adjacent_guard`. The eight acceptance controls require PASS, no refusal and complete row equality with the committed lint.
- GHM2 uses the exact H3 and base directories in F7's GH0 receipt. Expect PASS, 246 identical statement rows, 247 identical diff rows, 247 matching additions with physical LF locations across 10 files, all 14 F4 parser results and all seven F4 tree verdicts (one PASS and six FAIL), and PASS from the specified pytest node in both lanes.
- GHM3 follows a passing fixed baseline. The registered mutations and killing assertions are in `MUTANTS.json`. A mutant must complete with exit code 0 and lose the registered failure class at its killing site. In particular mHM1 still reports a binary-diff FAIL, so the killing assertion is the loss of its lexical-refusal row.
- GHM4 requires an empty tracked `tensor_cuda` diff from `72c3a0c6f`, unchanged HEAD, only approved paths newly dirty, and no GPU work, git writes, or deletes outside /tmp.
- The final confirm asks only about each R8 disposition, each added rule and H3. REV8's separately documented `edges/else_if` is carried into the contract assessment, outside the registered R-HM1 through R-HM3 edits.

Instruments checked before gate execution. GNU diffutils 3.10 and pytest 9.0.2. The ordered recursive `CUDA_VISIBLE_DEVICES` census found no hits in the lint and `tensor_cuda/tensor_cuda`.
