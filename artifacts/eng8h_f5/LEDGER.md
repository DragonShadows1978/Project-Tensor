# ENG8H-F5 implementation ledger

- 2026-12-15. Read the ForgeRealm HOUSE_RULES mirror, Project-Tensor AGENTS,
  the F4 mechanism order, and the REV5 finding. The registered source-map
  fixture exercises the same GNU diff and GH0 checker paths.
- Preflight recorded GNU diffutils 3.10, pytest 9.0.2, Python 3.12.3, 38,867,791,872
  free ForgeRealm bytes and 56,139,763,712 free root bytes. The required
  CUDA_VISIBLE_DEVICES census and a supplemental grep of the H3 Python package
  found zero hits. The trigger grep found the five expected lint hits.
  [preflight.txt](/tmp/eng8hf5_scratch/preflight.txt)
- Captured pre-edit HEAD, status, empty tensor_cuda diff and a byte copy of the
  committed lint in scratch. Both reference and worktree lint hashed to
  `fc93639226b1c0465a6752ed4225050594ef1df92e8438df8b199d3e17054cd1`.
- Deviation. A preflight metadata command also named the absent
  `tensor_cuda/pyproject.toml` and stopped on grep exit 2. Reran the metadata
  checks with the root `pyproject.toml` and captured them in fresh scratch.
- Registered GHJ0 through GHJ4 before running any gate.
- Prior art for R-HJ1. PEP 278 (Jack Jansen, 2002) documents universal
  newlines. Python 3 text I/O supplies `open(newline="")` for untranslated
  line endings. GNU diffutils 3.10 (Free Software Foundation, 2023) supplies
  the LF-counted unified diff line numbers. This patch applies the Python
  option at the two existing reads.
- Deviation, helper repair 1. The first GHJ0 attempt reached the reference
  statement checker with a Path and raised `AttributeError: 'PosixPath'
  object has no attribute 'startswith'` at reference line 218. The checker
  expects a string for that argument. The first attempt wrote only the four
  statement sources under scratch's `statement/`. The helper passes a
  string and reruns with fresh `statement_r1/` sources. No expectation changed.
- GHJ0 PASS before the lint edit. The two additions at GNU diff lines 2 and 5
  were both assigned to axpy_. The second was allowed and zero rows failed.
  The reference reported the statement call at line 4 with bare CR and line 3
  without it. GNU diff gave line 3 in both cases. [GHJ0_REPRO.json](GHJ0_REPRO.json)
- Edited only the two source open calls at lines 202 and 406 and added the
  required inline citations. Captured [lint.diff](lint.diff) and
  [LINT_SHA256.txt](LINT_SHA256.txt).
- GHJ1 PASS. The bare-CR conditional now fails in other_op. The original
  space and form-feed controls retained both rows. Both CRLF pairs retained
  the function, class and line text of each addition after excluding its
  terminal CR. The fixed statement checker and GNU diff both place the
  call on line 3 in both arms. [GHJ1_ROWS.json](GHJ1_ROWS.json)
- GHJ2 PASS. The H3 CLI receipt matched F4's complete JSON, including 246
  statement rows and 247 diff rows. All 14 parser cases and all 7 F4 fixture
  tree cases kept their verdicts. The required pytest node passed once in
  each CPU lane. [GHJ2_TREE.json](GHJ2_TREE.json)
- Registered mHJ1 before running it. The only mutant write is the scratch
  copy in /tmp/eng8hf5_mut. [MUTANTS.json](MUTANTS.json)
- GHJ3 PASS. mHJ1 lost the required FAIL_unclassified row for other_op
  and had zero lint FAIL rows on the fixture. [MUTANT_RESULTS.json](MUTANT_RESULTS.json)
- Deviation, scope verifier. First GHJ4 attempt returned FAIL because its
  extra tracked-path assertion assumed the order was the sole committed
  difference between 7e04bb67e and worktree HEAD. The read-only diff between
  those commits showed three REV5 artifacts and two orders already committed.
  Every registered scope check was satisfied in the first attempt. Preserved
  the failed receipt as GHJ4_SCOPE.attempt1.json and reran with fresh status
  and diff snapshots. The revised assertion compares this seat's edits with
  HEAD and separately checks the required tensor_cuda diff from 7e04bb67e.
- GHJ4 PASS. HEAD and the order hash agree with capture. The only new tracked
  diff is the two lint source reads and their citations. The tensor_cuda diff
  from 7e04bb67e is empty. The scope snapshots show two concurrent lead JUnit
  receipts under the allowed F4 GPU suite path. [GHJ4_SCOPE.json](GHJ4_SCOPE.json)
- Local diff-only check after the gates. Git diff --check passed, the zero
  context patch showed only lines 202 and 406, and the final tensor_cuda diff
  matched the empty scope snapshot. The lead owns independent confirm review.
