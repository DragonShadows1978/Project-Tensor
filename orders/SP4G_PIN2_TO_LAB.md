# SP4G-PIN2: move the four SP4G registration-preservation tests to the lab under TV1's own rule (Claude seat; tests only; no GPU)

Supersedes SP4G-PIN1's route (order `2a8db6503`, worktree `sp4gpin`, RED at G1; its report and receipts stay in that
worktree). Registered before the seat starts; immutable. Register item SP4G-HISTORICAL-PIN.

## Why

SP4G-PIN1 found that the four tests below call `preserved()` and `verify_sources()` in `scripts/apa_sp4g_a{3..6}_common.py`.
Those calls check an SP4G lab round's whole registration against a frozen world:
- historical pins of test files that TV1 round 2 rewrote;
- 14 engine sources that have changed since;
- three Gemma model files absent on this host;
- `/mnt/Shared/HOUSE_RULES.md`;
- seven `GraftRepository/core/*.py` files;
- an untracked `artifacts/apa_sp4g/build/manifest.json`.

They can never pass on an evolving main.

TV1 round 2's Amendment 2 rule A2.1 (`orders/TV1_R2_A2_CLASS_RULE.md` on main), rule 2: a test that imports or reads
another project's code is `retire-to-lab`. These four read `GraftRepository/core/*.py`. TV1 already moved their
siblings to `artifacts/apa_sp4g/lab_test_test_apa_sp4g.py`, `..._a2.py` and `..._a7.py` under its rule R2
(`orders/TV1_R2_REWRITE_AND_RETIRE.md`).

The tests:
- `tensor_cuda/tests/test_apa_sp4g_a3.py::test_a3_registration_preservation_and_real_prefix_geometry`
- `tensor_cuda/tests/test_apa_sp4g_a4.py::test_a4_registration_preservation_and_transitive_gate`
- `tensor_cuda/tests/test_apa_sp4g_a5.py::test_a5_propagation_ungated_and_registration_preserved`
- `tensor_cuda/tests/test_apa_sp4g_a6.py::test_a6_registration_preserved_and_literal_bound_failures_reported`

YOUR WRITABLE TARGET is this worktree,
`/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_sp4gpin2` (branch `sp4gpin2`, from
main `6010c96e`): the four production test files (removal of the four functions only), four new lab files
`artifacts/apa_sp4g/lab_test_test_apa_sp4g_a{3,4,5,6}.py`, receipts under `artifacts/sp4g_pin2/`, and scratch under
`/tmp/sp4g_pin2_*`. Everything else is read-only.

## Preflight

- creates: /tmp/sp4g_pin2_scratch/

## Work (TV1 R2, applied as written)

- **W1, move.** For each of the four tests, copy the function byte for byte (AST identical) into
  `artifacts/apa_sp4g/lab_test_test_apa_sp4g_aN.py`, with the imports and module-level setup it needs. Follow the header
  form of the existing lab files: a one-line docstring naming the source file and `6010c96e`, then the same
  `sys.path` setup. Then remove the function from its production file. Nothing else in that file changes. If removing
  it leaves an import or helper unused that nothing else in the file uses, keep it (no other change), and list it.
- **W2, no delete.** Every moved test still exists, AST-identical, in its lab file.

## Gates (CPU only, `CUDA_VISIBLE_DEVICES` empty)

- **G1:** for each moved function, the AST of the lab copy equals the AST of the original at `6010c96e`. Use
  `ast.dump` of the function node.
- **G2:** `pytest --collect-only -q tensor_cuda/tests` from the worktree root no longer collects the four IDs, and does
  not collect the lab files. Show the before and after counts.
- **G3:** every other ID in `test_apa_sp4g.py` and `test_apa_sp4g_a2.py` to `_a7.py` keeps its outcome on main
  (`pytest -q -rA`, before and after, per ID). Expected: the 4 failing IDs are gone, and the 2 other known failures,
  `test_compiled_d512_mqa_flag_device_scalar_guards[7-19]` and `[1-4097]`, are unchanged.
- **G4:** each production file differs from main only by the removed function: a diff of the ASTs with that function
  dropped shows equality.

## Mechanism & scope

- **Measures:** whether the four tests leave the production suite, preserved byte for byte in the lab under TV1's rule,
  with every other outcome unchanged.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/orders/TV1_R2_REWRITE_AND_RETIRE.md`
- **Exercises:** the four test files, four new lab files, collection, and the five-file outcome comparison.
- **Does not cover:**
  - repairing the lab tests to pass (they stay historical, as TV1's other lab tests do);
  - the two `test_compiled_d512_mqa_flag_device_scalar_guards` failures (a separate item);
  - GPU runs;
  - promotion (the lead's infra flow).
- **Operand census:** every reader of the four functions (`grep -rn "test_a[3-6]_registration\|registration_preserved\|propagation_ungated"
  tensor_cuda/ scripts/ artifacts/`). List them.
- **Baseline isolation:** main `6010c96e`.
- **Required evidence:** under `artifacts/sp4g_pin2/`: the AST checks, the collection counts, the per-ID comparison, the
  diff, and the report.
- **Forbidden configuration:** any change other than the four moves, any engine or `scripts/` edit, git writes,
  deletes, GPU use.

## Registration checklist (order-lint)

- **L09:** clock files none: the gates compare ASTs, collection lists and per-ID outcomes.
- **L16:** a cheap pass would delete the tests. Excluded: G1 requires AST-identical lab copies.
- **L38:** existing tests change only by TV1 R2's move of the four named functions.
- **L59:** the registration is this file's commit; the start record is the lead's Agent dispatch.
- **L79:** n/a (no forge-gpu-run lines).
- **L114:** big jobs none; none needs systemd.
- **All other lessons:** n/a (tests only; CPU only).

## Rules

Claude seat (Agent). Read `/mnt/Shared/HOUSE_RULES.md` and `/mnt/ForgeRealm/Project-Tensor/AGENTS.md` first. NO git
writes (read-only git is fine). NO subagents. No deletes (`/tmp` is exempt). No GPU: `CUDA_VISIBLE_DEVICES` empty.
Lean code. Every command under `timeout` (at most 10 minutes). **Ceiling:** 60 minutes. Your final message is the
report (the lead files it).

## Done

The four moves with file:line, G1 to G4 with commands and exits, the census, the CHANGELOG entry text, and every file
written.
