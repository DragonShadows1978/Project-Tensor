# ENG8P-D1: CHANGELOG entries for the ENG8 promotion (Claude seat; docs only)

Follows: the ENG8 promotion assembly `eng8prom`. Its three lanes (ENG8-A, ENG8-H, NARROW) and the assembly rounds
(ENG8P-S4, ENG8P-F1) each ended with a changelog entry in their round report. None was appended to
`tensor_cuda/CHANGELOG.md`. House rule (lean code): the lead appends one entry per order at merge.
ID reuse: none.

YOUR WRITABLE TARGET is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng8prom`,
limited to one file, `tensor_cuda/CHANGELOG.md` (append only), plus scratch under `/tmp/eng8pd1_*`. Edits there are
AUTHORIZED. Every other file is read-only, including `artifacts/eng8m1/r2/gpu/` and `scripts/`, which a lead GPU
runner is writing to now. No git writes, no build, no GPU, no subagents, no deletes outside `/tmp`.

## The entries

Append one entry for each round that changed product or test files, in commit order. The rounds are the seat rounds
under `artifacts/eng8a*/`, `artifacts/eng8h*/`, `artifacts/narrow*/`, `artifacts/eng8p_s4/` and `artifacts/eng8p_f1/`.
Skip reviews, surveys and lead receipt commits. Find each round's commit with `git log --format='%h %s' --
<its product and test files>` on this branch, and confirm it with `git show --stat <commit>`.

Each entry follows the existing file's form:
- the heading line `## <date> — <ORDER ID> (<order file>), commit: <short hash>`;
- bullets with what changed;
- the ruling or requirement it answers (finding IDs);
- the measured evidence the round's report states.

Take the content from the round's report (its changelog entry first, then its summary). Do not add claims that the
report does not make. Keep each entry under about 15 lines, in plain words. Wording rules: public remote, so no
personal names and no raw quotes of the owner; write home paths as `~/`.

The lint rounds of ENG8-H (F5 to F8B: `scripts/eng8h_gh0_lint.py` and `docs/ENG8H_GH0_LINT_CONTRACT.md`) changed a
script and a doc, not the engine. Give them one combined entry that names each round and its commit.

## Checks

- **D1a:** `git diff --stat` shows one file, additions only.
- **D1b:** a table in your report with one row per entry: order ID, commit, and the report it came from. Also list
  every round you skipped, with the reason.
- **D1c:** the added text holds no profanity, no credential-like string, no personal name and no absolute home or
  scratch path (the lead's commit screen checks it again).

## Mechanism & scope

- **Measures:** that the promotion carries one changelog entry per changing round, taken from that round's report.
- **Mechanism doc:** `none (docs-only order; the format is the existing tensor_cuda/CHANGELOG.md)`
- **Exercises:** the added CHANGELOG text against the round reports and git history.
- **Does not cover:** the promotion record (the lead writes it); any product or test file.
- **Operand census:** every seat-round report under the named artifact folders.
- **Baseline isolation:** before is `HEAD`'s `tensor_cuda/CHANGELOG.md`.
- **Required evidence:** D1a to D1c in the final message.
- **Forbidden configuration:** editing existing entries; a claim no report makes.

## Registration checklist (order-lint)

- **L09:** clock files none (docs only).
- **L16:** the cheapest pass would write one summary entry. Excluded: D1b requires one row per changing round, each
  traced to its report and commit.
- **L82:** write list: `tensor_cuda/CHANGELOG.md` and `/tmp/eng8pd1_*`.
- **L127:** a Claude seat cannot write report files; the final message is the report.
- **All other lessons:** n/a (docs only).

## Rules

Read `/mnt/Shared/HOUSE_RULES.md` and `/mnt/ForgeRealm/Project-Tensor/AGENTS.md` first. This order is immutable. NO git
writes, no subagents, no background waits, no deletes outside `/tmp`.

## Done

Your final message is the report: D1a, the D1b table and skip list, and D1c.
