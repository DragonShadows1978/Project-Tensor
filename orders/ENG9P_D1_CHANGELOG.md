# ENG9P-D1: CHANGELOG entries for the ENG9 promotion (Claude seat; docs only)

Follows: the ENG9 promotion assembly `eng9prom` (`a587cbb98`, with the merge check ENG9-M1 on top). Its three lanes
(ENG9-A, ENG9-B, ENG9-C) each ended their implementation and fix rounds with a changelog entry in the round report.
None was appended. House rule (lean code): the lead appends one entry per order at merge.
ID reuse: none.

YOUR WRITABLE TARGET is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng9c`,
limited to two files: `tensor_cuda/CHANGELOG.md` (append only) and `tc_signal/CHANGELOG.md` (new file). Scratch goes
under `/tmp/eng9pd1_*`. Edits there are AUTHORIZED. Every other file is read-only, including `artifacts/eng9m1/` and
`scripts/`, which a lead GPU runner is writing to now. No git writes, no build, no GPU, no subagents, no deletes outside
`/tmp`.

## The entries

Append one entry for each round that changed product or test files, in commit order. The rounds are the seat rounds
under `artifacts/eng9a/`, `artifacts/eng9a_f1/`, `artifacts/eng9b/`, `artifacts/eng9b_f1/`, `artifacts/eng9c/` and
`artifacts/eng9c_f1/`, with their amendments (`orders/ENG9A_A1_*`, `orders/ENG9A_F1_A1_*`, `orders/ENG9B_F1_A1_*`).
Skip reviews (`*_rev1`, `*_rev2`), the S0 surveys, the merge check and lead receipt commits. SP4G-PIN2 already has its
entry; leave it as it is. Find each round's commit with `git log --format='%h %s' -- <its product and test files>` on
this branch, and confirm it with `git show --stat <commit>`.

Each entry follows the existing file's form:
- the heading line `## <date> — <ORDER ID> (<order file>), commit: <short hash>`;
- bullets with what changed;
- the ruling or requirement it answers (finding IDs);
- the measured evidence the round's report states.

Where a round changed files under `tc_signal/`, those changes go in an entry of the same form in a new
`tc_signal/CHANGELOG.md`. Open it with a one-line title (`# tc_signal changelog`). The `tensor_cuda` entry for that round
names only the `tensor_cuda` files.

Take the content from the round's report (its changelog entry first, then its summary). Do not add claims that the
report does not make. Keep each entry under about 15 lines, in plain words.

## Checks

- **D1a:** `git diff --stat` shows `tensor_cuda/CHANGELOG.md` with additions only, and `git status --short` shows
  `tc_signal/CHANGELOG.md` as the only new file.
- **D1b:** a table in your report with one row per entry: order ID, file, commit, and the report it came from. Also
  list every round you skipped, with the reason.
- **D1c:** the added text holds no profanity, no credential-like string, no personal name and no absolute home or
  scratch path (the lead's commit screen checks it again).

## Mechanism & scope

- **Measures:** that the promotion carries one changelog entry per changing round, taken from that round's report.
- **Mechanism doc:** `none (docs-only order, the format is the existing tensor_cuda/CHANGELOG.md)`
- **Exercises:** the added CHANGELOG text against the round reports and git history.
- **Does not cover:** the promotion record (the lead writes it); any product or test file.
- **Operand census:** every seat-round report under the named artifact folders.
- **Baseline isolation:** before is `HEAD`'s `tensor_cuda/CHANGELOG.md`; `tc_signal/CHANGELOG.md` does not exist.
- **Required evidence:** D1a to D1c in the final message.
- **Forbidden configuration:** editing existing entries; a claim no report makes.

## Registration checklist (order-lint)

- **L09:** clock files none (docs only).
- **L16:** the cheapest pass would write one summary entry. Excluded: D1b requires one row per changing round, each
  traced to its report and commit.
- **L82:** write list: `tensor_cuda/CHANGELOG.md`, `tc_signal/CHANGELOG.md` and `/tmp/eng9pd1_*`.
- **L127:** a Claude seat cannot write report files; the final message is the report.
- **All other lessons:** n/a (docs only).

## Rules

Read `/mnt/Shared/HOUSE_RULES.md` and `/mnt/ForgeRealm/Project-Tensor/AGENTS.md` first. This order is immutable. NO git
writes, no subagents, no background waits, no deletes outside `/tmp`. Write as if public: no personal names; home paths
as `os.path.expanduser('~/…')` or `$HOME/…`; other projects' code cited as file:line, never copied into receipts.

## Done

Your final message is the report: D1a, the D1b table and skip list, and D1c.
