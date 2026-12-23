# ENG9-M1: lead re-run of the CPU classifier on a git archive (L160)

Commit: `f4356c97a`. Command, run from the archive root: `CUDA_VISIBLE_DEVICES=99 python3 -B -P
scripts/eng9m1_classify.py classify cpu99,cpuempty artifacts/eng9m1/<out>.json`.

1. Archive plus the 12 held-back suite files of this round (`HELD_BACK.tsv`, `artifacts/eng9m1/suite/*`): verdict
   PASS, the same IDs and rule counts, 0 unexpected, class R 0. Class M reads 919 (cpu99) and 814 (cpuempty) instead of
   0: the message comparison reads series D's `part_2/outcomes.json`, which ENG9C-F1's commit held back (home paths in
   tracebacks), so D's messages for those IDs are missing.
2. Also overlaid: the 4 git-ignored `part_2/outcomes.json` files of `artifacts/eng9c_f1/suite/{cpu99,cpuempty}_{C,D}/`
   and the 4 `part_1/outcomes.json` files of `artifacts/eng9c/suite/{cpu99,cpuempty}_{B,C}/`. The output is byte-equal
   to `M4_CPU_CLASSIFY.json`.

The commit reproduces the verdict. The report-only message field needs record files that stay local with the worktree.
