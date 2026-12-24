# DOCS-STREAMLINE-REV2 — 2026-12-24

**7/7 FIXED. No new findings.** Reviewed only `c1989a54f..6f7c9b599` by source, history, recorded measurements and archive collection.

- F-01 FIXED — `CHANGELOG.md:90–91` matches the commit subjects for INT2/INT3 (`72faefc2`), MXFP4 kernel and selector (`e4d39d14`, `7cfd55e3`), and sink-aware blend and attention (`c9584dfa`, `1c2e8b0c`).
- F-02 FIXED — `README.md:74`, `CHANGELOG.md:31` and `docs/APA.md:184–185` scope 1.08–1.12× to both models. `artifacts/ds1port_promotion/PROMOTION.md:67–68` reports 1.083–1.124× across five cells.
- F-03 FIXED — `README.md:243` and `legacy/README.md:3–6,15,20–21` distinguish the July notes and name both PyTorch dependencies. Both notes trace to `b1e4c2f07`. See `legacy/test_autograd_regressions_phase6.py:20` and `legacy/test_new_features.py:3`.
- F-04 FIXED — `legacy/README.md:17–21` and the empty `legacy/__init__.py` match all four collection logs at lines 1–64 and 76. The only ID change is the `legacy/` prefix. `scripts/eng9m1_suite.py:37,43` confirms the explicit suite targets.
- F-05 FIXED — `README.md:33–36,99–105,187–188`, `CHANGELOG.md:25–27` and `docs/APA.md:189–192` distinguish whole-model latency from attention timing. `apa_ab1_runner.py:35–40`, `apa_ab1_tuning.py:23` and `apa_ab1_arms.py:438–449` confirm Transformers, flash at layer 0 and session decode thereafter. `GPU_SPEED_SCORE.json:2–25,1608–1631` supports the 1.72× and 0.95× attention examples.
- F-06 FIXED — `README.md:244` lists `core/trinity_nano_tc.py`, present in the fix tree and cited at `docs/TRINITY_NANO_PORT_LEDGER.md:50`.
- F-07 FIXED — `docs/APA.md:176–179` matches the divisibility, creating-thread and 8-byte query alignment checks in `tensor_cuda/tensor_cuda/apa_decode_session.py:56–57,75,104–106,134,163–170`.

**New findings** — None. 0 BLOCKING, 0 MAJOR, 0 MINOR, 0 NIT.

## Collection evidence

The two minimal trees are `base` and `fix` under `/tmp/docsrev2_scratch/`. Each log is named for the tree and PYTHONPATH mode. Lines 1–64 are the IDs, 67–73 are the same two warnings, and 76 is the count. Removing only a leading `legacy/` made the four ID files byte-identical in their original order. Each contains 64 distinct IDs.

| File | IDs in each run |
|---|---:|
| test_autograd_regressions_phase6.py | 0 |
| test_new_features.py | 2 |
| test_phase4_adversarial.py | 1 |
| test_phase4_features.py | 23 |
| test_phase5_integration.py | 6 |
| test_tensor_gpu_v2_phase5.py | 24 |
| test_turboquant.py | 8 |

All seven modules loaded. Pytest declined the helper class `TestResults` because it defines a constructor in `test_autograd_regressions_phase6.py:26` and `test_tensor_gpu_v2_phase5.py:30` in both layouts. No test body ran.

The empty package marker changes test module names from `test_*` to `legacy.test_*` under default pytest imports. Each run used its own bytecode cache. Each contains the archive-local `tensor_gpu_v2/__init__` and five submodules, with no second package location. The fixed runs also cached the local `legacy/__init__`. No import collision occurred. The fixed tree has no competing `legacy.py`, duplicate test basename, root conftest or legacy conftest. The two tracked conftests are in sibling suites. Package discovery still includes only `tensor_gpu_v2*` at `pyproject.toml:26–28`. The archive license difference predates the fix.

The comparison covers the specified archive targets under Python 3.12 and pytest 9.0.2. It does not establish collection of the entire repository or behavior under other import modes. No GPU, engine test, build, legacy test execution or promotion was attempted. All requested checks ran.

## Record checks

- **DS1.** `artifacts/apa_ds1def_impl/G0_SCORER_SYNTH.json:154–298` gives SP/FLASH of 1.108, 1.085 and 1.124 for Qwen3-1.7B at 2K, 8K and 32K, and 1.083 and 1.101 for Qwen3-4B at 2K and 8K. The 32K result is the high endpoint.
- **Legacy notes.** `legacy/GEMMA4_ADAPTER_SUMMARY.md:1–5` dates the TensorCUDA summary to July 2. `legacy/BugsList:8–10` describes the adapter's expert matmul. Both first appear on July 6 and moved in `3118206b1`. The two summary copies have the same Git blob.
- **Session.** `scripts/apa_ds1def_harness/session_gpu.py:233–275` times 64 whole-model steps including logits and argmax, then 32 steps for attention events. `apa_ab1_arms.py:458–477` shows the layer hook. `docs/SUPPORT_MATRIX.md:18–20,35` and `cf4771180` confirm the August 4 snapshot. `artifacts/ds1def_promotion/PROMOTION.md:57–81` records the comparison scope and quality. `GPU_QUALITY_SCORE.json:3,17` rounds to 1.01 and 1.02 times the KL floor.
- **Latency.** SESSION divided by FLASH using the role indices in `artifacts/apa_ds1def_impl/f1/r2/GPU_SPEED_SCORE.json` reproduces every recorded whole-model ratio. Above 1 means more time per step. Only the 32K cell shows lower attention time, and its whole-model step still takes longer. The 1.72× example uses the ordinary 2K cell. The separately measured 32K-capacity variant at 2K rounds to 1.73×.

| Score lines | Cell | Capacity | Whole model | Attention |
|---|---|---|---:|---:|
| 2–25 | q17/2048 | stop row | 1.07249 | 1.72268 |
| 805–828 | q17/8192 | stop row | 1.08140 | 1.24374 |
| 1608–1631 | q17/32768 | stop row | 1.08458 | 0.95163 |
| 2411–2434 | q4/2048 | stop row | 1.09356 | 1.72393 |
| 3214–3237 | q4/8192 | stop row | 1.09409 | 1.25997 |
| 4017–4040 | q17/2048 | 32768 | 1.07681 | 1.72776 |
| 4820–4843 | q17/8192 | 32768 | 1.06279 | 1.27195 |
| 5623–5646 | q4/2048 | 16384 | 1.06883 | 1.74436 |
| 6426–6449 | q4/8192 | 16384 | 1.12677 | 1.29542 |

**Added lines.** Inspected all 33 additions in the five-file diff. No contradictory number, unsupported extension of the measurements, credential, token, key or local path found. All six relative links resolve in the fix tree. `README.md:74` points to `CHANGELOG.md:10` (#2026-12), lines 105 and 188 to the session promotion record, and lines 243–244 to the legacy README and Trinity Nano ledger. `legacy/README.md:4` resolves to the tracked `tensor_cuda/` directory.

## Prior art

No algorithm, selection rule, data structure, proof technique or optimization was proposed or implemented in this review. No prior art known to me.

## Changelog entry

2026-12-24 — DOCS-STREAMLINE-REV2 reviewed `6f7c9b599` against `c1989a54f` and confirmed the seven REV1 fixes. Collection matched `5a1d4859a` after the path rename. Review receipts only.

## Commands and exits

All batches used `TMPDIR=/tmp/docsrev2_scratch/ CUDA_VISIBLE_DEVICES=99 timeout 600s nice -n 19 bash -c` and Git used `--no-optional-locks`. The report appendix records the shell bodies.

- 1–3 · `cat`, `mkdir`, `ls`, `git show`, `git ls-tree`, `git log`, both `git archive | tar` extractions and `git diff c1989a54f 6f7c9b599` exited 0. The pre-collection `grep -rn "CUDA_VISIBLE_DEVICES" legacy tensor_gpu_v2` exited 1 with no matches.
- 4–5 · Order and tree reads exited 0. `cmp base/pyproject.toml fix/pyproject.toml` stopped batch 4 with exit 1. `diff -u` exited 1 for the license at line 11. `diff -qr` on the package and all seven test-file comparisons exited 0. Batch 5 exited 0.
- 6 · `CUDA_VISIBLE_DEVICES=99 python3 -P -m pytest -p no:cacheprovider --collect-only -q <targets>` ran from each archive root.

| Archive | Targets | PYTHONPATH | Exit | IDs |
|---|---|---|---:|---:|
| `5a1d4859a` | `test_*.py` | root | 0 | 64 |
| `5a1d4859a` | `test_*.py` | unset | 0 | 64 |
| `6f7c9b599` | `legacy/` | root | 0 | 64 |
| `6f7c9b599` | `legacy/` | unset | 0 | 64 |

- 7 · `grep`, `sed`, `cmp`, `sort -u`, `wc`, `cut`, `uniq`, `find` and `du` exited 0 for the ID and cache checks.
- 8–14 · `git show -s`, `git log --follow`, `git ls-tree`, `git diff --check`, `git diff -U0`, `git diff --stat`, `git diff --name-only`, numbered source reads and `python3 -B -P -` for the ratios all completed in batches with exit 0. Prefix greps exited 1 on the baseline as expected. Cache listings that included absent alternate paths were checked again with `find`.
- 15 · Quoted heredocs for both receipts and `python3 -B -P -` to verify them exited 0.

## Files read

- `/mnt/ForgeRealm/HOUSE_RULES.md`, supplied `AGENTS.md`, `orders/DOCS_STREAMLINE_REV2_CONFIRM_CODEX.md`, `artifacts/docs_streamline_rev1/{findings.json,REPORT.md}`.
- `README.md`, `CHANGELOG.md`, `docs/{APA,SUPPORT_MATRIX,TRINITY_NANO_PORT_LEDGER}.md`, `legacy/{README.md,__init__.py,GEMMA4_ADAPTER_SUMMARY.md,BugsList}`. Tree entries also checked for `core/trinity_nano_tc.py` and the external summary copy.
- `artifacts/{ds1port_promotion,ds1def_promotion}/PROMOTION.md`, `artifacts/apa_ds1def_impl/{REPORT.md,G0_SCORER_SYNTH.json}`, `artifacts/apa_ds1def_impl/f1/r2/{GPU_SPEED_SCORE.json,GPU_QUALITY_SCORE.json,PREFLIGHT.txt}`.
- `scripts/{eng9m1_suite,apa_ds1def_cpu}.py`, `scripts/apa_ds1def_harness/{apa_ab1_runner,apa_ab1_tuning,apa_ab1_arms,apa_ab1_jobs,session_gpu}.py`, `tensor_cuda/tensor_cuda/apa_decode_session.py`.
- Both archives’ `pyproject.toml`, `tensor_gpu_v2/*.py` and `test_{autograd_regressions_phase6,new_features,phase4_adversarial,phase4_features,phase5_integration,tensor_gpu_v2_phase5,turboquant}.py` at root or under `legacy/`. The override census scanned all of `legacy/` and `tensor_gpu_v2/`.
- Retained `/tmp/docsrev2_scratch/{base,fix}-{root,unset}.{log,ids}`, archive trees and cache listings. Verified `artifacts/docs_streamline_rev2/{REPORT.md,findings.json}`.

## Appendix — review command ledger

Each block ran in a fresh shell from the dispatched worktree with the wrapper above. Batch 4 stopped at the first comparison. Batch 5 completed the remaining checks. Batch 6's optional cache listing includes a directory absent in the baseline. Batch 12's optional glob listing includes one absent layout in each tree. Both sets of paths were checked separately in batches 7 and 13–14.

### 1 · exit 0

```bash
if test -f /mnt/ForgeRealm/HOUSE_RULES.md; then cat /mnt/ForgeRealm/HOUSE_RULES.md; else cat /mnt/Shared/HOUSE_RULES.md; fi
```

### 2 · exit 0

```bash
set -eo pipefail
mkdir -p "$TMPDIR" artifacts/docs_streamline_rev2
ls -la "$TMPDIR" artifacts/docs_streamline_rev2
git --no-optional-locks show 6f7c9b599:legacy/
git --no-optional-locks ls-tree --name-only 5a1d4859a | grep '^test_.*\.py$'
git --no-optional-locks log -1 --format='%h %s' --name-only
```

### 3 · exit 0

```bash
set -eo pipefail
mkdir "$TMPDIR/base" "$TMPDIR/fix"
git --no-optional-locks archive 6f7c9b599 tensor_gpu_v2 pyproject.toml legacy | tar -xf - -C "$TMPDIR/fix"
(cd "$TMPDIR/fix" && grep -rn "CUDA_VISIBLE_DEVICES" legacy tensor_gpu_v2) || echo "census exit $?"
git --no-optional-locks archive 5a1d4859a tensor_gpu_v2 pyproject.toml $(git --no-optional-locks ls-tree --name-only 5a1d4859a | grep '^test_.*\.py$') | tar -xf - -C "$TMPDIR/base"
git --no-optional-locks diff c1989a54f 6f7c9b599
cat artifacts/docs_streamline_rev1/{findings.json,REPORT.md}
```

### 4 · exit 1

```bash
set -eo pipefail
cat orders/DOCS_STREAMLINE_REV2_CONFIRM_CODEX.md
git --no-optional-locks diff --name-only 6f7c9b599 HEAD
git --no-optional-locks ls-tree -r --name-only 6f7c9b599 | grep -E '(^|/)(legacy\.py|conftest\.py|core/.*|test_(autograd_regressions_phase6|new_features|phase4_adversarial|phase4_features|phase5_integration|tensor_gpu_v2_phase5|turboquant)\.py)$'
cd "$TMPDIR"
cmp base/pyproject.toml fix/pyproject.toml
diff -qr base/tensor_gpu_v2 fix/tensor_gpu_v2
for f in base/test_*.py; do cmp "$f" "fix/legacy/${f##*/}"; done
cd fix
nl -ba pyproject.toml
wc -c legacy/__init__.py
grep -nE '^(import|from|sys\.|os\.|[^ #].*(cuda|cupy|device|torch))' legacy/test_*.py
head -70 tensor_gpu_v2/__init__.py
ls -a tensor_gpu_v2
```

### 5 · exit 0

```bash
cd "$TMPDIR"
diff -u base/pyproject.toml fix/pyproject.toml || echo "config diff exit $?"
diff -qr base/tensor_gpu_v2 fix/tensor_gpu_v2 || echo "pkg diff exit $?"
set -e
for f in base/test_*.py; do cmp "$f" "fix/legacy/${f##*/}"; done
cd fix
nl -ba pyproject.toml
wc -c legacy/__init__.py
grep -nE '^(import|from|sys\.|os\.|[^ #].*(cuda|cupy|device|torch))' legacy/test_*.py
head -70 tensor_gpu_v2/__init__.py
ls -a tensor_gpu_v2
```

### 6 · exit 0

```bash
set -u
for tree in base fix; do
  cd "$TMPDIR/$tree" || exit 2
  if [[ $tree == base ]]; then targets=(test_*.py); else targets=(legacy/); fi
  for mode in root unset; do
    if [[ $mode == root ]]; then export PYTHONPATH="$PWD"; else unset PYTHONPATH; fi
    prefix="${TMPDIR}${tree}-$mode"
    export PYTHONPYCACHEPREFIX="$prefix-cache" XDG_CACHE_HOME="$prefix-xdg" CUPY_CACHE_DIR="$prefix-cupy"
    CUDA_VISIBLE_DEVICES=99 python3 -P -m pytest -p no:cacheprovider --collect-only -q "${targets[@]}" >"$prefix.log" 2>&1
    echo "$tree $mode exit $?"
    tail -14 "$prefix.log"
    ls "$prefix-cache$PWD/tensor_gpu_v2" "$prefix-cache$PWD/legacy" 2>/dev/null || :
  done
done
```

### 7 · exit 0

```bash
set -eo pipefail
cd "$TMPDIR"
for p in base-root base-unset fix-root fix-unset; do
  grep '::' "$p.log" | sed 's|^legacy/||' >"$p.ids"
  cmp base-root.ids "$p.ids"
  sort -u "$p.ids" | wc -l
  cut -d: -f1 "$p.ids" | uniq -c
  find "$p-cache" -type f \( -path '*/tensor_gpu_v2/__init__*' -o -name 'conftest.*pyc' -o -path '*/legacy/__init__*' \)
done
nl -ba fix-root.log | tail -16
du -sh .
```

### 8 · exit 0

```bash
set -eo pipefail
git --no-optional-locks show -s --format='%h %as %s' 72faefc2 e4d39d14 7cfd55e3 c9584dfa 1c2e8b0c
for f in legacy/GEMMA4_ADAPTER_SUMMARY.md legacy/BugsList; do git --no-optional-locks log --follow --format='%h %as %s' 6f7c9b599 -- "$f"; nl -ba "$f" | head -12; done
git --no-optional-locks ls-tree 6f7c9b599 -- core/ legacy/__init__.py external/kimi-swarm/GEMMA4_ADAPTER_SUMMARY.md legacy/GEMMA4_ADAPTER_SUMMARY.md
nl -ba artifacts/ds1port_promotion/PROMOTION.md | sed -n '40,68p'
nl -ba artifacts/apa_ds1def_impl/G0_SCORER_SYNTH.json | sed -n '161,305p' | grep -E 'q17|q4|1\.0|1\.1|2048|8192|32768'
nl -ba artifacts/apa_ds1def_impl/f1/r2/GPU_SPEED_SCORE.json | sed -n '1,85p'
nl -ba artifacts/ds1def_promotion/PROMOTION.md | sed -n '20,34p;62,89p'
```

### 9 · exit 0

```bash
set -eo pipefail
for f in README.md CHANGELOG.md docs/APA.md legacy/README.md; do
  echo "$f"
  git --no-optional-locks show "6f7c9b599:$f" | nl -ba | grep -E 'whole-model|1\.0[68]|1\.72|0\.95|attention runs|matrix\]|predates|^ +[0-9]+\s+(## 2026-12|## 9\.|## 9 |## 8 |## 8\.|## Single-pass)|Trinity Nano|MXFP4|blend and fused|8-byte|divisible|layer 0|July 2026|CuPy era|Most of|legacy/|CuPy and|PyTorch|seven|five cells|test suites'
done
nl -ba docs/SUPPORT_MATRIX.md | sed -n '1,35p'
git --no-optional-locks log -1 --format='%h %as %s' 6f7c9b599 -- docs/SUPPORT_MATRIX.md
grep -n 'trinity_nano_tc' docs/TRINITY_NANO_PORT_LEDGER.md | head -6
grep -nE 'AutoModel|torch.bfloat16|LAYER0|SESSION|FLASH|session\.|attention_ms|mean_ms|layers\)' scripts/apa_ds1def_harness/apa_ab1_{runner,tuning,arms}.py
nl -ba tensor_cuda/tensor_cuda/apa_decode_session.py | sed -n '35,65p;96,110p;142,180p'
grep -nE 'PATHS =|tensor_cuda/tests' scripts/eng9m1_suite.py scripts/apa_ds1def_cpu.py | head -8
grep -nE '"q(17|4)/|"attention_ms"|"mean_ms"' artifacts/apa_ds1def_impl/f1/r2/GPU_SPEED_SCORE.json
```

### 10 · exit 0

```bash
set -eo pipefail
python3 -B -P - <<'PY'
import json
for cell,r in json.load(open('artifacts/apa_ds1def_impl/f1/r2/GPU_SPEED_SCORE.json')).items():
    s,f=map(r['roles'].index,['SESSION','FLASH'])
    print(cell, *[(r[k][s],r[k][f],r[k][s]/r[k][f]) for k in ['mean_ms','attention_ms']],r['ratios'][0],r['upper95'][0])
PY
nl -ba scripts/apa_ds1def_harness/apa_ab1_runner.py | sed -n '30,110p'
nl -ba scripts/apa_ds1def_harness/apa_ab1_arms.py | sed -n '435,455p'
nl -ba tensor_cuda/tensor_cuda/apa_decode_session.py | sed -n '65,95p;115,141p'
nl -ba artifacts/apa_ds1def_impl/G0_SCORER_SYNTH.json | sed -n '153,175p'
nl -ba artifacts/ds1def_promotion/PROMOTION.md | sed -n '47,62p'
nl -ba README.md | sed -n '30,51p'
nl -ba docs/APA.md | sed -n '184,208p'
grep -nE 'attention_ms|mean_ms|attn_ms' scripts/apa_ds1def_harness/{apa_ab1_jobs,session_gpu}.py
git --no-optional-locks diff --check c1989a54f 6f7c9b599
```

### 11 · exit 0

```bash
set -eo pipefail
nl -ba scripts/apa_ds1def_harness/session_gpu.py | sed -n '192,282p'
nl -ba scripts/apa_ds1def_harness/apa_ab1_jobs.py | sed -n '355,408p'
nl -ba scripts/apa_ds1def_harness/apa_ab1_arms.py | sed -n '455,512p'
nl -ba artifacts/docs_streamline_rev1/REPORT.md | sed -n '16,29p'
git --no-optional-locks diff -U0 c1989a54f 6f7c9b599 | grep '^+[^+]'
git --no-optional-locks ls-tree 6f7c9b599 -- CHANGELOG.md tensor_cuda legacy/README.md docs/TRINITY_NANO_PORT_LEDGER.md artifacts/ds1def_promotion/PROMOTION.md
grep -nE '^[^#].*(torch|cupy|cuda)' legacy/test_new_features.py | head -12
```

### 12 · exit 0

```bash
set -eo pipefail
git --no-optional-locks diff --stat c1989a54f 6f7c9b599
git --no-optional-locks ls-tree -r --name-only 6f7c9b599 | grep -E '(^|/)(legacy/(__init__\.py|conftest\.py)|tensor_gpu_v2/__init__\.py|pytest\.ini|pyproject\.toml|setup\.cfg|tox\.ini)$'
git --no-optional-locks show -s --format='%h %as %s' 6010c96e 6b5c257a
grep -nEi '4070|12 GB|12 GiB|12282|1228[0-9]' artifacts/ds1def_promotion/PROMOTION.md scripts/apa_ds1def_harness/session_gpu.py artifacts/apa_ds1def_impl/REPORT.md | head -12
grep -nE 'device=.cuda|cp\.cuda|cupy\.cuda' legacy/test_tensor_gpu_v2_phase5.py | head -8
for p in "$TMPDIR"*/; do if [[ $p == *-cache/ ]]; then ls "$p"${TMPDIR}*/test*.pyc "$p"${TMPDIR}*/legacy/test*.pyc 2>/dev/null | wc -l || :; fi; done
git --no-optional-locks diff --name-only 6f7c9b599 -- README.md CHANGELOG.md docs/APA.md legacy/ docs/SUPPORT_MATRIX.md docs/TRINITY_NANO_PORT_LEDGER.md artifacts/docs_streamline_rev1/ artifacts/ds1port_promotion/PROMOTION.md artifacts/ds1def_promotion/PROMOTION.md artifacts/apa_ds1def_impl/ scripts/apa_ds1def_harness/ scripts/eng9m1_suite.py scripts/apa_ds1def_cpu.py tensor_cuda/tensor_cuda/apa_decode_session.py
```

### 13 · exit 0

```bash
set -eo pipefail
grep -nEi '4070|12 GB|12 GiB' README.md docs/APA.md | head -12
git --no-optional-locks ls-tree -r --name-only 6f7c9b599 artifacts/apa_ds1def_impl/f1/r2/ | grep -Ei 'device|hardware|host|environment|nvml|preflight|gpu_info|gpu_manifest' | head -15 || echo "device filenames exit $?"
nl -ba legacy/README.md
nl -ba artifacts/apa_ds1def_impl/f1/r2/GPU_QUALITY_SCORE.json | head -32
nl -ba "$TMPDIR/base-root.log" | sed -n '1,5p;25,28p;32,34p;56,58p;67,76p'
for p in base-root base-unset fix-root fix-unset; do
  find "$TMPDIR/$p-cache$TMPDIR" -name 'test_*.pyc' | wc -l
  grep -c '^legacy/test_' "$TMPDIR/$p.log" || echo "base prefix count exit $?"
done
```

### 14 · exit 0

```bash
set -eo pipefail
head -15 artifacts/apa_ds1def_impl/f1/r2/PREFLIGHT.txt | cut -c1-140
for p in base-root base-unset fix-root fix-unset; do
  sed -n '1,64p' "$TMPDIR/$p.log" | grep -cE '^(legacy/)?test_.*\.py::'
  sed -n '1,64p' "$TMPDIR/$p.log" | grep -cE '^legacy/test_.*\.py::' || echo "no prefix exit $?"
done
git --no-optional-locks diff --name-only 6f7c9b599 -- artifacts/apa_ds1def_impl/f1/r2/PREFLIGHT.txt
git --no-optional-locks ls-tree -r --name-only 6f7c9b599 -- legacy tensor_gpu_v2
```

### 15 · exit 0

Wrote the two files by quoted heredoc in `artifacts/docs_streamline_rev2/`. Reopened them with Python to check the JSON, verdicts, collection counts and ordered ID equality against the four retained logs.
