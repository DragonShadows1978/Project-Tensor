#!/bin/bash
# REV2 static probes (git reads only). Run from the worktree root.
P="tensor_cuda/src tensor_cuda/include tensor_cuda/tensor_cuda tensor_cuda/CMakeLists.txt"
echo "## Diff A stat (ad69c50db..6bc3efc72)"; git diff --stat ad69c50db 6bc3efc72 -- $P
echo "## Diff B stat (2ae7d04ff..49f53e558)"; git diff --stat 2ae7d04ff 49f53e558 -- $P
echo "## DS1 own stat (7a21f68e4..6bc3efc72)"; git diff --stat 7a21f68e4 6bc3efc72 -- $P
echo "## merge-base(2ae7d04ff,6bc3efc72)"; git merge-base 2ae7d04ff 6bc3efc72
echo "## hunk bodies of Diff B vs DS1-own, ignoring @@ line numbers and index lines"
diff <(git diff 7a21f68e4 6bc3efc72 -- $P | sed -E 's/^@@ .* @@/@@/; /^index /d') \
     <(git diff 2ae7d04ff 49f53e558 -- $P | sed -E 's/^@@ .* @@/@@/; /^index /d') && echo "IDENTICAL"
echo "## per-file blob equality DS1 tip vs promotion tree"
for f in $(git diff --name-only 7a21f68e4 6bc3efc72 -- $P); do
  a=$(git rev-parse 6bc3efc72:$f); b=$(git rev-parse 49f53e558:$f); echo "$f $([ $a = $b ] && echo EQUAL || echo DIFFER)"; done
echo "## main's engine diff files (7a21f68e4..2ae7d04ff)"; git diff --stat 7a21f68e4 2ae7d04ff -- $P | tail -13
echo "## main's hunks in bindings.cpp / __init__.py (line ranges)"
git diff -U0 7a21f68e4 2ae7d04ff -- tensor_cuda/src/bindings.cpp tensor_cuda/tensor_cuda/__init__.py | grep -E '^(\+\+\+|@@)'
echo "## DS1 hunks in merged bindings.cpp / __init__.py (line ranges)"
git diff -U0 2ae7d04ff 49f53e558 -- tensor_cuda/src/bindings.cpp tensor_cuda/tensor_cuda/__init__.py | grep -E '^(\+\+\+|@@)'
echo "## engine/test paths equal between 4917185ca (built) and 49f53e558, and 49f53e558 vs HEAD"
git diff --quiet 4917185ca 49f53e558 -- tensor_cuda tests tc_signal && echo "4917185ca == 49f53e558 (tensor_cuda tests tc_signal)"
git diff --quiet 49f53e558 HEAD -- tensor_cuda tests tc_signal scripts/apa_ds1port_host.py && echo "49f53e558 == HEAD (tensor_cuda tests tc_signal)"
echo "## helper functions DS1 calls, base vs merged (kernels.cu)"
for pat in '^void cuda_check_last' '^void check_cuda_status' '^class CheckedDeviceGuard' '^bool same_device' '^inline void apa_int4_fixed_partition_layout'; do
  a=$(git show 7a21f68e4:tensor_cuda/src/kernels.cu | awk -v p="$pat" '$0~p{f=1} f{print; if($0~/^}/)exit}' | sha256sum | cut -c1-16)
  b=$(git show 49f53e558:tensor_cuda/src/kernels.cu | awk -v p="$pat" '$0~p{f=1} f{print; if($0~/^}/)exit}' | sha256sum | cut -c1-16)
  echo "$pat base=$a merged=$b $([ $a = $b ] && echo SAME || echo CHANGED)"; done
echo "## launcher.cuh / apa_packed.py / core.h Storage struct unchanged base vs merged"
git diff --quiet 7a21f68e4 49f53e558 -- tensor_cuda/src/apa_spo/launcher.cuh && echo "launcher.cuh SAME"
git diff --quiet 7a21f68e4 49f53e558 -- tensor_cuda/tensor_cuda/apa_packed.py && echo "apa_packed.py SAME"
echo "## production tests in 49f53e558 naming any DS1 entry"
git grep -n -E "apa_eb3_pitched|apa_eb4_pitched|eb3_run_pitched|eb4_run_pitched|packed_prepare_pitched|packed_append_pitched|append_pitched|_p1_test_run_pitched|row_stride" 49f53e558 -- tensor_cuda/tests tc_signal/tests tests; echo "git grep rc=$? (1 = no match)"
echo "## R9 stub list in production's non-packed test"
git show 49f53e558:tensor_cuda/tests/test_apa_p1f1_cpu.py | grep -n 'for name in ("ApaSpq1Workspace"'
