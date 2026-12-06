#!/bin/bash
set -euo pipefail
receipts=/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1merge/artifacts/ds1t1/r3
tree=/tmp/ds1t1r3_after
w=/tmp/ds1t1r3_scratch/g5
so=_tensor_cuda.cpython-312-x86_64-linux-gnu.so
mkdir "$w"
cmd=(timeout 900s nice -n 19 strace -f -qq -e trace=openat,open,openat2,execve -o "$w/strace.txt"
     env -u PYTEST_ADDOPTS -u APA_P1F1_SRC -u ENG6_E_RECORD -u ENG6_E_RECORD_MODULE_SHA256 -u ENG6_PACKAGE_PARENT
     CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 OPENBLAS_NUM_THREADS=1
     OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "TMPDIR=$w"
     "PYTHONPATH=$tree/tensor_cuda:$tree/tc_signal:$tree"
     "APA_P1F1_NON_PACKED_MODULE=$tree/.tv1-products/nonpacked/$so"
     "APA_P1F1_PACKED_MODULE=$tree/tensor_cuda/tensor_cuda/$so"
     /usr/bin/python3 -B -P "$tree/scripts/tv1r2_suite.py" --out "$w/outcomes.json" --basetemp "$w/basetemp"
     tensor_cuda/tests/test_apa_ds1_pitched.py
     tensor_cuda/tests/test_apa_p1f1_cpu.py::test_r9_non_packed_module_raises_clear_error_before_allocating
     tensor_cuda/tests/test_apa_p1f1_cpu.py::test_r9_packed_build_loads_and_a_load_failure_raises_at_import)
printf '%q ' "${cmd[@]}" > "$receipts/G5_STRACE.command"
printf '\n' >> "$receipts/G5_STRACE.command"
rc=0
(cd "$tree" && "${cmd[@]}" > "$w/pytest.log" 2>&1) || rc=$?
printf '%s\n' "$rc" > "$receipts/G5_STRACE.exit"
cp "$w/pytest.log" "$receipts/G5_STRACE.pytest.log"
cp "$w/outcomes.json" "$receipts/G5_STRACE.outcomes.json"
gzip -c "$w/strace.txt" > "$receipts/G5_STRACE.txt.gz"
sha256sum "$w/strace.txt" "$w/outcomes.json" > "$receipts/G5_STRACE.sha256"
printf 'G5 strace exit %s\n' "$rc"
tail -n 3 "$w/pytest.log"
