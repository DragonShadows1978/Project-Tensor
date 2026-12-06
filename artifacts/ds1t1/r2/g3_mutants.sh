#!/bin/bash
set -euo pipefail
receipts=/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1merge/artifacts/ds1t1/r2
tree=/tmp/ds1t1r2_after
scratch=/tmp/ds1t1r2_scratch/g3
nonpacked=$tree/.tv1-products/nonpacked/_tensor_cuda.cpython-312-x86_64-linux-gnu.so
r9=tensor_cuda/tests/test_apa_p1f1_cpu.py::test_r9_non_packed_module_raises_clear_error_before_allocating
mkdir "$scratch"
for arm in control apa_eb3_pitched apa_eb4_pitched; do
    w=$scratch/$arm
    mkdir "$w"
    cp -r "$tree/tensor_cuda/tensor_cuda" "$w/tensor_cuda"
    if [[ $arm != control ]]; then
        line="    $arm = _packed_stub(\"$arm\")"
        test "$(grep -cxF "$line" "$w/tensor_cuda/__init__.py")" = 1
        grep -vxF "$line" "$tree/tensor_cuda/tensor_cuda/__init__.py" > "$w/tensor_cuda/__init__.py"
    fi
    diff "$tree/tensor_cuda/tensor_cuda/__init__.py" "$w/tensor_cuda/__init__.py" > "$receipts/G3_$arm.diff" || test $? = 1
    rc=0
    (cd "$tree" && timeout 600s nice -n 19 env -u PYTEST_ADDOPTS -u APA_P1F1_PACKED_MODULE -u ENG6_E_RECORD \
        CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 TMPDIR="$w" \
        "PYTHONPATH=$tree/tensor_cuda:$tree/tc_signal:$tree" "APA_P1F1_NON_PACKED_MODULE=$nonpacked" \
        "APA_P1F1_SRC=$w/tensor_cuda" \
        /usr/bin/python3 -B -P "$tree/scripts/tv1r2_suite.py" --out "$w/outcomes.json" --basetemp "$w/basetemp" "$r9" \
        > "$w/pytest.log" 2>&1) || rc=$?
    printf '%s\n' "$rc" > "$receipts/G3_$arm.exit"
    cp "$w/pytest.log" "$receipts/G3_$arm.log"
    cp "$w/outcomes.json" "$receipts/G3_$arm.outcomes.json"
    printf 'G3 %s exit %s\n' "$arm" "$rc"
done
