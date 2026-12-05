+ set -euo pipefail
+ root=/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1merge
+ a=/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1merge/artifacts/ds1merge
+ scratch=/tmp/ds1merge_scratch
+ arm=after
+ mode=run
+ upper=AFTER
+ [[ run == lab ]]
+ [[ run == collect ]]
+ name=CPU_AFTER
+ unset PYTEST_ADDOPTS
+ args=(tensor_cuda/tests tc_signal/tests)
+ tree=/tmp/ds1merge_after
+ w=/tmp/ds1merge_scratch/CPU_AFTER
+ mkdir -p /tmp/ds1merge_scratch/CPU_AFTER/eng6_shim
+ export CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
+ CUDA_VISIBLE_DEVICES=
+ PYTHONDONTWRITEBYTECODE=1
+ PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
+ export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TMPDIR=/tmp/ds1merge_scratch/CPU_AFTER
+ OPENBLAS_NUM_THREADS=1
+ OMP_NUM_THREADS=1
+ MKL_NUM_THREADS=1
+ TMPDIR=/tmp/ds1merge_scratch/CPU_AFTER
+ export PYTHONPATH=/tmp/ds1merge_after/tensor_cuda:/tmp/ds1merge_after/tc_signal:/tmp/ds1merge_after
+ PYTHONPATH=/tmp/ds1merge_after/tensor_cuda:/tmp/ds1merge_after/tc_signal:/tmp/ds1merge_after
+ export APA_P1F1_NON_PACKED_MODULE=/tmp/ds1merge_after/.tv1-products/nonpacked/_tensor_cuda.cpython-312-x86_64-linux-gnu.so
+ APA_P1F1_NON_PACKED_MODULE=/tmp/ds1merge_after/.tv1-products/nonpacked/_tensor_cuda.cpython-312-x86_64-linux-gnu.so
+ export TC_SIGNAL_PYBIND11_INCLUDE=/tmp/ds1merge_after/tensor_cuda/build/_deps/pybind11-src/include
+ TC_SIGNAL_PYBIND11_INCLUDE=/tmp/ds1merge_after/tensor_cuda/build/_deps/pybind11-src/include
+ unset ENG6_E_RECORD ENG6_E_RECORD_MODULE_SHA256 ENG6_PACKAGE_PARENT
+ bwrap --ro-bind / / --dev /dev --proc /proc --tmpfs /tmp --ro-bind /tmp/ds1merge_after /tmp/ds1merge_after --ro-bind /tmp/ds1merge_after.export.json /tmp/ds1merge_after.export.json --bind /tmp/ds1merge_scratch/CPU_AFTER/eng6_shim /tmp/eng6_shim --bind /tmp/ds1merge_scratch/CPU_AFTER /tmp/ds1merge_scratch/CPU_AFTER --chdir /tmp/ds1merge_after /usr/bin/python3 -B -P /tmp/ds1merge_after/scripts/tv1r2_suite.py --out /tmp/ds1merge_scratch/CPU_AFTER/outcomes.json --basetemp /tmp/ds1merge_scratch/CPU_AFTER/basetemp tensor_cuda/tests tc_signal/tests
