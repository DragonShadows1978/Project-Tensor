+ set -euo pipefail
+ root=/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1merge
+ a=/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1merge/artifacts/ds1merge
+ scratch=/tmp/ds1merge_scratch
+ arm=before
+ mode=collect
+ upper=BEFORE
+ [[ collect == lab ]]
+ [[ collect == collect ]]
+ name=DEFAULT_BEFORE
+ unset PYTEST_ADDOPTS
+ args=(--collect)
+ tree=/tmp/ds1merge_before
+ w=/tmp/ds1merge_scratch/DEFAULT_BEFORE
+ mkdir -p /tmp/ds1merge_scratch/DEFAULT_BEFORE/eng6_shim
+ export CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
+ CUDA_VISIBLE_DEVICES=
+ PYTHONDONTWRITEBYTECODE=1
+ PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
+ export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TMPDIR=/tmp/ds1merge_scratch/DEFAULT_BEFORE
+ OPENBLAS_NUM_THREADS=1
+ OMP_NUM_THREADS=1
+ MKL_NUM_THREADS=1
+ TMPDIR=/tmp/ds1merge_scratch/DEFAULT_BEFORE
+ export PYTHONPATH=/tmp/ds1merge_before/tensor_cuda:/tmp/ds1merge_before/tc_signal:/tmp/ds1merge_before
+ PYTHONPATH=/tmp/ds1merge_before/tensor_cuda:/tmp/ds1merge_before/tc_signal:/tmp/ds1merge_before
+ export APA_P1F1_NON_PACKED_MODULE=/tmp/ds1merge_before/.tv1-products/nonpacked/_tensor_cuda.cpython-312-x86_64-linux-gnu.so
+ APA_P1F1_NON_PACKED_MODULE=/tmp/ds1merge_before/.tv1-products/nonpacked/_tensor_cuda.cpython-312-x86_64-linux-gnu.so
+ export TC_SIGNAL_PYBIND11_INCLUDE=/tmp/ds1merge_before/tensor_cuda/build/_deps/pybind11-src/include
+ TC_SIGNAL_PYBIND11_INCLUDE=/tmp/ds1merge_before/tensor_cuda/build/_deps/pybind11-src/include
+ unset ENG6_E_RECORD ENG6_E_RECORD_MODULE_SHA256 ENG6_PACKAGE_PARENT
+ bwrap --ro-bind / / --dev /dev --proc /proc --tmpfs /tmp --ro-bind /tmp/ds1merge_before /tmp/ds1merge_before --ro-bind /tmp/ds1merge_before.export.json /tmp/ds1merge_before.export.json --bind /tmp/ds1merge_scratch/DEFAULT_BEFORE/eng6_shim /tmp/eng6_shim --bind /tmp/ds1merge_scratch/DEFAULT_BEFORE /tmp/ds1merge_scratch/DEFAULT_BEFORE --chdir /tmp/ds1merge_before /usr/bin/python3 -B -P /tmp/ds1merge_before/scripts/tv1r2_suite.py --out /tmp/ds1merge_scratch/DEFAULT_BEFORE/outcomes.json --basetemp /tmp/ds1merge_scratch/DEFAULT_BEFORE/basetemp --collect
