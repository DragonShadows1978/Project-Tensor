+ set -euo pipefail
+ root=/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1merge
+ a=/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1merge/artifacts/ds1merge
+ scratch=/tmp/ds1merge_scratch
+ arm=after
+ mode=lab
+ upper=AFTER
+ [[ lab == lab ]]
+ name=LAB_COLLECT
+ export PYTEST_ADDOPTS=--import-mode=importlib
+ PYTEST_ADDOPTS=--import-mode=importlib
+ mapfile -t targets
+ args=(--collect "${targets[@]}")
+ tree=/tmp/ds1merge_after
+ w=/tmp/ds1merge_scratch/LAB_COLLECT
+ mkdir -p /tmp/ds1merge_scratch/LAB_COLLECT/eng6_shim
+ export CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
+ CUDA_VISIBLE_DEVICES=
+ PYTHONDONTWRITEBYTECODE=1
+ PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
+ export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TMPDIR=/tmp/ds1merge_scratch/LAB_COLLECT
+ OPENBLAS_NUM_THREADS=1
+ OMP_NUM_THREADS=1
+ MKL_NUM_THREADS=1
+ TMPDIR=/tmp/ds1merge_scratch/LAB_COLLECT
+ export PYTHONPATH=/tmp/ds1merge_after/tensor_cuda:/tmp/ds1merge_after/tc_signal:/tmp/ds1merge_after
+ PYTHONPATH=/tmp/ds1merge_after/tensor_cuda:/tmp/ds1merge_after/tc_signal:/tmp/ds1merge_after
+ export APA_P1F1_NON_PACKED_MODULE=/tmp/ds1merge_after/.tv1-products/nonpacked/_tensor_cuda.cpython-312-x86_64-linux-gnu.so
+ APA_P1F1_NON_PACKED_MODULE=/tmp/ds1merge_after/.tv1-products/nonpacked/_tensor_cuda.cpython-312-x86_64-linux-gnu.so
+ export TC_SIGNAL_PYBIND11_INCLUDE=/tmp/ds1merge_after/tensor_cuda/build/_deps/pybind11-src/include
+ TC_SIGNAL_PYBIND11_INCLUDE=/tmp/ds1merge_after/tensor_cuda/build/_deps/pybind11-src/include
+ unset ENG6_E_RECORD ENG6_E_RECORD_MODULE_SHA256 ENG6_PACKAGE_PARENT
+ bwrap --ro-bind / / --dev /dev --proc /proc --tmpfs /tmp --ro-bind /tmp/ds1merge_after /tmp/ds1merge_after --ro-bind /tmp/ds1merge_after.export.json /tmp/ds1merge_after.export.json --bind /tmp/ds1merge_scratch/LAB_COLLECT/eng6_shim /tmp/eng6_shim --bind /tmp/ds1merge_scratch/LAB_COLLECT /tmp/ds1merge_scratch/LAB_COLLECT --chdir /tmp/ds1merge_after /usr/bin/python3 -B -P /tmp/ds1merge_after/scripts/tv1r2_suite.py --out /tmp/ds1merge_scratch/LAB_COLLECT/outcomes.json --basetemp /tmp/ds1merge_scratch/LAB_COLLECT/basetemp --collect artifacts/apa_p1f2/lab_test_test_apa_p1f2_cpu.py artifacts/apa_sp1/gpu/lab_test_test_apa_sp1_1.py artifacts/apa_sp1/lab_test_test_apa_sp1_reference.py artifacts/apa_sp2/lab_test_test_apa_sp2.py artifacts/apa_sp3/lab_test_test_apa_sp3.py artifacts/apa_sp3/lab_test_test_apa_sp3_a5.py artifacts/apa_sp3/lab_test_test_apa_sp3_a6.py artifacts/apa_sp4g/jobs/lab_test_test_apa_sp4g.py artifacts/apa_sp4g/jobs_a4/lab_test_test_apa_sp4g_a4.py artifacts/apa_sp4g/jobs_a4/lab_test_test_apa_sp4g_a5.py artifacts/apa_sp4g/lab_test_test_apa_sp4g.py artifacts/apa_sp4g/lab_test_test_apa_sp4g_a2.py artifacts/apa_sp4g/lab_test_test_apa_sp4g_a7.py artifacts/apa_spd1/lab_test_test_apa_spd1.py
