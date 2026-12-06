#!/bin/bash
set -euo pipefail
root=/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1merge
receipts=$root/artifacts/ds1t1/r2
scratch=/tmp/ds1t1r2_scratch
tree=/tmp/ds1t1r2_after
name=$1
shift
w=$scratch/$name
mkdir "$w" "$w/eng6_shim"
min_kib=12582912
for ((attempt=0; attempt<=30; attempt++)); do
    available=$(timeout 10s awk '/^MemAvailable:/ {print $2}' /proc/meminfo)
    printf '%s %s KiB available; minimum %s KiB\n' "$(date -u +%FT%TZ)" "$available" "$min_kib" >> "$receipts/$name.floor"
    if ((available >= min_kib)); then break; fi
    if ((attempt == 30)); then exit 90; fi
    timeout 65s sleep 60
done
envs=(CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
      OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "TMPDIR=$w"
      "PYTHONPATH=$tree/tensor_cuda:$tree/tc_signal:$tree"
      "APA_P1F1_NON_PACKED_MODULE=$tree/.tv1-products/nonpacked/_tensor_cuda.cpython-312-x86_64-linux-gnu.so"
      "TC_SIGNAL_PYBIND11_INCLUDE=$tree/tensor_cuda/build/_deps/pybind11-src/include")
case $name in
    G2B_LAB*) envs+=("PYTEST_ADDOPTS=--import-mode=importlib");;
esac
cmd=(systemd-run --user --scope --quiet -p MemoryMax=12G -p OOMPolicy=continue -p CPUWeight=50
     "--unit=ds1t1r2-${name,,}"
     timeout 1800s nice -n 19 /usr/bin/time -v -o "$receipts/$name.resources"
     env -u PYTEST_ADDOPTS -u APA_P1F1_PACKED_MODULE -u APA_P1F1_SRC -u ENG6_E_RECORD
     -u ENG6_E_RECORD_MODULE_SHA256 -u ENG6_PACKAGE_PARENT "${envs[@]}"
     bwrap --ro-bind / / --dev /dev --proc /proc --tmpfs /tmp
     --ro-bind "$tree" "$tree" --ro-bind "$tree.export.json" "$tree.export.json"
     --bind "$w/eng6_shim" /tmp/eng6_shim --bind "$w" "$w" --chdir "$tree"
     /usr/bin/python3 -B -P "$tree/scripts/tv1r2_suite.py"
     --out "$w/outcomes.json" --basetemp "$w/basetemp" "$@")
printf '%q ' "${cmd[@]}" > "$receipts/$name.command"
printf '\n' >> "$receipts/$name.command"
rc=0
"${cmd[@]}" > "$w/pytest.log" 2>&1 || rc=$?
printf '%s\n' "$rc" > "$receipts/$name.exit"
tail -n 4 "$w/pytest.log" > "$receipts/$name.summary"
sha256sum "$w/pytest.log" > "$receipts/$name.sha256"
if [[ -f "$w/outcomes.json" ]]; then
    sha256sum "$w/outcomes.json" >> "$receipts/$name.sha256"
    gzip -c "$w/outcomes.json" > "$receipts/$name.json.gz"
fi
printf '%s exit %s\n' "$name" "$rc"
cat "$receipts/$name.summary"
test -f "$w/outcomes.json"
