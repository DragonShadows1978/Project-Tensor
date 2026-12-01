set -eu
test "$(awk '/MemAvailable/{print $2}' /proc/meminfo)" -ge 12582912
x=/tmp/tv1rev2_e2768ea55
p=$PWD/artifacts/tv1rev2/probes
s=$(mktemp -d "$TMPDIR/collection.XXXXXX")
export TMPDIR="$s"
export PYTHONPATH="$x/tensor_cuda:$x/tc_signal:$x" PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
run() {
  local tag=$1
  shift
  local code=0
  bwrap --ro-bind / / --dev /dev --proc /proc --tmpfs "$HOME/.cache/huggingface" --bind "$s" "$s" --chdir "$x" \
    python3 -B -P "$x/scripts/tv1r2_suite.py" --out "$s/$tag.json" --basetemp "$s/$tag-bt" "$@" > "$s/$tag.log" 2>&1 || code=$?
  echo "$tag exit=$code"
  python3 - "$s/$tag.json" <<'PY'
import json,sys
j=json.load(open(sys.argv[1]))
print('collected',len(j['collected']),'collection errors',sum(p['outcome']=='failed' for p in j['collection_outcomes']))
for n in j['collected']:
    if 'rail_bookkeeping' in n or 'pool_on_before_load' in n: print(n)
for p in j['phases']:
    if p['phase']=='call' or p['outcome']!='passed': print(p['id'].split('::')[-1],p['outcome'],p['reason'])
PY
}
run production --collect tensor_cuda/tests/test_apa_sp4g_a2.py tensor_cuda/tests/test_apa_sp4g_a7.py tensor_cuda/tests/test_apa_sp2.py tensor_cuda/tests/test_apa_spd1.py
PYTEST_ADDOPTS=--import-mode=importlib run lab --collect artifacts/apa_sp4g/lab_test_test_apa_sp4g_a2.py artifacts/apa_sp4g/lab_test_test_apa_sp4g_a7.py
run absent 'tensor_cuda/tests/test_apa_sp3.py::test_protocol2_wrong_stream_sha_red[file_bytes]' tensor_cuda/tests/test_apa_sp3_a4.py::test_hf_snapshot_cpu_import_load_and_sliced_head tensor_cuda/tests/test_apa_p1f1_cpu.py::test_r9_non_packed_module_raises_clear_error_before_allocating

