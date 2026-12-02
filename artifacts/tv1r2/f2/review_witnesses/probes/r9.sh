set -eu
x=/tmp/tv1rev2_e2768ea55
s=$(mktemp -d "$TMPDIR/r9.XXXXXX")
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 TMPDIR="$s"
APA_P1F1_NON_PACKED_MODULE="$(python3 -c 'import _ctypes;print(_ctypes.__file__)')"
export APA_P1F1_NON_PACKED_MODULE
echo "configured library: $(basename "$APA_P1F1_NON_PACKED_MODULE")"
bwrap --ro-bind / / --dev /dev --proc /proc --bind "$s" "$s" --chdir "$x" python3 -m pytest -p no:cacheprovider --basetemp "$s/bt" -q tensor_cuda/tests/test_apa_p1f1_cpu.py::test_r9_non_packed_module_raises_clear_error_before_allocating

