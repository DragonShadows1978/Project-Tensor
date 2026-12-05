#!/bin/bash
set -euo pipefail
root=/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1merge
receipts=$root/artifacts/ds1t1/r3
tree=/tmp/ds1t1r3_after
base=/tmp/ds1t1r3_scratch/flagreach
mkdir "$base"
git -C "$root" --no-optional-locks show HEAD:tensor_cuda/tests/test_apa_ds1_pitched.py > "$base/head_source.py"
cp "$tree/tensor_cuda/tests/test_apa_ds1_pitched.py" "$base/r3_source.py"
sha256sum "$base/head_source.py" "$base/r3_source.py" > "$receipts/FLAG_REACH.sources.sha256"
for arm in r3 head; do
    mkdir "$base/$arm"
    python3 -I -B - "$base/${arm}_source.py" "$base/$arm/test_flagreach_$arm.py" <<'PY'
import sys
src, dst = sys.argv[1:3]
text = open(src).read()
gate = 'if not torch.cuda.is_available():\n    pytest.skip("CUDA device required", allow_module_level=True)\n'
assert text.count(gate) == 1
probe = '''

def flag_reach_operands():
    z = np.zeros
    q = tc.tensor(z((1, 2, 1, 128), np.float32), dtype="bfloat16", device="cpu")
    k = tc.tensor(z((1, 1, 4, 128), np.float32), dtype="bfloat16", device="cpu")
    packed = (tc.tensor(z((1, 1, 4, 64), np.uint8), dtype="uint8", device="cpu"),
              tc.tensor(z((1, 1, 4), np.float32), device="cpu"),
              tc.tensor(z((1, 128, 128), np.float32), device="cpu"),
              tc.tensor(z((16,), np.float32), device="cpu"))
    vi = tc.tensor(z((1, 1, 4, 128), np.uint8), dtype="uint8", device="cpu")
    vs = tc.tensor(z((1, 1, 4), np.float32), device="cpu")
    return q, k, packed, vi, vs


def test_flag_reach_entries():
    import json, os
    q, k, packed, vi, vs = flag_reach_operands()
    pitch = dict(S=4, valid_rows=4)
    calls = {
        "apa_eb3": lambda: tc.apa_eb3(q, k, k, packed, 0.125, 8.1),
        "apa_eb3_pitched": lambda: tc.apa_eb3_pitched(q, k, k, packed, 0.125, 8.1, **pitch),
        "apa_eb4": lambda: tc.apa_eb4(q, k, k, vi, vs, packed, 0.125, 8.1, 0.05),
        "apa_eb4_pitched": lambda: tc.apa_eb4_pitched(q, k, k, vi, vs, packed, 0.125, 8.1, 0.05, **pitch),
    }
    seen = {"TC_APA_SP": os.environ.get("TC_APA_SP")}
    for name, call in calls.items():
        with pytest.raises(RuntimeError) as error:
            call()
        seen[name] = str(error.value)
    with open(os.environ["FLAG_REACH_OUT"], "x") as stream:
        json.dump(seen, stream, indent=2)
'''
open(dst, "w").write(text.replace(gate, "") + probe)
PY
    diff "$base/${arm}_source.py" "$base/$arm/test_flagreach_$arm.py" > "$receipts/FLAG_REACH_$arm.copy.diff" || test $? = 1
    rc=0
    (cd "$base/$arm" && timeout 300s nice -n 19 env -u TC_APA_SP -u PYTEST_ADDOPTS CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 \
        PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 "PYTHONPATH=$tree/tensor_cuda" "FLAG_REACH_OUT=$base/$arm/seen.json" \
        python3 -B -m pytest -p no:cacheprovider -q -rA --rootdir "$base/$arm" "test_flagreach_$arm.py" \
        -k test_flag_reach_entries > "$base/$arm/pytest.log" 2>&1) || rc=$?
    printf '%s\n' "$rc" > "$receipts/FLAG_REACH_$arm.exit"
    cp "$base/$arm/pytest.log" "$receipts/FLAG_REACH_$arm.pytest.log"
    cp "$base/$arm/seen.json" "$receipts/FLAG_REACH_$arm.seen.json"
    printf '%s exit %s\n' "$arm" "$rc"
    tail -n 2 "$base/$arm/pytest.log"
    cat "$base/$arm/seen.json"; echo
done
python3 -I -B - "$receipts" <<'PY'
import json, sys
from pathlib import Path
r = Path(sys.argv[1])
flag = "apa_sp: experimental entry requires TC_APA_SP=1 (default OFF)"
r3 = json.loads((r / "FLAG_REACH_r3.seen.json").read_text())
head = json.loads((r / "FLAG_REACH_head.seen.json").read_text())
names = ("apa_eb3", "apa_eb3_pitched", "apa_eb4", "apa_eb4_pitched")
assert int((r / "FLAG_REACH_r3.exit").read_text()) == 0 and int((r / "FLAG_REACH_head.exit").read_text()) == 0
assert r3["TC_APA_SP"] == "1" and head["TC_APA_SP"] is None, (r3["TC_APA_SP"], head["TC_APA_SP"])
assert all(head[n] == flag for n in names), head
want = {"apa_eb3": "apa_eb3: inputs must share one CUDA device", "apa_eb3_pitched": "apa_eb3: inputs must share one CUDA device",
        "apa_eb4": "apa_eb4: inputs must share one CUDA device", "apa_eb4_pitched": "apa_eb4: inputs must share one CUDA device"}
assert all(r3[n] == want[n] for n in names), r3
print("FLAG REACH PASS: without the fixture (HEAD file) all four EB entries refuse on the flag; with it (r3 file) all four pass the flag and stop at the next host check")
PY
