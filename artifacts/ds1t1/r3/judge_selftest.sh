#!/bin/bash
set -euo pipefail
root=/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1merge
receipts=$root/artifacts/ds1t1/r3
base=/tmp/ds1t1r3_scratch/selftest
mkdir "$base" "$base/real"
cat > "$base/real/test_kinds.py" <<'PY'
def test_eb4_assert():
    assert b"\x00" == b"\x01", "EB4 row bits differ"


def test_append_assert():
    assert b"\x00" == b"\x01", "append codes differ"


def test_flag_refusal():
    raise RuntimeError("apa_sp: experimental entry requires TC_APA_SP=1 (default OFF)")


def test_pass():
    pass
PY
(cd "$base/real" && timeout 120s env -u PYTEST_ADDOPTS CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
    python3 -B -P "$root/scripts/tv1r2_suite.py" --out "$base/real/outcomes.json" --basetemp "$base/real/basetemp" test_kinds.py \
    > "$base/real/pytest.log" 2>&1) || true
python3 -I -B - "$root/artifacts/ds1t1/r3/ds1t1_gpu.py" "$base" <<'PY'
import copy, importlib.util, json, sys
from pathlib import Path
spec = importlib.util.spec_from_file_location("g", sys.argv[1]); g = importlib.util.module_from_spec(spec); spec.loader.exec_module(g)
base = Path(sys.argv[2])
real = json.loads((base / "real/outcomes.json").read_text())
rec = {p["id"].split("::")[1]: {q["phase"]: q for q in real["phases"] if q["id"] == p["id"]} for p in real["phases"]}
def phases(kind_for):
    out = []
    for i in g.IDS:
        for w in ("setup", "call", "teardown"):
            p = copy.deepcopy(rec[kind_for(i)][w]); p["id"] = i; out.append(p)
    return out
mc = [i for i in g.IDS if "test_pitched_matches_compact" in i]
cases = {
    "allpass": (lambda i: "test_pass", 0),
    "eb4kill": (lambda i: "test_eb4_assert" if i.endswith("[distinct-full-chunk]") else "test_pass", 1),
    "appendkill": (lambda i: "test_append_assert" if i.endswith("[distinct-full-chunk]") else "test_pass", 1),
    "flagrefusal": (lambda i: "test_flag_refusal" if i in mc else "test_pass", 1),
}
for case, (kind_for, code) in cases.items():
    for line, s in g.LINES.items():
        d = base / case / f"ds1t1-{line}"; d.mkdir(parents=True)
        r = dict(real, exit=code, collected=list(g.IDS), collection_outcomes=[], engine=str(s["module"]), phases=phases(kind_for))
        (d / "outcomes.json").write_text(json.dumps(r))
print("reasons:", {k: v["call"]["reason"] for k, v in rec.items()})
PY
: > "$receipts/host/JUDGE_SELFTEST.tsv"
for case in allpass eb4kill appendkill flagrefusal; do
    for line in after md1 md2 md3 md4 md5; do
        rc=0
        DS1T1R2_GPU_OUT="$base/$case" timeout 60s python3 -B -P "$root/artifacts/ds1t1/r3/ds1t1_gpu.py" judge "$line" > "$base/$case/judge-$line.log" 2>&1 || rc=$?
        printf '%s\t%s\t%s\n' "$case" "$line" "$rc" >> "$receipts/host/JUDGE_SELFTEST.tsv"
    done
done
cp "$base/real/outcomes.json" "$receipts/host/JUDGE_SELFTEST_REAL_OUTCOMES.json"
cat "$receipts/host/JUDGE_SELFTEST.tsv"
