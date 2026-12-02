#!/usr/bin/env bash
# Lead L160 for ENG7-PX A4 on commit 28ec3acba: the seat's documented route (the archive arm built from git archive of
# the commit, its 49 P source hashes and G1 test hash checked before compiling; G1 and G4 CPU on that arm; W2's host
# reference from the archive root), after checking that the gate scripts in the worktree equal the commit's bytes.
set -u
C=28ec3acba
E=/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng7px
cd "$E" || exit 2
git diff --quiet "$C" -- artifacts/eng7/r4/a4 scripts || { echo "gate scripts differ from $C"; exit 3; }
[ -z "$(git ls-files --others --exclude-standard -- 'artifacts/eng7/r4/a4/*.py' scripts)" ] || { echo "untracked gate scripts"; exit 3; }
REV=$(git rev-parse "$C"); R12=${REV:0:12}
echo "start $(date -Is) rev $REV MemAvailable $(grep MemAvailable /proc/meminfo)"
export CUDA_VISIBLE_DEVICES= TMPDIR=/tmp/eng7_scratch
timeout 3600 nice -n 19 python3 -B -P artifacts/eng7/r4/a4/build_a4.py L160 "$C"; echo "build exit=$? $(date -Is)"
timeout 1800 nice -n 19 python3 -B -P artifacts/eng7/r4/a4/a4.py cpu "L160_$R12" G1; echo "G1 exit=$? $(date -Is)"
timeout 1800 nice -n 19 python3 -B -P artifacts/eng7/r4/a4/a4.py cpu "L160_$R12" G4; echo "G4 exit=$? $(date -Is)"
cd "/tmp/eng7_scratch/L160_$R12" || exit 2
timeout 1800 nice -n 19 python3 -B -P artifacts/eng7/r4/a4/a4.py host reference /tmp/eng7_scratch/W2_L160.json; echo "W2 host exit=$? $(date -Is)"
python3 -B -P - "$E/artifacts/eng7/r4/a4/W2_HOST_REFERENCE.json" /tmp/eng7_scratch/W2_L160.json <<'PY'
import json, sys
seat, lead = (json.load(open(p)) for p in sys.argv[1:3])
def rows(d):
    out = {}
    def walk(x, path=""):
        if isinstance(x, dict):
            if any(k.endswith("sha256") for k in x):
                out[path] = {k: v for k, v in x.items() if k in ("q_sha256", "k_sha256", "reference_sha256", "fp64_sha256")}
            for k, v in x.items(): walk(v, path + "/" + str(k))
        elif isinstance(x, list):
            for i, v in enumerate(x): walk(v, path + f"[{i}]")
    walk(d); return {k: v for k, v in out.items() if v}
s, l = rows(seat), rows(lead)
print("W2 hash rows seat", len(s), "lead", len(l), "equal", s == l)
for k in sorted(s):
    if s.get(k) != l.get(k): print("  differs", k, s.get(k), l.get(k))
PY
echo "done $(date -Is)"
