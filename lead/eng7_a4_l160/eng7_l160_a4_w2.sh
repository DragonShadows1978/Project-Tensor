#!/usr/bin/env bash
# L160 W2 step for ENG7-PX A4 (28ec3acba): the host reference from the archive root the build receipt names
# (/tmp/eng7_scratch/a4/L160_28ec3acba45e), compared per D with the seat's W2 host receipt.
set -u
E=/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng7px
cd /tmp/eng7_scratch/a4/L160_28ec3acba45e || exit 2
[ -e /tmp/eng7_scratch/W2_L160.json ] && { echo "W2_L160.json exists"; exit 2; }
export CUDA_VISIBLE_DEVICES= TMPDIR=/tmp/eng7_scratch
timeout 1800 nice -n 19 python3 -B -P artifacts/eng7/r4/a4/a4.py host reference /tmp/eng7_scratch/W2_L160.json; echo "W2 host exit=$? $(date -Is)"
python3 -B -P - "$E/artifacts/eng7/r4/a4/W2_HOST_REFERENCE.json" /tmp/eng7_scratch/W2_L160.json <<'PY'
import json, sys
seat, lead = (json.load(open(p)) for p in sys.argv[1:3])
keys = ("pairs", "q_sha256", "k_sha256", "reference_sha256", "fp64_sha256")
for D in sorted(seat["per_D"], key=int):
    s = {k: seat["per_D"][D].get(k) for k in keys}; l = {k: lead["per_D"].get(D, {}).get(k) for k in keys}
    print("D", D, "equal" if s == l else "DIFFERS", {k: (s[k] == l[k]) for k in keys})
print("host source sha equal:", seat.get("host_source_sha256") == lead.get("host_source_sha256"))
PY
