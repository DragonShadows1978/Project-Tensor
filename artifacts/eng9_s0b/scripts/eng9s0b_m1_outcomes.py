"""Print ENG8-M1 round-2 recorded outcomes for test IDs matching a substring (cpu99, cpuempty, gpu lanes)."""
import json, sys
R = "/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0y/artifacts/eng8m1/r2/suite/"
lanes = {k: json.load(open(R + k + "/outcomes.json"))["outcomes"] for k in ("cpu99_P2", "cpuempty_P2", "gpu_P2")}
for pat in sys.argv[1:]:
    ids = sorted({i for o in lanes.values() for i in o if pat in i})
    print(f"## {pat}: {len(ids)} ids")
    for i in ids:
        print(i, *[lanes[k].get(i, "-") if not isinstance(lanes[k].get(i), dict) else lanes[k][i].get("outcome") for k in lanes])
