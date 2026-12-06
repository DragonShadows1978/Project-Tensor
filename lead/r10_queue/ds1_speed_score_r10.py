"""Score the owner's speed bar on the r9 and r10 speed lines with the sealed scorer's score() (worktree read-only)."""
import json
import os
import sys
from pathlib import Path

W = Path("/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1port")
sys.path.insert(0, str(W / "scripts"))
sys.dont_write_bytecode = True
import apa_ds1port_score as sc

out = {sfx: sc.score(W / "artifacts/apa_ds1port_impl/gpu", suffix=sfx) for sfx in ("-r9", "-r10")}
with open(sys.argv[1], "x") as fh:
    json.dump(out, fh, indent=1)
for sfx, cells in out.items():
    for k, c in cells.items():
        if c["status"] == "unscored":
            print(sfx, k, "unscored", len(c["missing"]), "missing")
        else:
            print(sfx, k, c["status"], "SP %.3fx up %.3f | tk8 %.3fx up %.3f" % (c["ratios"][0], c["upper95"][0], c["ratios"][1], c["upper95"][1]),
                  "<=1.10:", c["point_at_most_1p10"])
