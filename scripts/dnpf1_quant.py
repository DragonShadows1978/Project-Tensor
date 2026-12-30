"""Check inverse CDF results and cache misses on both backends."""
# Python unittest.mock (2012) recording double, CARRY-I1 (2026) isolated sources.
# Local bit grid and named kill. Unverified — lead to check.
import builtins
from contextlib import redirect_stderr
import importlib.util
import io
import json
import os
from pathlib import Path
import struct
import sys
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dnpf1_build import ART, PRODUCT, TMP, check, save, sha
from dnpf1_mutate import cpu


def load(root):
    path = root / PRODUCT[-1]
    spec = importlib.util.spec_from_file_location("quant", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def bits(x):
    return struct.pack("<d", x).hex()


def main():
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "99"
    roots = {a:Path(check(a)["source"]) for a in "BE"}
    sys.path.insert(0, str(roots["E"] / "tensor_cuda"))
    from scipy.stats import norm
    import scipy
    original = builtins.__import__
    literals = json.loads((ART / "P0_CENSUS.json").read_text())["percentiles_and_candidate_literals"]
    near = [.5 + i/10000 for i in range(-5,6)]
    grid = sorted(set(np.linspace(0, 1, 2001).tolist() + [1e-12, 1-1e-12] + near +
                      literals + [1.-x for x in literals]))
    rows = {}
    for mode in ["scipy", "fallback"]:
        baseline, edited = (load(roots[a]) for a in "BE")
        record = Mock(wraps=edited._norm_ppf.__wrapped__)
        double = edited._memoize_ppf(record)
        blocked = []
        def guard(name, *args, **kwargs):
            if name.split(".")[0] == "scipy":
                blocked.append(name)
                raise ImportError("Q1 fallback")
            return original(name, *args, **kwargs)
        bad = []
        with patch("builtins.__import__", guard if mode=="fallback" else original), patch.object(norm, "ppf", wraps=norm.ppf) as calls:
            for p in grid:
                ref = bits(baseline._norm_ppf(p))
                values = [bits(f(p)) for f in (edited._norm_ppf, double, double, edited._norm_ppf)]
                if values != [ref] * 4:
                    bad.append([p, ref, values])
        seen = [c.args[0] for c in record.call_args_list]
        ok = seen == grid and not bad and (calls.call_count, len(blocked)) == (
            (3*(len(grid)-2),0) if mode=="scipy" else (0,3*(len(grid)-2)))
        rows[mode] = dict(mismatches=bad, computations=len(seen), once_each=seen==grid,
                          scipy_calls=calls.call_count, blocked=len(blocked), passed=ok)
    ok = all(row["passed"] for row in rows.values())
    save(ART / "Q1.json", dict(scipy=scipy.__version__, grid=grid, distinct=len(grid), rows=rows,
                               verdict="PASS" if ok else "RED"))
    print(len(grid), rows if ok else "RED")
    if not ok:
        raise SystemExit(1)
    cpu()
    mutant = load(TMP / "mQ1_key")
    marker = io.StringIO()
    baseline = load(roots["B"])
    with redirect_stderr(marker):
        got = [(p, bits(baseline._norm_ppf(p)), bits(mutant._norm_ppf(p))) for p in near]
    hits = marker.getvalue().splitlines()
    collisions = [(x,y) for x,a,b in got for y,c,d in got if x<y and round(x,3)==round(y,3)
                  and abs(y-x-1e-4)<1e-15 and a!=c and b==d]
    killed = bool(collisions) and any(a!=b for _,a,b in got) and hits == ["DNPF1_MUTANT_LINE mQ1"]*len(near)
    save(ART / "mQ1.json", dict(rows=got, collisions=collisions, markers=hits, verdict="KILLED" if killed else "RED"))
    print("mQ1 killed",killed)
    return int(not killed)


if __name__ == "__main__":
    raise SystemExit(main())
