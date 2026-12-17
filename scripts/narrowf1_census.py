"""NARROW-F1 F0/F3 (copy of scripts/narrowi1_census.py, literals changed): re-run the NARROW S0 census on a tensor_cuda tree and compare it with S0's receipts.

  python3 -B -P scripts/narrowi1_census.py base <tensor_cuda tree> <label>
  python3 -B -P scripts/narrowi1_census.py after <tensor_cuda tree> <label> <base label>

base:  wconv (artifacts/narrowi1/narrowi1_wconv.py, S0's script with three literals changed), then S0's scan, lineage
       and census scripts unchanged; the result is compared row by row with artifacts/narrow_s0/NARROW_CENSUS.json.
after: wconv and S0's scan unchanged on the fixed tree; artifacts/narrowi1/narrowi1_census_after.py classifies it.
Prior art: CERT C INT31-C; GCC -Wconversion; ENG6-F2's scanner and NARROW S0's census (this repo). No prior art known
to me for the driver.
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S0 = os.path.join(ROOT, "artifacts", "narrow_s0")
OUT = os.path.join(ROOT, "artifacts", "narrowf1")
PY = [sys.executable, "-B", "-P"]
ENV = dict(os.environ, TMPDIR="/tmp/narrowf1_tmp", CUDA_VISIBLE_DEVICES="99")


def floors(step):
    nv = shutil.disk_usage("/mnt/ForgeRealm").free
    rt = shutil.disk_usage("/").free
    if nv < 25 * 10 ** 9 or rt < 20 * 10 ** 9:
        with open(os.path.join(OUT, "STOPPED.txt"), "a") as f:
            f.write(f"{step}: /mnt/ForgeRealm free {nv} B, / free {rt} B (floors 25 GB / 20 GB)\n")
        raise SystemExit(f"STOP before {step}: disk floor")
    return nv, rt


def sha(p):
    with open(p, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def run(argv, log):
    with open(log, "ab") as f:
        f.write(("\n$ " + " ".join(argv) + "\n").encode())
        f.flush()
        r = subprocess.run(argv, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, env=ENV, timeout=1750)
    if r.returncode != 0:
        raise SystemExit(f"{argv[3] if len(argv) > 3 else argv} exit {r.returncode}; see {log}")


def eng6_inputs():
    d = "/tmp/narrowf1_census/eng6"
    os.makedirs(d, exist_ok=True)
    out = {}
    for n in ("NARROW_CENSUS_F2.json", "NARROW_CENSUS_F3.json"):
        p = os.path.join(d, n)
        with open(p, "wb") as f:
            subprocess.run(["git", "-C", ROOT, "show", f"eng6:artifacts/eng6/{n}"], stdout=f, check=True, timeout=120)
        out[n] = p
    return out


def main():
    mode, tree, label = sys.argv[1], os.path.abspath(sys.argv[2]), sys.argv[3]
    d = os.path.join(OUT, f"census_{label}")
    wdir = os.path.join(d, "wconv")
    iid = f"/tmp/narrowf1_census/{label}/ii"
    for p in (wdir, iid):
        os.makedirs(p, exist_ok=True)
    log = os.path.join(d, "census.log")
    rec = {"mode": mode, "tree": tree, "label": label, "floors_before_wconv": floors(f"wconv {label}")}
    run(PY + [os.path.join(ROOT, "scripts", "narrowf1_wconv.py"), tree, iid, wdir], log)
    scan = os.path.join(d, "scan.json")
    run(PY + [os.path.join(S0, "narrows0_scan.py"), tree, wdir, scan], log)
    if mode == "base":
        e6 = eng6_inputs()
        lin = os.path.join(d, "LINEAGE.json")
        run(PY + [os.path.join(S0, "narrows0_lineage.py"), ROOT, scan, e6["NARROW_CENSUS_F2.json"],
                  e6["NARROW_CENSUS_F3.json"], lin], log)
        cen = os.path.join(d, "NARROW_CENSUS.json")
        run(PY + [os.path.join(S0, "narrows0_census.py"), ROOT, scan, lin, cen], log)
        mine = json.load(open(cen))
        s0 = json.load(open(os.path.join(S0, "NARROW_CENSUS.json")))
        a = {r["id"]: (r["kind"], r["class"], r.get("defect")) for r in mine["rows"]}
        b = {r["id"]: (r["kind"], r["class"], r.get("defect")) for r in s0["rows"]}
        moved_dr = sorted(k for k in set(a) | set(b)
                          if (a.get(k, (0, 0))[1] == "defect_reachable") != (b.get(k, (0, 0))[1] == "defect_reachable"))
        unclassified = sorted(k for k, v in a.items() if v[1] == "unclassified")
        diff = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
        rows_equal = [{k: r[k] for k in r if k != "basis"} for r in mine["rows"]] == \
                     [{k: r[k] for k in r if k != "basis"} for r in s0["rows"]]
        rec.update({"counts": mine["counts_per_class"], "counts_per_role": mine["counts_per_role"],
                    "s0_counts": s0["counts_per_class"], "rows_differing_from_s0": diff,
                    "defect_reachable_rows_moved": moved_dr, "unclassified_rows": unclassified,
                    "every_row_field_equal_to_s0": rows_equal,
                    "census_sha256": sha(cen), "s0_census_sha256": sha(os.path.join(S0, "NARROW_CENSUS.json")),
                    "scan_sha256": sha(scan), "eng6_inputs": {k: sha(v) for k, v in e6.items()},
                    "verdict": "PASS" if not moved_dr and not unclassified else "STOP"})
    else:
        base_label = sys.argv[4]
        cen = os.path.join(d, "NARROW_CENSUS_AFTER.json")
        run(PY + [os.path.join(ROOT, "scripts", "narrowf1_census_after.py"), ROOT, tree, scan,
                  os.path.join(ROOT, "artifacts", "narrowi1", f"census_{base_label}", "NARROW_CENSUS.json"), cen], log)
        rec.update(json.load(open(cen))["g1"])
        rec["census_sha256"] = sha(cen)
    rec["floors_after"] = floors(f"after {label}")
    with open(os.path.join(d, f"G{'0' if mode == 'base' else '1'}_RESULT.json"), "w") as f:
        json.dump(rec, f, indent=1)
    print(json.dumps({k: v for k, v in rec.items() if k not in ("rows_differing_from_s0",)}, indent=1)[:4000])


if __name__ == "__main__":
    main()
