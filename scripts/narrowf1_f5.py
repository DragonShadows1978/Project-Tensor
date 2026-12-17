"""NARROW-F1 F5: the fixed NARROW-I1 models and rows against their committed versions (bd6367061), on Build F's source.

  python3 -B -P scripts/narrowf1_f5.py <out.json>

T1: REV1B's in-memory mutations (D8d value 0; `if (false)` before D2's S check, same line and split) must make the
fixed model fail and are recorded for the committed one. T2: every D8d input reaches the bytes check. T3: D6a, D8a and
D10a predict "invalid launch" where ceil(M / 16) > 65535. R-F8 and N1: the row counts and the cached rows' bytes.
Prior art: mutation testing (DeMillo, Lipton and Sayward, 1978); no prior art known to me for the receipt.
"""
import importlib.util
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
F_SRC = os.path.join(ROOT, "tensor_cuda/build-narrowf1/F/src_root/tensor_cuda/src/kernels.cu")
OLD = "/tmp/narrowf1_tmp/f5_committed"
T1 = {"D8d_value_0": ("D8d", '/ 8)", bytes);', '/ 8)", 0);'),
      "D2_if_false": ("D2", 'check_int_value("apa_blend_softmax", "S', 'if (false) check_int_value("apa_blend_softmax", "S'),
      "D2_if_false_split": ("D2", '  check_int_value("apa_blend_softmax", "S',
                            '  if (false)\n    check_int_value("apa_blend_softmax", "S')}


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def committed(rel):
    os.makedirs(OLD, exist_ok=True)
    p = os.path.join(OLD, os.path.basename(rel))
    with open(p, "w") as f:
        f.write(subprocess.run(["git", "-C", ROOT, "show", f"bd6367061:{rel}"], capture_output=True, text=True,
                               check=True, timeout=120).stdout)
    return p


def main():
    src = open(F_SRC).read()
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    new_m = load("narrowi1_models_new", os.path.join(ROOT, "scripts/narrowi1_models.py"))
    old_m = load("narrowi1_models_old", committed("scripts/narrowi1_models.py"))
    res = {"source": F_SRC, "t1": {}, "t2": {}, "t3": {}}
    for name, (mid, a, b) in T1.items():
        assert src.count(a) == 1, name
        res["t1"][name] = {"fixed_model_i_pass": new_m.run_model(src.replace(a, b), mid)["i_pass"],
                           "committed_model_i_pass": old_m.run_model(src.replace(a, b), mid)["i_pass"]}
    for tag, m in (("fixed", new_m), ("committed", old_m)):
        rows = m.run_model(src, "D8d")["rows"]
        res["t2"][tag] = [{"bytes": r["value"], "K": r.get("operands", {}).get("K"),
                           "group_size": r.get("operands", {}).get("group_size"),
                           "divisible": (r["operands"]["K"] % r["operands"]["group_size"] == 0) if "operands" in r
                           else None, "reaches_own_check": r.get("reaches_own_check")} for r in rows]
        res["t3"][tag] = {mid: [r["effect_on_B"] for r in m.run_model(src, mid)["rows"]] for mid in ("D6a", "D8a",
                                                                                                    "D10a")}
    for tag, path in (("fixed", os.path.join(ROOT, "scripts/narrowi1_rows.py")),
                      ("committed", committed("scripts/narrowi1_rows.py"))):
        r = load("narrowi1_rows_" + tag, path)
        res.setdefault("rows", {})[tag] = {"count": len(r.ROWS), "device_rows": sorted(k for k in r.ROWS if
                                                                                       "device" in k),
                                           "gsac_bytes": sorted({v["bytes"] for k, v in r.ROWS.items()
                                                                 if k.startswith("D12_gsac")})}
    res["t1_caught"] = all(not v["fixed_model_i_pass"] for v in res["t1"].values())
    res["t1_missed_by_committed"] = [k for k, v in res["t1"].items() if v["committed_model_i_pass"]]
    res["t2_reach"] = all(x["divisible"] and x["reaches_own_check"] for x in res["t2"]["fixed"])
    res["t3_invalid_launch"] = all(e == "invalid launch" for v in res["t3"]["fixed"].values() for e in v)
    res["verdict"] = "PASS" if res["t1_caught"] and res["t2_reach"] and res["t3_invalid_launch"] and \
        res["rows"]["fixed"]["gsac_bytes"] == [3616] and len(res["rows"]["fixed"]["device_rows"]) == 2 else "FAIL"
    json.dump(res, open(sys.argv[1], "w"), indent=1)
    print(json.dumps({k: res[k] for k in ("t1", "t1_caught", "t1_missed_by_committed", "t2_reach",
                                          "t3_invalid_launch", "rows", "verdict")}, indent=1))
    print("t3 committed", res["t3"]["committed"])
    print("t2 committed", res["t2"]["committed"])


if __name__ == "__main__":
    main()
