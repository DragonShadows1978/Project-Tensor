"""P5: evaluate each conjunct of g4.passed (23c324ee5) on G4_F2.json; re-evaluate with origin errors limited to those off Build B's list."""
import importlib.util, json, sys, copy
spec = importlib.util.spec_from_file_location("g4", "/tmp/tv1rev3_after/scripts/tv1r2_f1_g4.py"); g4 = importlib.util.module_from_spec(spec); spec.loader.exec_module(g4)
r = json.load(open(sys.argv[1])); root = r["root_collection"]
reg = json.load(open("/tmp/tv1rev3_after/artifacts/tv1r2/G4_ROOT_BEFORE_AFTER.json"))
allowed = {n for n, s in reg["before_outcomes"] if s == "failed"}
terms = {"errors==len(failed_ids)": root["errors"] == len(root["failed_ids"]), "moves": bool(r["moves"]), "returned": bool(r["returned"]),
         "root collected": bool(root["collected"]), "root exit in (0,1)": root["exit"] in (0, 1), "no unexpected_errors": not root["unexpected_errors"],
         "no origin_errors": not root["origin_errors"], "origin exit 0": r["origin_collection"]["exit"] == 0,
         "origin none missing": not r["origin_collection"]["missing"], "origin no errors": not r["origin_collection"]["errors"],
         "moves ok": all(m["lab_ast_equal"] and (not m["in_production"] or m["production_allowed"]) for m in r["moves"]),
         "returned ok": all(x["present"] and x["ast_equal"] for x in r["returned"]), "lab exit 0": not r["lab_collection"]["exit"],
         "lab none missing": not r["lab_collection"]["missing"], "no lab ids in root": not root["lab_ids_in_root"], "no moved ids in root": not root["moved_ids_in_root"]}
for k, v in terms.items(): print(f"{k}: {v}")
print("g4.passed(G4_F2):", g4.passed(r))
print("origin_errors on Build B registered failed list:", sorted(set(root["origin_errors"]) & allowed))
r2 = copy.deepcopy(r); r2["root_collection"]["origin_errors"] = sorted(set(root["origin_errors"]) - allowed)
print("g4.passed with origin_errors limited to errors off Build B's list:", g4.passed(r2))
