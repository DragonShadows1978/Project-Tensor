"""Check one line, all lead results, or isolated L191 verdict fixtures."""
# Project-Tensor ENG9-M1 (2026), scripts/eng9m1_gpu_verdict.py:17-25,143-223.
# Mutation testing (1978), unverified — lead to check. CARRY-I1 checks coverage and named kills.
from collections import Counter
import copy
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from carry_i1_build import ART, save
from carry_i1_gpu_line import MANIFEST, REGISTRATION, module_pins
from carry_i1_gpu_rows import BACKEND, CHUNK, RULES, SPLITS, require, route
from carry_i1_suite import MARKER, comparisons, read


def expected_counts(c):
    n, h = c["n"], c["H"]
    masks = sum(h*l*s for l, s in c["calls"].values())
    out = sum(h*l*c["VD"] for l, _ in c["calls"].values())
    bits = sum(h*(l*s-l*(l-1)//2) for l, s in c["calls"].values())
    raw = masks + 2*out
    px = masks + out if c["kind"] == "px1" else 0
    return dict(K5_B_E=raw+px, K5_raw=raw, silent_M_E=4*raw+px, oracle_bits=2*bits,
                split_B=2*n*h, split_C=2*n*h, hook_bulk=4*n*h, short_A=2*n*h if n <= 2048 else 0)


def mask_names(c, fault):
    sets = dict(B=["A", "raw"], E=["A", "B", "C", "raw"], H=["row", "partition"], M=["A", "B", "C", "raw"])
    if fault:
        sets["active"] = ["B" if fault == "mB1" else "C"]
    if c["kind"] == "px1":
        for keys in sets.values():
            keys.append("px1")
    return {f"{b}_{a}_{s}": s for b, arms in sets.items() for a in arms for s in SPLITS}


def launches(spec):
    if spec["kind"] == "suite":
        return ["B", "E"]
    names = []
    for start in range(0, len(spec["cases"]), 16):
        seq = ["B", "E", "H", "M"] if start == 0 else ["M", "H", "E", "B"]
        if spec["mutant"]:
            seq.append("active")
        names.extend(f"{start:02d}_{x}" for x in seq)
    return names


def check_fault(c, expected, data):
    key = "last" if expected == "mC2" else "first"
    require(data["id"] == expected and data["killed"] is True and data["split"] == key, "kill identity")
    require(data["p"] == c["n"]-1 and data["arm"] == ("B" if expected == "mB1" else "C"), "kill target")
    if expected == "mC4":
        require(data["e_min"] >= .5 > data["mutant_max"], "softmax mass")
        return
    changed = data["differences"][key]
    require(changed["row"] == 0 and changed["key"] == (c["n"]-CHUNK if expected == "mC2" else 2048), "kill key")
    require(changed["left"] != changed["right"], "no mask difference")
    if expected == "mC2":
        require(data["differences"]["first"] is None, "mC2 first control")
    if expected == "mC3":
        require(c["order"] == "seq", "mC3 sequential shape")
    if expected == "mB1":
        require(data["differences"]["last"]["key"] == 2048, "mB1 chunk")


def check_row(c, fault, row):
    require(row["case"] == c and row["checks"] == expected_counts(c), "case or comparison coverage")
    names = mask_names(c, fault)
    require(set(row["populations"]) == set(names), "mask coverage")
    for key, split in names.items():
        rows, lo, hi, total = row["populations"][key]
        l, s = c["calls"][split]
        require(rows == c["H"]*l and 0 < lo <= hi < s and lo*rows <= total <= hi*rows, f"invalid mask {key}")
    masks = {k[2:]+"_mask" for k in names if k.startswith("E_")}
    require(set(row["masks"]) == masks and len(row["prefix_sha256"]) == 4, "missing masks or packed inputs")
    require(len(row["input_sha256"]) == 3+int(c["sinks"]), "input coverage")
    for value in [*row["masks"].values(), *row["input_sha256"], *row["prefix_sha256"]]:
        require(len(value) == 64 and int(value, 16) >= 0, "operand digest")
    routes = {a+"_"+s: route(c, s, rule, row["delta"]) for a, rule in RULES.items() for s in SPLITS}
    require(row["routes"] == routes and row["delta"] > 0, "route records")
    q = dict(storage="packed", backend=BACKEND, source="default", fallback_reason=None, bulk_bits=4)
    require(row["quant"] == {s: q for s in SPLITS}, "quantize record")
    if c["kind"] == "px1":
        diff = dict(row=0, key=2048, left=1, right=0)
        require(row["split_A"] == {"first": diff, "last": diff}, "public PX1")
        require(set(row["raw_px1"]) == {"B", "E", "H", "M"}, "raw PX1 controls")
        require(all(x[0] > x[1] > 0 and x[2] > 0 for x in row["raw_px1"].values()), "raw PX1 signal")
        require(row["invalid_native"] == ["", "split", "ROW", " partition"], "invalid carry")
    if c["kind"] == "mass":
        require(row["mass_minimum"] >= .5, "mass baseline")
    if fault:
        check_fault(c, fault, row["fault"])


def check_suite(spec, result):
    reg = read(REGISTRATION)
    a, b = (dict(result["runs"][arm]["outcomes"]) for arm in ("B", "E"))
    for arm in ("B", "E"):
        run = result["runs"][arm]
        files = spec["files"][arm]
        require(run["module_sha256"] == spec["module_sha256"][arm], "loaded suite module")
        require(run["complete"] and run["pytest_exit"] in (0, 1) and not run["missing"], "suite incomplete")
        require(run["args"][-len(files):] == files and run["outcomes"], "suite files")
        require(run["counts"] == dict(Counter(run["outcomes"].values())), "suite counts")
        require(all(test.split("::")[0] in files for test in run["outcomes"]), "suite outside scope")
        require(not any(test.endswith("::<collection error>") for test in run["outcomes"]), "collection error")
    additions = bool(set(reg["new_files"]) & set(spec["files"]["E"]))
    require(all(b.get(t) == "passed" for t in spec.get("required_pass", [])), "dense refusal rows")
    initial = comparisons(a, b, additions, reg)
    require(initial == result["initial"], "initial comparison")
    for test, attempts in result["reruns"].items():
        require(test in initial["differences"] and test.split("::")[0] in reg["L124"]["eligible_files"],
                "unregistered retry")
        require(1 <= len(attempts) <= 3, "retry count")
        for pair in attempts:
            if set(pair["B"]) == {test} and pair["B"] == pair["E"]:
                b[test] = a[test]
                break
    computed = comparisons(a, b, additions, reg)
    require(computed["pass"] and computed == result["comparison"], "K7 outcomes")


def verify(name, spec, result):
    try:
        require(result is not None, "missing receipt")
        require(result["line"] == name and result["kind"] == spec["kind"], "wrong line")
        require(result["verdict"] == "PASS" and not result.get("error"), "step failure")
        require(result["module_sha256"] == module_pins(spec) == spec["module_sha256"], "wrong module SHA-256")
        require(result["peak_host_bytes"] > 0, "missing peak")
        expected = launches(spec)
        children = result["children"]
        require([ch["label"] for ch in children[:len(expected)]] == expected, "missing launches")
        if spec["kind"] != "suite":
            require(len(children) == len(expected), "unexpected worker")
        for child in children:
            active = child["label"].endswith("_active")
            arm = "M" if active else child["label"].split("_")[-1]
            require(child["arm"] == arm and child["exit"] == 0, "failed child")
            require(child["module_sha256"] == spec["module_sha256"][arm], "wrong child SHA-256")
            if active:
                require(set(child["markers"]) == {MARKER + spec["mutant"]}, "missing marker")
            else:
                require(child["markers"] == [], "silent control emitted marker")
        if spec["kind"] == "suite":
            check_suite(spec, result)
        else:
            require(len(result["rows"]) == len(spec["cases"]) > 0, "incomplete matrix")
            for c, row in zip(spec["cases"], result["rows"], strict=True):
                check_row(c, spec["mutant"], row)
    except (AssertionError, KeyError, TypeError, ValueError, IndexError, OSError) as exc:
        return dict(verdict="RED", reason=str(exc))
    return dict(verdict="PASS")


def live(name, spec):
    folder = ART / "gpu" / name
    p = folder / "RESULT.json"
    try:
        verdict = verify(name, spec, read(p) if p.exists() else None)
        if verdict["verdict"] == "PASS":
            runs = sorted(folder.glob("LINE_RUN_*.json"))
            if not runs:
                raise ValueError("missing forge receipt")
            record = read(runs[-1])
            require(record["forge_exit"] == 0 and record["argv"] == spec["argv"] and record["result_present"],
                    "forge exit, argv or missing result")
            require(record["module_sha256"] == spec["module_sha256"], "launcher pins")
        return verdict
    except (ValueError, AssertionError, OSError, KeyError, TypeError) as exc:
        return dict(verdict="RED", reason=str(exc))


def fixture_row(c, fault):
    names = mask_names(c, fault)
    q = dict(storage="packed", backend=BACKEND, source="default", fallback_reason=None, bulk_bits=4)
    r = dict(case=c, checks=expected_counts(c), delta=6.0,
             populations={k: [c["H"]*c["calls"][s][0], 1, 1, c["H"]*c["calls"][s][0]] for k, s in names.items()},
             masks={k[2:]+"_mask": "1"*64 for k in names if k.startswith("E_")},
             prefix_sha256=["2"*64]*4, input_sha256=["3"*64]*(3+int(c["sinks"])),
             routes={a+"_"+s: route(c, s, rule, 6.0) for a, rule in RULES.items() for s in SPLITS},
             quant={s: q for s in SPLITS})
    diff = dict(row=0, key=2048, left=1, right=0)
    if c["kind"] == "px1":
        r.update(raw_px1={b: [2., 1., 1.] for b in "BEHM"}, split_A=dict(first=diff, last=diff),
                 invalid_native=["", "split", "ROW", " partition"])
    if c["kind"] == "mass":
        r["mass_minimum"] = .75
    if fault:
        last = dict(row=0, key=c["n"]-CHUNK, left=0, right=1) if fault == "mC2" else diff
        r["fault"] = dict(id=fault, arm="B" if fault == "mB1" else "C", split="last" if fault == "mC2" else "first",
                          p=c["n"]-1, differences=dict(first=None if fault == "mC2" else diff, last=last),
                          e_min=.75, mutant_max=.25, killed=True)
    return r


def fixture(name, spec):
    pins = spec["module_sha256"]
    r = dict(line=name, kind=spec["kind"], module_sha256=pins.copy(), peak_host_bytes=1024, verdict="PASS",
             children=[])
    for label in launches(spec):
        active = label.endswith("_active")
        arm = "M" if active else label.split("_")[-1]
        r["children"].append(dict(label=label, arm=arm, exit=0, module_sha256=pins[arm],
                                  markers=[MARKER+spec["mutant"]] if active else []))
    if spec["kind"] == "suite":
        reg = read(REGISTRATION)
        a = {f+"::fixture": "passed" for f in spec["files"]["B"]}
        b = a.copy()
        additions = bool(set(reg["new_files"]) & set(spec["files"]["E"]))
        if additions:
            b.update({t: "passed" for t in reg["only_new_ids"]})
        r["runs"] = {arm: dict(outcomes=outcomes, args=spec["files"][arm], complete=True, missing=[],
                               pytest_exit=0, counts={"passed": len(outcomes)}, module_sha256=pins[arm])
                     for arm, outcomes in (("B", a), ("E", b))}
        r["initial"] = r["comparison"] = comparisons(a, b, additions, reg)
        r["reruns"] = {}
    else:
        r["rows"] = [fixture_row(c, spec["mutant"]) for c in spec["cases"]]
    return r


def fixtures(lines):
    records = {}
    for name, spec in lines.items():
        good = fixture(name, spec)
        fail = copy.deepcopy(good)
        if spec["kind"] == "suite":
            ids = fail["runs"]["E"]["outcomes"]
            ids[next(iter(ids))] = "failed"
            fail["runs"]["E"]["counts"] = dict(Counter(ids.values()))
        elif spec["kind"] == "mutant":
            fail["children"][-1]["markers"] = []
        else:
            fail["rows"][0]["checks"]["split_C"] = 0
        wrong = copy.deepcopy(good)
        wrong["module_sha256"]["E"] = "0"*64
        shapes = [("pass", good), ("fail", fail), ("missing", None), ("wrong_sha256", wrong)]
        if spec.get("required_pass"):
            dense = copy.deepcopy(good)
            dense["runs"]["E"]["outcomes"].update(dict.fromkeys(spec["required_pass"], "failed"))
            dense["runs"]["E"]["counts"] = dict(Counter(dense["runs"]["E"]["outcomes"].values()))
            shapes.append(("f1_dense_rows_failed", dense))
        checks = {k: verify(name, spec, value) for k, value in shapes}
        records[name] = dict(checks=checks, accepted_fixture=good,
                             expected=all((x["verdict"] == "PASS") == (key == "pass") for key, x in checks.items()))
    ok = all(row["expected"] for row in records.values()) and bool(records)
    save(ART / "VERDICT_FIXTURES.json", dict(handmade=True, device_evidence=False, lines=records,
                                            verdict="PASS" if ok else "RED"))
    print(ART / "VERDICT_FIXTURES.json", len(records), ok)
    return int(not ok)


def main(action, *args):
    lines = read(MANIFEST)["lines"]
    if action == "fixtures":
        return fixtures(lines)
    if action not in ("check", "all"):
        raise ValueError(action)
    names = lines if action == "all" else [args[0]]
    verdicts = {name: live(name, lines[name]) for name in names}
    ok = bool(verdicts) and all(v["verdict"] == "PASS" for v in verdicts.values())
    if action == "all":
        save(ART / "GPU_VERDICT.json", dict(lines=verdicts, verdict="PASS" if ok else "RED"))
    print(json.dumps(verdicts))
    return int(not ok)


if __name__ == "__main__":
    raise SystemExit(main(*sys.argv[1:]))
