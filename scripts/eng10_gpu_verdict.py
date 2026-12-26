"""Check sealed ENG10 results after the lead runs the leased lines."""
import base64
from collections import Counter
import os
from pathlib import Path
from statistics import median
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eng10_common as ec
import eng10_gpu_line as lines
import eng10_gpu_rows as wr
import eng10_gpu_step as step
import eng10_suite as suite


class Invalid(ValueError):
    pass


def valid(condition, why):
    if not condition:
        raise Invalid(why)


def check(condition, why):
    if not condition:
        raise AssertionError(why)


# IEEE 754 (2019), NumPy unsigned views (2006). ENG10 per-head bit comparisons.
def unpack(data, dtype, shape):
    import numpy as np
    valid(data["dtype"] == dtype and data["shape"] == list(shape), "dtype or shape")
    bits = np.frombuffer(base64.b64decode(data["bits"], validate=True), dtype="u" + str(wr.WIDTH[dtype]))
    valid(bits.size == int(np.prod(shape)), "element count")
    wr.varied(bits, "receipt " + dtype)
    return bits.reshape(shape)


def differences(a, b):
    import numpy as np
    valid(a.shape == b.shape and a.dtype == b.dtype and a.dtype.kind == "u", "unsigned array mismatch")
    wr.varied(a, "left")
    wr.varied(b, "right")
    return int(np.count_nonzero(a != b))


def a_read(data, c):
    key = c["key"]
    valid(data["bad"] == ([] if key is None else [[0, 0, key]]), "bad norm location")
    valid(data["norm"] == ("NaN" if c["poison"] == "K+Inf" else c["poison"]), "bad norm value")
    bits = unpack(data["output"], "bfloat16", (1, 4, 1, 128)).reshape(4, 128)
    return bits, ((bits & 0x7f80) == 0x7f80).sum(axis=1).tolist()


def row_outcome(bits, counts, clean):
    return dict(nonfinite_per_head=counts, other_head_bit_differences=differences(bits[2:], clean[2:]))


def a_verdict(spec, runs, reference=None):
    mutant = spec.get("mutant")
    cases = wr.a_cases(spec.get("hooks", False), mutant)
    arms = {r["arm"]: r["payload"]["rows"] for r in runs}
    valid(all(set(d) == set(cases) for d in arms.values()), "G2 missing or surplus row")
    b, e = ("BH", "EH") if spec.get("hooks") else ("B", "E")
    if mutant:
        valid(reference is not None, "G2 controls unavailable")
        controls = {r["arm"]: r["payload"]["rows"] for r in reference["runs"]}
        for arm in (b, e):
            arms[arm] = {k: controls[arm][k] for k in cases}
    results, kills, witnesses = {}, [], {}
    required = {"bulk_copy", "bulk_swap", "bulk_stats"} if not mutant else set(wr.A_MUTANTS[mutant])
    for name, c in cases.items():
        pair = {a: a_read(d[name], c) for a, d in arms.items()}
        is_clean = c["key"] is None
        row = results[name] = {}
        if is_clean:
            valid(all(counts == [0] * 4 for _, counts in pair.values()), "non-finite clean control " + name)
            row["clean_bit_differences"] = differences(pair[b][0], pair[e][0])
            check(row["clean_bit_differences"] == 0, "B/E clean " + name)
        else:
            for arm, (bits, counts) in pair.items():
                clean = a_read(arms[arm][c["clean"]], cases[c["clean"]])[0]
                row[arm] = row_outcome(bits, counts, clean)
            check(pair[e][1] == [128, 128, 0, 0], "G2 reader propagation " + name)
            check(row[e]["other_head_bit_differences"] == 0, "G2 non-reader changed " + name)
            if c["poison"] in ("+Inf", "-Inf"):
                head = 0 if c["poison"] == "+Inf" else 1
                if pair[b][1][head] == 0:
                    witnesses.setdefault(c["site"], []).append(dict(row=name, finite_head=head))
                if mutant:
                    valid(pair[b][1][head] == 0, "missing paired finite B witness " + name)
                    check(pair["M"][1][head] == 0, "survived " + name)
                    check(row["M"]["other_head_bit_differences"] == 0, "mutant non-reader " + name)
                    kills.append(dict(row=name, site=c["site"], poison=c["poison"], finite_head=head))
        if "M" in pair and (not mutant or is_clean):
            row["M_vs_E_bit_differences"] = differences(pair[e][0], pair["M"][0])
            check(row["M_vs_E_bit_differences"] == 0, "M/E mismatch " + name)
    valid(required <= witnesses.keys(), "INVALID missing B witness " + str(sorted(required - witnesses.keys())))
    if mutant:
        valid({k["site"] for k in kills} == required, "missing device kill")
    return dict(verdict="KILLED" if mutant else "PASS", cases=len(cases), witnesses=witnesses,
                killing_rows=kills, details=results, unset_M_vs_E="M" in arms and not mutant)


# ENG9-C (2026) and BWD-R4 (2026) version contracts, order-specific refused and no-op controls.
def b_read(arm, name, c, data, mutant):
    import numpy as np
    arrays = wr.b_arrays(c)
    written = set(c["written"])
    expected = written.copy()
    if arm == "B" or mutant in ("mA1", "mA2"):
        expected -= {"codes", "scales"}
    if mutant == "mA3":
        expected = {"codes", "scales"}
    valid(data["before"].keys() == data["after"].keys() == arrays.keys(), "G3 operand coverage")
    valid(all(type(n) is int and n >= 0 for f in ("before", "after") for n in data[f].values()), "revision type")
    valid(data["empty"] == sorted(k for k, a in arrays.items() if not a.size), "empty row metadata")
    expected_nonempty = {k for k, a in arrays.items() if a.size}
    valid(set(data["changed_elements"]) == expected_nonempty, "element count keys")
    valid(all(type(n) is int and 0 <= n <= arrays[k].size for k, n in data["changed_elements"].items()),
          "invalid write count")
    check(data["error"] == (wr.REFUSAL if c["refused"] else None), "G3 wrong refusal " + name)
    check({k for k, n in data["changed_elements"].items() if n} == written, "G3 writes " + name)
    delta = {k: data["after"][k] - n for k, n in data["before"].items()}
    check(delta == {k: int(k in expected) for k in arrays}, "G3 revisions " + arm + " " + name)
    valid(set(data["outputs"]) == set(data["checkpoints"]) == written, "G3 saved slot coverage")
    outs, saved = {}, {}
    for k in written:
        outs[k] = unpack(data["outputs"][k], wr.dtype(k), arrays[k].shape)
        cp = data["checkpoints"][k]
        if k in expected:
            check(cp == {"error": wr.REVISION}, "G3 checkpoint not refused " + name + " " + k)
            saved[k] = wr.REVISION
        else:
            check(set(cp) == {"grad"}, "G3 B checkpoint failed " + name + " " + k)
            grad = unpack(cp["grad"], "float32", (4,))
            want = np.array([.5, -1, 4, 6], np.float32).view(np.uint32)
            check(differences(grad, want) == 0, "G3 checkpoint replay gradient " + name)
            saved[k] = "replayed"
    return dict(delta=delta, checkpoints=saved, refused=c["refused"]), outs


def b_verdict(spec, runs, reference=None):
    mutant = spec.get("mutant")
    cases = wr.b_cases(mutant)
    arms = {r["arm"]: r["payload"]["rows"] for r in runs}
    valid(all(set(d) == set(cases) for d in arms.values()), "G3 missing or surplus row")
    if mutant:
        valid(reference is not None, "G3 controls unavailable")
        controls = {r["arm"]: r["payload"]["rows"] for r in reference["runs"]}
        for arm in ("B", "E"):
            arms[arm] = {k: controls[arm][k] for k in cases}
    kills, details = [], {}
    for name, c in cases.items():
        out, per_arm = {}, {}
        for arm, data in arms.items():
            per_arm[arm], out[arm] = b_read(arm, name, c, data[name], mutant if arm == "M" else None)
        for k in c["written"]:
            for arm in ("B", "M"):
                check(differences(out[arm][k], out["E"][k]) == 0, "G3 payload drift " + name + " " + k)
        if not mutant:
            check(per_arm["M"] == per_arm["E"], "M/E revision or checkpoint mismatch " + name)
        else:
            for key in ("codes", "scales"):
                e, m = [per_arm[a]["delta"][key] for a in ("E", "M")]
                check([e, m] == ([0, 1] if mutant == "mA3" else [1, 0]), "survived " + name + " " + key)
                kills.append(dict(row=name, operand=key, E=e, M=m, assertion="G3(b)" if c["refused"] else "G3(a)"))
        details[name] = per_arm
    return dict(verdict="KILLED" if mutant else "PASS", cases=len(cases), details=details,
                killing_rows=kills, unset_M_vs_E=not mutant)


def suite_check(spec, data, modules):
    arm, group = spec["arm"], spec["group"]
    tree = suite.tree_for(arm, group)
    targets = suite.files(tree, group, True)
    valid(data["lane"] == "gpu" and data["arm"] == arm and data["group"] == group, "G7 lane")
    valid(data["tree"] == str(tree) and data["targets"] == targets and set(targets) <= set(data["collected"]),
          "G7 scope")
    want = [arm, "S"] if suite.bare(group).startswith("signal") else [arm]
    valid(data["modules"] == {k: modules[k] for k in want}, "G7 module")
    valid(data["complete"] and not data["missing"] and not data["duplicate"] and data["pytest_rc"] in (0, 1),
          "incomplete suite part")
    ids = data["ids"]
    valid(set(data["collection_errors"]) <= {suite.SELECTOR} and set(ids.values()) <= suite.ALLOWED,
          "G7 outcomes")
    valid(data["counts"] == dict(Counter(ids.values())) and data["selected"] > 0
          and data["selected"] == sum("::<" not in k for k in ids), "G7 counts")
    valid(all(k.split("::")[0] in targets for k in ids), "G7 foreign ID")
    valid(set(data["zero_tests"]) == set(data["collected"]) - {k.split("::")[0] for k in ids}, "G7 empty list")
    return dict(verdict="COMPLETE", counts=data["counts"], selected=data["selected"])


def suite_pair(parts, expected):
    b, e = (suite.merged(parts[arm]) for arm in ("B", "E"))
    empties = {a: sorted(k for p in parts[a] for k in p["zero_tests"]) for a in parts}
    diff = suite.differences(b, e, expected)
    return dict(verdict="FAIL" if diff["unexpected"] or empties["B"] != empties["E"] else "PASS",
                **diff, zero_tests=empties)


# ENG10 L170 (2026). Interleaved A/A and B/E, medians descriptive only.
def timing_check(spec, result):
    samples = result["preflight"]["quiet_samples"]
    start, end = result["load_start"], result["load_end"]
    valid(1 <= len(samples) <= 31 and (samples[-1]["quiet"] or len(samples) == 31), "G9 quiet gate")
    for point in [*samples, start, end]:
        valid(point["quiet"] == (point["load1"] <= 12 and not point["seats"]), "G9 inconsistent load flag")
    valid(result["quiet"] == (samples[-1]["quiet"] and start["quiet"]), "G9 quiet flag")
    timings = {"B1": [], "B2": [], "E": []}
    for run in result["runs"]:
        value = run["payload"]["rows"]
        valid(value["size"] == spec["size"] and value["repeats"] == 100 and value["warmup"] == 25,
              "G9 shape or repetitions")
        valid(len(value["batch_ns"]) == 9 and all(type(t) is int and t > 0 for t in value["batch_ns"]),
              "G9 timing samples")
        bits = unpack(value["output"], "bfloat16", (1, 16, 1, 128))
        valid(not ((bits & 0x7f80) == 0x7f80).any(), "G9 non-finite output")
        timings[run["label"]].extend(t / value["repeats"] / 1000 for t in value["batch_ns"])
    med = {k: median(v) for k, v in timings.items()}
    med["B"] = median(timings["B1"] + timings["B2"])
    return dict(verdict="REPORT_ONLY", size=spec["size"], median_us=med, quiet=result["quiet"],
                A_A_ratio=med["B2"] / med["B1"], E_over_B=med["E"] / med["B"],
                load_start=start, load_end=end, quiet_samples=samples)


def evaluate(name, spec, result, modules, seal, reference=None):
    try:
        valid(result is not None, "missing RESULT.json")
        valid(result["line"] == name and result["gate"] == spec["gate"] and result["plan_sha256"] == seal,
              "wrong receipt identity")
        valid(result["lease_checked"] is True and result["complete"] is True and not result.get("first_unmet"),
              "incomplete line")
        valid(result["peak_host_bytes"] > 0, "missing peak host bytes")
        want = {a: modules[a] for a in spec["builds"]}
        pre = result["preflight"]
        valid(pre["line"] == name and pre["plan_sha256"] == seal and pre["export_checked"] is True, "preflight")
        valid(result["modules"] == pre["modules"] == want, "wrong module sha256")
        runs = result["runs"]
        valid([(r["label"], r["arm"]) for r in runs] == step.schedule(spec), "arm order or missing worker")
        mutant = spec.get("mutant")
        gate = spec.get("row_gate", spec["gate"])
        for r in runs:
            valid(r["rc"] == 0 and not r.get("first_unmet"), "worker error")
            data = r["payload"]
            if gate != "G7":
                valid(data["gate"] == gate and data["arm"] == r["arm"] and data["mutant"] == mutant,
                      "worker identity")
                valid(data["module_sha256"] == want[r["arm"]], "wrong worker module sha256")
            marks = ["ENG10_MUTANT_LINE " + mutant] * len(data["rows"]) if mutant else []
            valid(r["markers"] == marks, "L41 marker count or identity")
        if gate == "G2":
            return a_verdict(spec, runs, reference)
        if gate == "G3":
            return b_verdict(spec, runs, reference)
        if gate == "G7":
            return suite_check(spec, runs[0]["payload"], modules)
        valid(gate == "G9", "unknown gate")
        return timing_check(spec, result)
    except AssertionError as exc:
        return dict(verdict="FAIL", why=str(exc))
    except (KeyError, TypeError, ValueError, IndexError, OSError) as exc:
        return dict(verdict="INVALID", why=str(exc))


# ENG10-F1. Changed files pass in every repeat, all other IDs keep their ENG10 G7 E outcome.
def round_verdict(prefix, payloads, expected, reference):
    invalid = sorted(set(lines.round_specs(prefix)) - payloads.keys())
    if invalid:
        return dict(verdict="INVALID", why="incomplete " + prefix[:-1].upper() + " lines", lines=invalid)
    pair = suite_pair({a: [payloads[prefix + "g7_" + a + "_terrain_parent"]] for a in ("B", "E")},
                      expected["terrain_parent"])
    repeats = {}
    for part in ("signal2", "signal3", "dlpack"):
        for n in (1, 2):
            name = f"{prefix}E_{part}_r{n}"
            ids = payloads[name]["ids"]
            want = {k: "passed" if k.split("::")[0] in expected["changed_files"] else v
                    for k, v in reference[part].items()}
            repeats[name] = {k: [want.get(k), ids.get(k)] for k in sorted(want.keys() | ids.keys())
                             if want.get(k) != ids.get(k)}
    ok = pair["verdict"] == "PASS" and not any(repeats.values())
    return dict(verdict="PASS" if ok else "FAIL", terrain_parent=pair, repeat_differences=repeats)


def f1_reference():
    return {part: ec.read(ec.ART / "gpu" / ("g7_E_" + part) / "RESULT.json")["runs"][0]["payload"]["ids"]
            for part in ("signal2", "signal3", "dlpack")}


def seal_verdict(target, out):
    if not target.exists():
        ec.write(target, out)
    else:
        previous = ec.read(target)
        valid(all(previous[k] == v for k, v in out.items() if k != "utc"), "existing verdict differs")


def f1_main():
    return round_main(suite.F1)


def f2_main():
    return round_main(suite.F2)


def f3_main():
    return round_main(suite.F3)


def f4_main():
    return round_main(suite.F4)


def round_main(prefix):
    specs, art = lines.round_specs(prefix), suite.art_for(prefix)
    plan = lines.definition(next(iter(specs)))[0]
    hashes = {a: ec.sha(ec.verify(a)) for a in plan["modules"]}
    valid(hashes == plan["modules"], "build drift")
    seal = ec.sha(lines.plan_path(prefix))
    checked, payloads = {}, {}
    for name, line in specs.items():
        path = lines.result_path(name)
        try:
            data = ec.read(path) if path.is_file() else None
            row = evaluate(name, line, data, hashes, seal)
        except (AttributeError, OSError, ValueError) as exc:
            row = dict(verdict="INVALID", why=type(exc).__name__ + " " + str(exc))
        checked[name] = row
        if row["verdict"] == "COMPLETE":
            payloads[name] = data["runs"][0]["payload"]
        print(name, row["verdict"], row.get("why", ""))
    bar = round_verdict(prefix, payloads, ec.read(art / "EXPECTED_CHANGES.json"), f1_reference())
    ok = bar["verdict"] == "PASS"
    out = dict(verdict="PASS" if ok else "INCOMPLETE_OR_RED", utc=ec.now(), plan_sha256=seal, lines=checked, bar=bar)
    target = art / ("GPU_VERDICT.json" if ok else "GPU_CHECK_" + ec.digest([checked, bar])[:16] + ".json")
    seal_verdict(target, out)
    print(out["verdict"], bar["verdict"], os.path.abspath(target))
    return 0 if ok else 1


def main():
    spec = lines.specs()
    plan = lines.definition("g2")[0]
    hashes = {a: ec.sha(ec.verify(a)) for a in plan["modules"]}
    valid(hashes == plan["modules"], "build drift")
    seal = ec.sha(lines.PLAN)
    receipts, checked = {}, {}
    parts = {"B": [], "E": []}
    for name, line in spec.items():
        path = lines.result_path(name)
        control = "g2" if line.get("row_gate") == "G2" else "g3"
        reference = receipts.get(control) if checked.get(control, {}).get("verdict") == "PASS" else None
        try:
            data = receipts[name] = ec.read(path) if path.is_file() else None
            row = evaluate(name, line, data, hashes, seal, reference)
        except (OSError, ValueError) as exc:
            row = dict(verdict="INVALID", why=str(exc))
        if row["verdict"] == "COMPLETE":
            parts[line["arm"]].append(data["runs"][0]["payload"])
        checked[name] = row
        print(name, row["verdict"], row.get("why", ""))
    g7 = dict(verdict="INVALID", why="incomplete G7")
    if all(len(p) == len(suite.PARTS) for p in parts.values()):
        try:
            g7 = suite_pair(parts, ec.read(ec.ART / "EXPECTED_CHANGES.json")["changes"])
        except ValueError as exc:
            g7 = dict(verdict="INVALID", why=str(exc))
    cpu = ec.read(ec.RECHECK / "mC2.json")
    mc = cpu["verdict"] == "KILLED" and cpu["rc"] == 1 and cpu["markers"] == ["ENG10_MUTANT_LINE mC2"] * 2
    allowed = dict(G2="PASS", G3="PASS", G7="COMPLETE", G8="KILLED", G9="REPORT_ONLY")
    ok = mc and g7["verdict"] == "PASS" and all(checked[k]["verdict"] == allowed[s["gate"]] for k, s in spec.items())
    out = dict(verdict="PASS" if ok else "INCOMPLETE_OR_RED", utc=ec.now(), plan_sha256=seal, lines=checked,
               G7=g7, mC2="KILLED" if mc else "INVALID")
    target = ec.ART / "GPU_VERDICT.json"
    if not ok:
        target = ec.ART / ("GPU_CHECK_" + ec.digest(checked)[:16] + ".json")
    seal_verdict(target, out)
    print(out["verdict"], "G7", g7["verdict"], os.path.abspath(target))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit({("f1",): f1_main, ("f2",): f2_main, ("f3",): f3_main, ("f4",): f4_main}.get(tuple(sys.argv[1:]), main)())
