"""L191 handmade receipt tests, isolated from lead results."""
import base64
from copy import deepcopy
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eng10_common as ec
import eng10_gpu_line as lines
import eng10_gpu_rows as wr
import eng10_gpu_step as step
import eng10_gpu_verdict as verdict
import eng10_suite as suite


# ENG9-B L191 (2026), mutation testing (1978). ENG10 in-memory positive and adversarial records.
def field(dtype, shape, bad=False):
    import numpy as np
    a = np.arange(1, 1 + int(np.prod(shape)), dtype=np.int32).astype(np.float32).reshape(shape)
    if dtype == "bfloat16":
        a = (a.view(np.uint32) >> 16).astype(np.uint16)
        if bad:
            a[:, :2] = 0x7fc0
    elif dtype == "uint8":
        a = a.astype(np.uint8)
    return dict(shape=list(shape), dtype=dtype, bits=base64.b64encode(a.tobytes()).decode("ascii"))


def a_data(spec, arm):
    mut = spec.get("mutant")
    data = {}
    for name, c in wr.a_cases(spec.get("hooks", False), mut).items():
        kind = c["poison"]
        bad = kind in ("NaN", "K+Inf") or (kind != "clean" and ((arm.startswith("E") or arm == "M")
                                                              and not mut or c["site"] == "SPQ6"))
        data[name] = dict(output=field("bfloat16", (1, 4, 1, 128), bad=bad),
                          bad=[] if c["key"] is None else [[0, 0, c["key"]]], norm="NaN" if kind == "K+Inf" else kind)
    return data


def b_data(spec, arm):
    import numpy as np
    mut = spec.get("mutant")
    data = {}
    for name, c in wr.b_cases(mut).items():
        arrays = wr.b_arrays(c)
        initial = {k: 0 for k in arrays}
        inc = set(c["written"])
        if arm == "B" or mut in ("mA1", "mA2"):
            inc.difference_update(("codes", "scales"))
        if mut == "mA3":
            inc.update(("codes", "scales"))
        saved, outputs = {}, {}
        for k in c["written"]:
            grad = np.array([.5, -1, 4, 6], dtype=np.float32)
            saved[k] = dict(error=wr.REVISION) if k in inc else dict(
                grad=dict(dtype="float32", shape=[4], bits=base64.b64encode(grad.tobytes()).decode("ascii")))
            outputs[k] = field(wr.dtype(k), arrays[k].shape)
        data[name] = dict(before=initial, after={k: int(k in inc) for k in arrays},
                          error=wr.REFUSAL if c["refused"] else None, checkpoints=saved, outputs=outputs,
                          changed_elements={k: int(k in c["written"]) for k, a in arrays.items() if a.size},
                          empty=sorted(k for k, a in arrays.items() if not a.size))
    return data


def suite_data(spec, sha):
    arm, group = spec["arm"], spec["group"]
    tree = suite.tree_for(arm)
    targets = suite.files(tree, group, True)
    modules = {arm: sha[arm]}
    if group.startswith("signal"):
        modules["S"] = sha["S"]
    return dict(arm=arm, group=group, lane="gpu", tree=str(tree), targets=targets, collected=targets, modules=modules,
                complete=True, pytest_rc=0, missing=[], duplicate=[], collection_errors={}, zero_tests=[], selected=len(targets),
                ids={p + "::fixture": "passed" for p in targets}, counts=dict(passed=len(targets)))


def hand(name, spec, sha, seal):
    hashes = {a: sha[a] for a in spec["builds"]}
    pre = dict(line=name, modules=hashes.copy(), export_checked=True, plan_sha256=seal)
    data = dict(line=name, gate=spec["gate"], modules=hashes.copy(), preflight=pre, plan_sha256=seal,
                complete=True, lease_checked=True, peak_host_bytes=12345, runs=[])
    gate, mut = spec.get("row_gate", spec["gate"]), spec.get("mutant")
    for label, arm in step.schedule(spec):
        if gate == "G7":
            payload = suite_data(spec, sha)
        else:
            if gate == "G2":
                cases = a_data(spec, arm)
            elif gate == "G3":
                cases = b_data(spec, arm)
            else:
                quiet = dict(load1=1., seats=[], quiet=True)
                pre.update(quiet_samples=[quiet])
                data.update(quiet=True, load_start=quiet, load_end=quiet)
                cases = dict(size=spec["size"], repeats=100, warmup=25, batch_ns=list(range(3000, 3009)),
                             output=field("bfloat16", (1, 16, 1, 128)))
            payload = dict(module_sha256=hashes[arm], gate=gate, arm=arm, mutant=mut, rows=cases)
        markers = ["ENG10_MUTANT_LINE " + mut] * len(cases) if mut else []
        data["runs"].append(dict(label=label, arm=arm, rc=0, markers=markers, payload=payload))
    return data


def evaluate_all(plan, seal):
    sha = plan["modules"]
    tests, ref = [], {}
    for name, spec in plan["lines"].items():
        gate = spec["gate"]
        data = hand(name, spec, sha, seal)
        if name in ("g2", "g3"):
            ref[name] = data
        control = ref.get("g2" if spec.get("row_gate") == "G2" else "g3")
        def expect(label, record, expected):
            decision = verdict.evaluate(name, spec, record, sha, seal, control)
            actual = decision["verdict"]
            tests.append(dict(line=name, fixture=label, expected=expected, actual=actual, why=decision.get("why")))
        expect("valid", data, {"G8": "KILLED", "G7": "COMPLETE", "G9": "REPORT_ONLY"}.get(gate, "PASS"))
        expect("missing receipt", None, "INVALID")
        bad = deepcopy(data)
        bad["modules"][spec["builds"][0]] = "0" * 64
        expect("wrong module sha256", bad, "INVALID")
        bad = deepcopy(data)
        bad["runs"][0]["markers"] = [] if gate == "G8" else ["ENG10_MUTANT_LINE unexpected"]
        expect("marker mismatch", bad, "INVALID")
        bad = deepcopy(data)
        if gate == "G2":
            cases = wr.a_cases(spec["hooks"])
            key = next(k for k, c in cases.items() if c["poison"] == "+Inf" and c["site"] == "bulk_copy")
            target = bad["runs"][1]["payload"]["rows"][key]
            target["output"] = field("bfloat16", (1, 4, 1, 128))
            expect("finite E reader", bad, "FAIL")
            wrong = deepcopy(data)
            wrong["runs"][1]["payload"]["rows"][key]["output"]["shape"] = [1, 2, 2, 128]
            expect("same length wrong shape", wrong, "INVALID")
            wrong = deepcopy(data)
            wrong["runs"][1]["payload"]["rows"][key]["output"]["dtype"] = "float32"
            expect("wrong dtype", wrong, "INVALID")
            wrong = deepcopy(data)
            wrong["runs"][1]["payload"]["rows"][key]["output"]["bits"] = base64.b64encode(bytes(1024)).decode()
            expect("constant output", wrong, "INVALID")
            wrong = deepcopy(data)
            out = wrong["runs"][1]["payload"]["rows"][key]["output"]
            bits = bytearray(base64.b64decode(out["bits"]))
            bits[-2] ^= 1
            out["bits"] = base64.b64encode(bits).decode()
            expect("one-bit non-reader drift", wrong, "FAIL")
            wrong = deepcopy(data)
            for k, c in cases.items():
                if c["site"] == "bulk_copy" and c["key"] is not None:
                    wrong["runs"][0]["payload"]["rows"][k]["output"] = field("bfloat16", (1, 4, 1, 128), True)
            expect("missing site B witness", wrong, "INVALID")
            if not spec["hooks"]:
                wrong = deepcopy(data)
                wrong["runs"][2]["payload"]["rows"][key]["output"] = field("bfloat16", (1, 4, 1, 128))
                expect("unset mutant drift", wrong, "FAIL")
        elif gate == "G3":
            for label, case, k, value in (("double bump", "session", "k", 2),
                                          ("refused bump", "pitched_refused", "scales", 1),
                                          ("unwritten bump", "compact_tq", "k", 1)):
                wrong = deepcopy(data)
                wrong["runs"][1]["payload"]["rows"][case]["after"][k] = value
                expect(label, wrong, "FAIL")
            bad["runs"][1]["payload"]["rows"]["compact_tq"]["checkpoints"]["codes"]["error"] = "other error"
            expect("wrong revision message", bad, "FAIL")
        elif gate == "G8":
            values = bad["runs"][0]["payload"]["rows"]
            if spec["row_gate"] == "G2":
                key = next(k for k, c in wr.a_cases(mutant=name).items() if c["key"] is not None)
                values[key]["output"] = field("bfloat16", (1, 4, 1, 128), True)
            else:
                values[next(iter(values))]["after"]["scales"] ^= 1
            expect("surviving mutant", bad, "FAIL")
        elif gate == "G7":
            bad["runs"][0]["payload"]["missing"] = ["missing"]
            expect("incomplete suite", bad, "INVALID")
        else:
            bad["runs"][0]["payload"]["rows"]["batch_ns"] = [-1] * 9
            expect("invalid timed batches", bad, "INVALID")
            flagged = deepcopy(data)
            flagged["load_start"] = dict(load1=17., seats=[], quiet=False)
            flagged["quiet"] = False
            expect("noisy sample retained", flagged, "REPORT_ONLY")
    def part(outcome):
        return [dict(complete=True, ids={"fixture": outcome}, zero_tests=[], missing=[], duplicate=[])]
    for outcome, desired in (("passed", "PASS"), ("failed", "FAIL")):
        result = verdict.suite_pair(dict(B=part("passed"), E=part(outcome)), {})
        tests.append(dict(line="G7 pair", fixture=outcome, expected=desired, actual=result["verdict"]))
    return dict(verdict="PASS" if all(t["expected"] == t["actual"] for t in tests) else "FAIL", cases=tests,
                plan_sha256=seal, scope="L191 only, handmade in memory, no GPU result or mutant kill evidence")


if __name__ == "__main__":
    ec.check_cpu()
    result = evaluate_all(ec.read(lines.PLAN), ec.sha(lines.PLAN))
    ec.write(ec.ART / "VERDICT_FIXTURES.json", result)
    print("L191", result["verdict"], len(result["cases"]))
    for t in result["cases"]:
        if t["expected"] != t["actual"]:
            print(t)
    sys.exit(0 if result["verdict"] == "PASS" else 1)
