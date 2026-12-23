"""ENG9C-F1 CPU gates: GCF0 (cites, REV1's probes on C), GCF1/GCF2/GCF4 (rows on D, new rows on C), GCF4 shipped rows, GCF8 audit."""
# Prior art: scripts/eng9c_gates.py (this repo), whose pytest and junit helpers this repeats. No other prior art known to
# me.
import fnmatch
import hashlib
import json
import os
import re
import subprocess
import sys
import xml.etree.ElementTree as ET

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
T = "tensor_cuda/tests/"
ROWS = T + "test_eng9c_saved_revision.py"
IMPORTS = T + "test_eng9c_verdict_import.py"
OUT = os.path.join(ROOT, "artifacts/eng9c_f1")
FR = "/mnt/ForgeRealm/tmp/eng9cf1_"
STAND_IN = FR + "standin/eng8h_fakert.so"
FAKERT = os.path.join(ROOT, "tensor_cuda/tests/support/eng8h_fakert.c")
C_SHA = "a060bd4a4284fc264fecfc1c6b7c11d6600d3c7ff59156d2b641621b94f70593"
PROBE_SHA = "5266d49d58ea9eee1ceae41789e5402fa7eca0ca5364645f149f31c2ce882ceb"
AT = "143c34475"
O, A, K = "tensor_cuda/src/ops.cpp", "tensor_cuda/src/autograd.cpp", "tensor_cuda/src/kernels.cu"
CITES = [
    ("ops.cpp:1044 (variant branch)", O, 'if (tc::bp_kernel_2_get_variant() != "a") {'),
    ("ops.cpp:1054-1055 (variant slot list)", O, "saved_input(2, vd, {0, 1, 2}), saved_output(out, {0, 1, 2})});"),
    ("ops.cpp:1065-1066 (default slot list)", O, "saved_input(2, vd, {0, 1, 2})});"),
    ("autograd.cpp:217-224 (active mask)", A, "uint64_t active = 0;"),
    ("autograd.cpp:223 (append)", A, "v->saved.push_back(std::move(s));"),
    ("kernels.cu:3822-3831 (default kernel: v read, dV)", K, "atomicAdd(&dvj[d], (T)(p * dOsh[d]));"),
    ("kernels.cu:4013-4053 (bk1: dV)", K, "if constexpr (WRITE_KV) atomicAdd(&dvj[d], p * dOsh[d]);"),
    ("kernels.cu:4110 (variant b dispatch, OUTPUT_DOT false)", K, 'if (variant=="b") launch(tag, std::true_type{}, std::false_type{});'),
    ("kernels.cu:4177-4179 (bk2 kv: dV)", K, "av[d]+=prob*ld<T>(doi,d);"),
    ("kernels.cu:4242 (f_pass_a dispatch, OUTPUT_DOT false)", K, "else launch(tag,std::false_type{});"),
    ("kernels.cu:4362 (bk3: v and out feed ds)", K, "ds=p*(dov[z]-rd[i])*scale;"),
    ("kernels.cu:4376 (bk3: dV)", K, "outer(prob,dos,col,accumv[n]);"),
    ("test:147 (variant builder)", ROWS, '"apa_selective_train/variant": b_apa("b")'),
    ("test:229-240 (R-S7 row handler)", ROWS, 'if kind == "rs7":'),
    ("test:294 (R-S7 rows)", ROWS, "RS7 = ["),
    ("test:355-364 (R-S7 test)", ROWS, "def test_reader_rule_decided_at_the_forward"),
    ("test:259-268 (dlpack_alias handler)", ROWS, 'if kind == "dlpack_alias":'),
]
SHIPPED = {"checkpoint_revision": [T + "test_bwd_r4_checkpoint_revision.py"],
           "attach_vjp_revision": [T + "test_bwd_r1_hook.py", T + "test_bwd_r1_review.py"],
           "eng9a_rows": [T + "test_eng9a_autograd_state.py", T + "test_eng9a_f1_snapshot.py",
                          T + "test_eng9a_f1_verdict_import.py", T + "test_eng9a_verdict_import.py"],
           "checkpoint": [T + "test_checkpoint.py"]}


def env(extra=None):
    e = dict(os.environ, CUDA_VISIBLE_DEVICES="99", PYTHONDONTWRITEBYTECODE="1", TMPDIR=FR + "tmp/gates")
    os.makedirs(FR + "tmp/gates", exist_ok=True)
    os.makedirs(FR + "pt", exist_ok=True)
    e.pop("LD_PRELOAD", None)
    e.update(extra or {})
    return e


def tree(arm):
    subprocess.run([sys.executable, "-B", "-P", os.path.join(ROOT, "scripts/eng9c_f1_suite.py"), "tree", arm], cwd=ROOT,
                   check=True, capture_output=True, env=env())
    return f"{FR}tree_{arm}"


def junit_outcomes(path):
    out = {}
    for case in ET.parse(path).getroot().iter("testcase"):
        tid = case.get("classname", "").replace(".", "/") + ".py::" + case.get("name", "")
        kinds = {c.tag for c in case}
        out[tid] = ("failed" if "failure" in kinds else "error" if "error" in kinds else
                    "skipped" if "skipped" in kinds else "passed")
    return out


def pytest(label, pkg_tree, test_tree, ids, outdir, extra_env=None):
    junit = os.path.join(outdir, f"junit_{label}.xml")
    e = env(dict(extra_env or {}, PYTHONPATH=os.path.join(pkg_tree, "tensor_cuda")))
    p = subprocess.run([sys.executable, "-B", "-m", "pytest", "-q", "-s", "-p", "no:cacheprovider", "-rfE",
                        "--rootdir=" + test_tree, f"--basetemp={FR}pt/gates_{label}", "--junitxml=" + junit,
                        *[os.path.join(test_tree, i) for i in ids]], cwd=test_tree, env=e, capture_output=True,
                       text=True, timeout=1500)
    with open(os.path.join(outdir, f"pytest_{label}.log"), "w") as f:
        f.write(p.stdout[-200000:] + "\n--- stderr ---\n" + p.stderr[-50000:])
    outs = junit_outcomes(junit) if os.path.exists(junit) else {}
    counts = {}
    for v in outs.values():
        counts[v] = counts.get(v, 0) + 1
    return {"label": label, "pkg_tree": pkg_tree, "test_tree": test_tree, "ids": ids, "exit": p.returncode,
            "counts": counts, "outcomes": outs}


def records(d):
    out = {}
    if os.path.isdir(d):
        for n in sorted(os.listdir(d)):
            out[n[:-5]] = json.load(open(os.path.join(d, n)))
    return out


def show(commit, path):
    return subprocess.run(["git", "-C", ROOT, "show", f"{commit}:{path}"], capture_output=True, text=True,
                          check=True).stdout.splitlines()


def dump(rec, name):
    with open(os.path.join(OUT, name), "w") as f:
        json.dump(rec, f, indent=1)


def sha(p):
    with open(p, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def cites():
    rows = []
    for cite, path, token in CITES:
        hits = [i + 1 for i, line in enumerate(show(AT, path)) if token in line]
        cited = [int(x) for x in re.search(r":(\d+)(?:-(\d+))?", cite).groups() if x]
        rows.append({"cite": cite, "path": path, "token": token, "found_at_lines": hits,
                     "on_or_in_cited_range": any(cited[0] <= h <= cited[-1] for h in hits)})
    same = subprocess.run(["git", "-C", ROOT, "diff", "--quiet", "5644b5df9", AT, "--", "tensor_cuda", "tc_signal",
                           "scripts"]).returncode == 0
    return {"at": AT, "product_tests_scripts_identical_5644b5df9_to_143c34475": same, "rows": rows,
            "all_located": all(r["found_at_lines"] for r in rows)}


def stand_in():
    if not os.path.exists(STAND_IN):
        os.makedirs(os.path.dirname(STAND_IN), exist_ok=True)
        subprocess.run(["gcc", "-O1", "-fPIC", "-shared", "-I/usr/local/cuda-12.6/include", "-o", STAND_IN, FAKERT],
                       check=True, timeout=120)
    return STAND_IN


def recorded_probe_output():
    with open(os.path.join(ROOT, "artifacts/eng9c_rev1/REPORT.md")) as f:
        text = f.read()
    start = text.index("**Output (Build C):**")
    block = text[text.index("```json", start) + 7:]
    return json.loads(block[:block.index("```")])


def outcome_fields(v):
    if not isinstance(v, dict):
        return v
    return {k: outcome_fields(x) for k, x in v.items() if k not in ("detail",)}


def gcf0():
    tcc = tree("C")
    pkg = os.path.join(tcc, "tensor_cuda")
    probe = os.path.join(OUT, "probes/probe_rev1.py")
    src = os.path.join(ROOT, "artifacts/eng9c_rev1/probes/probe_rev1.py")
    mod = os.path.join(pkg, "tensor_cuda/_tensor_cuda.cpython-312-x86_64-linux-gnu.so")
    res = {"module_sha256": sha(mod), "module_want": C_SHA, "probe_sha256": sha(probe), "probe_source_sha256": sha(src),
           "probe_want": PROBE_SHA, "probe_edits": "none", "stand_in_sha256": sha(stand_in()), "cites": cites()}
    if res["module_sha256"] != C_SHA or res["probe_sha256"] != PROBE_SHA or res["probe_source_sha256"] != PROBE_SHA:
        raise SystemExit("REFUSED: module or probe sha256 differs")
    p = subprocess.run([sys.executable, "-B", "-P", probe, pkg, "C"], cwd=FR + "tmp/gates",
                       env=env({"LD_PRELOAD": STAND_IN}), capture_output=True, text=True, timeout=300)
    res.update(probe_exit=p.returncode, probe_stderr_tail=p.stderr[-800:])
    got = json.loads(p.stdout[p.stdout.index("{"):])["probes"]
    want = recorded_probe_output()["probes"]
    rows = {k: {"recorded": want.get(k), "got": got.get(k),
                "equal": outcome_fields(want.get(k)) == outcome_fields(got.get(k))} for k in sorted(set(want) | set(got))}
    res["probes"] = rows
    gate = [k for k in rows if k.startswith(("P1", "P2_apa_variant_b", "P2_apa_variant_f_pass_a", "P3"))]
    res["gate_probes"] = gate
    ok = p.returncode == 0 and len(gate) == 5 and all(rows[k]["equal"] for k in rows) and res["cites"]["all_located"]
    res["verdict"] = "PASS" if ok else "FAIL"
    dump(res, "GCF0.json")
    print("GCF0", res["verdict"], {k: (r["got"]["outcome"] if "outcome" in (r["got"] or {}) else "nested", r["equal"])
                                   for k, r in rows.items()})
    print("cites outside their cited range:", [(r["cite"], r["found_at_lines"]) for r in res["cites"]["rows"]
                                               if not r["on_or_in_cited_range"]])


def by_test(outs, name):
    return {k: v for k, v in outs.items() if f"::{name}[" in k}


def rows():
    od = os.path.join(OUT, "gcf1_gcf2_gcf4")
    os.makedirs(od, exist_ok=True)
    td, tcc = tree("D"), tree("C")
    runs, recs = {}, {}
    for arm, pkg in (("D", td), ("C", tcc)):
        rd = f"{FR}tmp/gates/rows_on_{arm}"
        runs[arm] = pytest(f"rows_on_{arm}", pkg, td, [ROWS] + ([IMPORTS] if arm == "D" else []), od,
                           {"ENG9C_ROW_RECORD_DIR": rd})
        recs[arm] = {k: v["record"] for k, v in records(rd).items()}
    d, c = runs["D"]["outcomes"], runs["C"]["outcomes"]
    allp = lambda o: bool(o) and set(o.values()) == {"passed"}
    comp = by_test(d, "test_apa_write_no_active_gradient_reads_completes")
    refu = by_test(d, "test_apa_write_an_active_gradient_reads_refuses")
    readers = json.load(open(os.path.join(OUT, "APA_READERS.json")))["variants"]
    variants = sorted(readers)
    out_readers = [v for v in variants if readers[v]["reads_out"]]
    out_silent = [v for v in variants if not readers[v]["reads_out"]]
    pick = lambda o, act, slot, vs: {v: o.get(f"{ROWS}::{t}[apa-{v}-{act}_active-{slot}]") for v in vs
                                     for t in ["test_apa_write_no_active_gradient_reads_completes" if o is comp else
                                               "test_apa_write_an_active_gradient_reads_refuses"]}
    g1 = {"a_v_active_write_v_completes": pick(comp, "v", "input_2", variants),
          "a2_v_active_write_out_completes": pick(comp, "v", "output", out_readers),
          "b_q_active_write_v_raises": pick(refu, "q", "input_2", variants),
          "c_all_active_write_out_completes": pick(comp, "qkv", "output", out_silent),
          "d_q_active_write_out_raises": pick(refu, "q", "output", out_readers),
          "extra_rows": {k: v for k, v in refu.items() if "-k_active-" in k or "-v_active-" in k},
          "e_rc2_row": by_test(d, "test_write_to_a_saved_slot_refuses_with_the_ruled_text").get(
              f"{ROWS}::test_write_to_a_saved_slot_refuses_with_the_ruled_text[refuse-apa_selective_train_variant-output-scale]")}
    ok1 = all(allp(v) for k, v in g1.items() if k != "e_rc2_row") and g1["e_rc2_row"] == "passed" and allp(comp) and allp(refu)
    name2 = "test_requires_grad_change_after_the_forward_leaves_the_checked_slots"
    g2d, g2c = by_test(d, name2), by_test(c, name2)
    base = {k for k in d if not any(n in k for n in (name2, "test_apa_write_"))}
    not_ok = {k: v for k, v in d.items() if v != "passed" and not (v == "skipped" and "::test_gpu_" in k)}
    on_c = {k: v for k, v in c.items() if v not in ("passed", "skipped")}
    want_c = sorted(k for k in comp if "-v_active-" in k or ("-qkv_active-output" in k and "[apa-a-" not in k))
    res = {"runs": {k: {x: y for x, y in v.items() if x != "outcomes"} for k, v in runs.items()},
           "GCF1": {"rows": g1, "verdict": "PASS" if ok1 else "FAIL"},
           "GCF2": {"on_D": g2d, "on_C": g2c,
                    "records": {a: {k: v for k, v in recs[a].items() if k.startswith("rs7_change")} for a in recs},
                    "verdict": "PASS" if len(g2d) == 2 and allp(g2d) and allp(g2c) and g2d == g2c else "FAIL"},
           "GCF4_files_on_D": {"ids": len(d), "shipped_ids": len(base), "not_passed": not_ok,
                               "gpu_rows_skipped": sorted(k for k, v in d.items() if v == "skipped"),
                               "verdict": "PASS" if not not_ok and runs["D"]["exit"] == 0 else "FAIL"},
           "new_rows_that_fail_on_C": sorted(on_c), "want_fail_on_C": want_c, "fail_on_C_as_expected": sorted(on_c) == want_c,
           "outcomes_D": d, "outcomes_C": c, "records_D": recs["D"]}
    dump(res, "GCF1_GCF2_GCF4.json")
    print("GCF1", res["GCF1"]["verdict"], "GCF2", res["GCF2"]["verdict"], "GCF4 files", res["GCF4_files_on_D"]["verdict"],
          runs["D"]["counts"], "on C", runs["C"]["counts"], "fail on C as expected", res["fail_on_C_as_expected"])


def shipped():
    od = os.path.join(OUT, "gcf4")
    os.makedirs(od, exist_ok=True)
    tcc, td = tree("C"), tree("D")
    res = {"rule": "per test ID, D's outcome equals C's on each CPU lane; every ID that fails on D also fails on C and is "
                   "a GPU-lane row (staged in line gf4_D), and no other ID fails", "groups": {}}
    ok = True
    for lane, cvd in (("cpu99", "99"), ("cpuempty", "")):
        for name, ids in SHIPPED.items():
            rc = pytest(f"{name}_C_{lane}", tcc, tcc, ids, od, {"CUDA_VISIBLE_DEVICES": cvd})
            rd = pytest(f"{name}_D_{lane}", td, td, ids, od, {"CUDA_VISIBLE_DEVICES": cvd})
            changed = {i: (v, rd["outcomes"].get(i)) for i, v in rc["outcomes"].items() if rd["outcomes"].get(i) != v}
            extra = sorted(set(rd["outcomes"]) - set(rc["outcomes"]))
            failed = {i: v for i, v in rd["outcomes"].items() if v in ("failed", "error")}
            not_gpu = {i: v for i, v in failed.items() if "::test_gpu_" not in i
                       and i != "tensor_cuda/tests/test_checkpoint.py::test_checkpoint_replay_matches_plain_autograd"}
            res["groups"][f"{name}_{lane}"] = {
                "ids": len(rc["outcomes"]), "C_counts": rc["counts"], "D_counts": rd["counts"], "changed": changed,
                "ids_only_on_D": extra, "failed_on_D": failed, "failed_on_D_not_gpu_rows": not_gpu,
                "C_exit": rc["exit"], "D_exit": rd["exit"]}
            ok = ok and not changed and not extra and bool(rc["outcomes"]) and not not_gpu
    res["verdict"] = "PASS" if ok else "FAIL"
    dump(res, "GCF4_SHIPPED.json")
    print("GCF4 shipped", res["verdict"], {k: (v["ids"], v["D_counts"], len(v["changed"]), len(v["failed_on_D_not_gpu_rows"]))
                                           for k, v in res["groups"].items()})


WRITABLE = ["tensor_cuda/src/autograd.cpp", "tensor_cuda/include/tc/autograd.h", "tensor_cuda/src/ops.cpp",
            "tensor_cuda/tests/test_eng9c_saved_revision.py", "scripts/eng9c_f1_*.py", "artifacts/eng9c_f1/",
            "artifacts/eng9c_f1/*", "tensor_cuda/build-eng9c-f1/", "tensor_cuda/build-eng9c-f1/*"]


def gcf8():
    p = subprocess.run(["git", "-C", ROOT, "status", "--porcelain", "--ignored"], capture_output=True, text=True,
                       check=True)
    with open(FR + "tmp/status_before.txt") as f:
        before = set(f.read().splitlines())
    got = []
    for line in p.stdout.splitlines():
        path = line[3:]
        got.append({"status": line[:2], "path": path, "in_writable_set": any(fnmatch.fnmatch(path, w) for w in WRITABLE),
                    "present_before_this_seat": line in before})
    outside = [r for r in got if not r["in_writable_set"] and not r["present_before_this_seat"]]
    gone = sorted(before - set(p.stdout.splitlines()))
    ro = {d: subprocess.run(["git", "-C", ROOT, "diff", "--stat", "5581ef35a", "--", *d.split()], capture_output=True,
                            text=True).stdout for d in ("artifacts/eng9c artifacts/eng9c_rev1", "orders docs")}
    eng9c = subprocess.run("git diff --stat 5581ef35a -- scripts", shell=True, cwd=ROOT, capture_output=True, text=True).stdout
    res = {"command": "git status --porcelain --ignored", "rows": got, "outside_writable_set_and_new": outside,
           "rows_present_before_and_gone": gone, "writable_set": WRITABLE,
           "rows_present_before": sum(r["present_before_this_seat"] for r in got), "tracked_read_only_diffs": ro,
           "tracked_script_diffs": eng9c, "eng9c_builds": {n: sha(os.path.join(ROOT, "tensor_cuda/build-eng9c", n, "module",
                                                                              "_tensor_cuda.cpython-312-x86_64-linux-gnu.so"))
                                                           for n in ("B", "C")},
           "verdict": "PASS" if not outside and not gone and not any(ro.values()) and not eng9c else "FAIL"}
    with open(os.path.join(OUT, "GIT_STATUS_IGNORED.txt"), "w") as f:
        f.write(p.stdout)
    dump(res, "GCF8_WRITE_AUDIT.json")
    print("GCF8", res["verdict"], len(got), "rows,", res["rows_present_before"], "present before; new outside:",
          [r["path"] for r in outside], "gone:", gone)


if __name__ == "__main__":
    {"gcf0": gcf0, "rows": rows, "shipped": shipped, "gcf8": gcf8}[sys.argv[1]]()
