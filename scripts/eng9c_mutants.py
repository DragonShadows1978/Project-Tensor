"""ENG9-C GC10 mutants: scripts/eng9a_f1_mutants.py with Build C's sources, mutants mC1 to mC8 and this round's rows."""
# Prior art: mutation testing (DeMillo, Lipton and Sayward, 1978) as the house rules use it; ENG8, ENG9-A and ENG9A-F1
# mutant runners (this repo). No other prior art known to me.
import hashlib
import json
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SO = "_tensor_cuda.cpython-312-x86_64-linux-gnu.so"
SRC = "/tmp/eng9c_mut/src/tensor_cuda"
C_SRC = "/tmp/eng9c_src_C/tensor_cuda"
BUILD = os.path.join(ROOT, "tensor_cuda/build-eng9c/mut")
MODS = os.path.join(ROOT, "tensor_cuda/build-eng9c/mut_modules")
OUT = os.path.join(ROOT, "artifacts/eng9c/mutants")
CPP = "src/autograd.cpp"
OPS = "src/ops.cpp"
HDR = "include/tc/autograd.h"
BND = "src/bindings.cpp"
INC = ("#include <atomic>\n", "#include <atomic>\n#include <cstdio>\n")
TEST = "tensor_cuda/tests/test_eng9c_saved_revision.py"
REF = TEST + "::test_write_to_a_saved_slot_refuses_with_the_ruled_text"
CTL = TEST + "::test_reader_rule_decided_at_the_forward"
OTH = TEST + "::test_writes_outside_a_forward_backward_window_complete"
CHECK_CALL = "        check_saved(*node);\n"
CMP = "    const uint64_t now = s.data.revision();\n    if (now != s.revision)\n"
READER = "      if (s.readers & active) {\n"
GRAD_BRANCH = "      if (node->grad.defined()) {\n        check_saved(*node);\n"
MUL_SLOTS = ("    b.v->accumulate_grad(nmul(g, a.data()));\n  }, {saved_input(0, a.data(), {1}), saved_input(1, b.data(), {0})});\n")
EXP_SLOTS = "a.v->accumulate_grad(nmul(g, out)); },\n                         {saved_output(out, {0})});\n"


def m(id_):
    return f'std::fprintf(stderr, "ENG9C_MUTANT_LINE {id_}\\n");'


MUTANTS = {
    "mC1": {"what": "the check skipped in backward_impl",
            "edits": {CPP: [(CHECK_CALL, "        " + m("mC1") + "\n")]},
            "kill": REF + "[refuse-mul-input_1-scale]", "row": "refuse-mul-input_1-scale"},
    "mC2": {"what": "the recorded revision read at the backward instead of the forward",
            "edits": {CPP: [(CMP, "    const uint64_t recorded = s.data.revision();\n    " + m("mC2") + "\n"
                                  "    const uint64_t now = s.data.revision();\n    if (now != recorded)\n")]},
            "kill": REF + "[refuse-mul-input_1-scale]", "row": "refuse-mul-input_1-scale"},
    "mC3": {"what": "mul declares only a",
            "edits": {OPS: [(MUL_SLOTS, "    b.v->accumulate_grad(nmul(g, a.data()));\n  }, (" + m("mC3")[:-1] +
                                        ", SavedSlots{saved_input(0, a.data(), {1})}));\n")]},
            "kill": REF + "[refuse-mul-input_1-scale]", "row": "refuse-mul-input_1-scale"},
    "mC4": {"what": "exp declares no output slot",
            "edits": {OPS: [(EXP_SLOTS, "a.v->accumulate_grad(nmul(g, out)); },\n                         (" +
                                        m("mC4")[:-1] + ", SavedSlots{}));\n")]},
            "kill": REF + "[refuse-exp-output-scale]", "row": "refuse-exp-output-scale"},
    "mC5": {"what": "the compare is > instead of != (now > recorded)",
            "edits": {CPP: [(CMP, "    const uint64_t now = s.data.revision();\n    if (" + m("mC5")[:-1] +
                                  " && now > s.revision)\n")]},
            "kill": None, "row": "refuse-mul-input_1-scale", "equivalent_expected": True},
    "mC6": {"what": "the check runs for a node whose grad is undefined",
            "edits": {CPP: [(GRAD_BRANCH, "      if (!node->grad.defined() && !node->saved.empty()) " + m("mC6") + "\n"
                                          "      check_saved(*node);\n      if (node->grad.defined()) {\n")]},
            "kill": OTH + "[undefined_grad_node]", "row": "undefined_grad_node"},
    "mC7": {"what": "slots recorded regardless of R-S7",
            "edits": {CPP: [(READER, "      if ((s.readers & active) || (" + m("mC7")[:-1] + ", true)) {\n")]},
            "kill": CTL + "[rs7-a_frozen-input_1]", "row": "rs7-a_frozen-input_1"},
    "mC8": {"what": "a view write does not refuse: the input check keyed to the Tensor handle, not the storage",
            "edits": {
                HDR: [("  uint64_t revision = 0;\n\n  std::string label() const;\n",
                       "  uint64_t revision = 0;\n  Variable* owner = nullptr;\n  uint64_t owner_rev = 0;\n\n"
                       "  std::string label() const;\n"),
                      ("  SavedSlots saved;\n", "  SavedSlots saved;\n  uint64_t handle_rev = 0;\n")],
                CPP: [("        s.revision = s.data.revision();\n",
                       "        s.revision = s.data.revision();\n"
                       "        if (s.kind == SavedSlot::Kind::Input) {\n"
                       "          s.owner = parents[s.index].v.get();\n          s.owner_rev = s.owner->handle_rev;\n"
                       "        }\n"),
                      (CMP, "    const uint64_t now = s.data.revision();\n"
                            "    if (s.owner) {\n      " + m("mC8") + "\n"
                            "      if (s.owner->handle_rev == s.owner_rev) continue;\n"
                            "    } else if (now == s.revision) continue;\n    if (true)\n")],
                BND: [("  m.def(\"scale_\", [](Tensor& t, double s) { tc::scale_(t.data(), s); });\n",
                       "  m.def(\"scale_\", [](Tensor& t, double s) { tc::scale_(t.data(), s); ++t.v->handle_rev; });\n"),
                      ("             c.tensor(0).data().mark_modified();\n",
                       "             c.tensor(0).data().mark_modified();\n             ++c.tensor(0).v->handle_rev;\n")]},
            "kill": REF + "[refuse-mul-input_1-scale-detach]", "row": "refuse-mul-input_1-scale-detach",
            "also_run": REF + "[refuse-mul-input_1-scale]"},
}
FILES = (CPP, OPS, HDR, BND)


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def build(label):
    p = subprocess.run([sys.executable, "-B", "-P", os.path.join(ROOT, "scripts/eng9c_build.py"), label, SRC,
                        "--build-dir", BUILD, "--receipts", "artifacts/eng9c/mutants/build"], cwd=ROOT,
                       capture_output=True, text=True)
    print(p.stdout[-400:], p.stderr[-400:], flush=True)
    if p.returncode:
        raise SystemExit(f"build {label} exit {p.returncode}")
    d = os.path.join(MODS, label)
    os.makedirs(d, exist_ok=True)
    shutil.copy2(os.path.join(SRC, "tensor_cuda", SO), os.path.join(d, SO))
    return sha(os.path.join(d, SO))


def mutate(text, edits):
    text = text.replace(*INC) if INC[0] in text and "ENG9C_MUTANT_LINE" in "".join(n for _, n in edits) else text
    for old, new in edits:
        if text.count(old) != 1:
            raise SystemExit(f"edit target not found once: {old!r}")
        text = text.replace(old, new)
    return text


def cmd_build():
    if not os.path.exists(SRC):
        shutil.copytree(C_SRC, SRC, ignore=shutil.ignore_patterns("*.so", "__pycache__"))
    c_text = {f: open(os.path.join(C_SRC, f)).read() for f in FILES}
    os.makedirs(OUT, exist_ok=True)
    only = sys.argv[2:] or list(MUTANTS)
    path = os.path.join(OUT, "MUTANT_BUILDS.json")
    rec = json.load(open(path)) if os.path.exists(path) else {
        "source": SRC, "build_dir": BUILD, "C_sha256": {f: hashlib.sha256(t.encode()).hexdigest() for f, t in c_text.items()},
        "builds": {}}

    def restore():
        for f, t in c_text.items():
            if open(os.path.join(SRC, f)).read() != t:
                open(os.path.join(SRC, f), "w").write(t)

    restore()
    if "control" in only or "control" not in rec["builds"]:
        rec["builds"]["control"] = {"module_sha256": build("control")}
    for mid in only:
        if mid not in MUTANTS:
            continue
        spec = MUTANTS[mid]
        restore()
        diffs = []
        for f, edits in spec["edits"].items():
            target = os.path.join(SRC, f)
            open(target, "w").write(mutate(c_text[f], edits))
            diffs.append(subprocess.run(["diff", "-u", os.path.join(C_SRC, f), target],
                                        capture_output=True, text=True).stdout)
        with open(os.path.join(OUT, f"{mid}.diff"), "w") as fh:
            fh.write("".join(diffs))
        rec["builds"][mid] = {"what": spec["what"], "files": list(spec["edits"]),
                              "source_sha256": {f: sha(os.path.join(SRC, f)) for f in spec["edits"]},
                              "module_sha256": build(mid), "diff": f"artifacts/eng9c/mutants/{mid}.diff"}
        json.dump(rec, open(path, "w"), indent=1)
    restore()
    if "restored" in only or set(MUTANTS) <= set(rec["builds"]):
        restored = build("restored")
        rec["builds"]["restored"] = {"module_sha256": restored,
                                     "source_sha256": {f: sha(os.path.join(SRC, f)) for f in c_text}}
        rec["restored_equals_control"] = restored == rec["builds"]["control"]["module_sha256"]
        rec["restored_sources_equal_C"] = rec["builds"]["restored"]["source_sha256"] == rec["C_sha256"]
    json.dump(rec, open(path, "w"), indent=1)
    print(json.dumps({k: v["module_sha256"][:12] for k, v in rec["builds"].items()}),
          rec.get("restored_equals_control"))


def pkg_for(mid):
    pkg = f"/tmp/eng9c_mut/pkg_{mid}"
    dst = os.path.join(pkg, "tensor_cuda")
    if not os.path.exists(dst):
        shutil.copytree(os.path.join(C_SRC, "tensor_cuda"), dst,
                        ignore=shutil.ignore_patterns("*.so", "__pycache__"))
    shutil.copy2(os.path.join(MODS, mid, SO), os.path.join(dst, SO))
    return pkg


def run_ids(mid, ids, label):
    pkg = pkg_for(mid)
    tree = "/tmp/eng9c_tree_C"
    rec_dir = f"/tmp/eng9c_mut/rows_{mid}_{label}"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="99", PYTHONPATH=pkg, PYTHONDONTWRITEBYTECODE="1",
               TMPDIR="/tmp/eng9c_tmp/mut", ENG9C_ROW_RECORD_DIR=rec_dir)
    os.makedirs("/tmp/eng9c_tmp/mut", exist_ok=True)
    junit = os.path.join(OUT, f"junit_{mid}_{label}.xml")
    p = subprocess.run([sys.executable, "-B", "-m", "pytest", "-q", "-s", "-p", "no:cacheprovider", "-rfE",
                        "--rootdir=" + tree, f"--basetemp=/tmp/eng9c_pt/mut_{mid}_{label}", "--junitxml=" + junit,
                        *[os.path.join(tree, i) for i in ids]], cwd=tree, env=env, capture_output=True, text=True,
                       timeout=900)
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    from eng9c_gpu_step import junit_outcomes
    outs = junit_outcomes(junit) if os.path.exists(junit) else {}
    markers_proc = sorted({l.strip() for l in (p.stdout + p.stderr).splitlines() if l.startswith("ENG9C_MUTANT_LINE")})
    rows = {}
    if os.path.isdir(rec_dir):
        for n in sorted(os.listdir(rec_dir)):
            r = json.load(open(os.path.join(rec_dir, n)))
            tail = {l.strip() for l in (r.get("stderr_tail") or "").splitlines() if l.startswith("ENG9C_MUTANT_LINE")}
            rows[n[:-5]] = {"markers": sorted(set(r["markers"]) | tail), "exit": r["exit"]}
    return {"ids": ids, "exit": p.returncode, "outcomes": outs, "markers_in_pytest_process": markers_proc,
            "row_markers": rows, "module": os.path.join(pkg, "tensor_cuda", SO),
            "module_sha256": sha(os.path.join(pkg, "tensor_cuda", SO)), "tail": p.stdout[-1500:]}


def cmd_kill():
    builds = json.load(open(os.path.join(OUT, "MUTANT_BUILDS.json")))["builds"]
    res = {"mutants": {}}
    for mid, spec in MUTANTS.items():
        full = run_ids(mid, [TEST], "full")
        row = {"what": spec["what"], "module_sha256": builds[mid]["module_sha256"],
               "full_file_outcomes": full["outcomes"], "full_file_row_markers": full["row_markers"],
               "full_file_failed": sorted(k for k, v in full["outcomes"].items() if v != "passed" and v != "skipped")}
        if spec["kill"]:
            kill = run_ids(mid, [spec["kill"]], "kill")
            outcome = kill["outcomes"].get(spec["kill"])
            marker = f"ENG9C_MUTANT_LINE {mid}" in kill["row_markers"].get(spec["row"], {}).get("markers", [])
            row.update(module_matches_build=kill["module_sha256"] == builds[mid]["module_sha256"],
                       killing_row=spec["kill"], killing_row_outcome=outcome, marker_in_killing_row=marker,
                       killed_by_named_row=outcome == "failed" and marker, kill_run=kill)
        else:
            marker = f"ENG9C_MUTANT_LINE {mid}" in full["row_markers"].get(spec["row"], {}).get("markers", [])
            row.update(module_matches_build=full["module_sha256"] == builds[mid]["module_sha256"], killing_row=None,
                       marker_in_row=marker, marker_row=spec["row"],
                       survived_full_file=not row["full_file_failed"], killed_by_named_row=False,
                       equivalent=True)
        if spec.get("also_run"):
            also = run_ids(mid, [spec["also_run"]], "also")
            row["also_run_row"] = spec["also_run"]
            row["also_run_outcome"] = also["outcomes"].get(spec["also_run"])
            row["also_run_markers"] = also["row_markers"]
        res["mutants"][mid] = row
        print(mid, "named row", row.get("killing_row_outcome"), "marker", row.get("marker_in_killing_row",
              row.get("marker_in_row")), "killed", row["killed_by_named_row"], "full failed",
              len(row["full_file_failed"]), "also", row.get("also_run_outcome"), flush=True)
    killable = [m for m, s in MUTANTS.items() if s["kill"]]
    res["killed_by_named_row"] = sum(res["mutants"][m]["killed_by_named_row"] for m in killable)
    res["killable"] = killable
    res["equivalent"] = [m for m, s in MUTANTS.items() if not s["kill"]]
    res["verdict"] = "PASS" if res["killed_by_named_row"] == len(killable) and all(
        res["mutants"][m].get("survived_full_file") and res["mutants"][m].get("marker_in_row")
        for m in res["equivalent"]) else "FAIL"
    json.dump(res, open(os.path.join(ROOT, "artifacts/eng9c/GC10_MUTANTS.json"), "w"), indent=1)
    print("GC10", res["verdict"], res["killed_by_named_row"], "of", len(killable), "killable; equivalent",
          res["equivalent"])


if __name__ == "__main__":
    {"build": cmd_build, "kill": cmd_kill}[sys.argv[1]]()
