"""ENG9A-F1 GF6 mutants: scripts/eng9a_mutants.py with Build F's sources, mutants mF1 to mF4 and this round's rows."""
# Prior art: mutation testing (DeMillo, Lipton and Sayward, 1978) as the house rules use it; ENG8 and ENG9-A mutant
# runners (this repo). No other prior art known to me.
import hashlib
import json
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SO = "_tensor_cuda.cpython-312-x86_64-linux-gnu.so"
SRC = "/tmp/eng9af1_mut/src/tensor_cuda"
F_SRC = "/tmp/eng9af1_src_F/tensor_cuda"
BUILD = os.path.join(ROOT, "tensor_cuda/build-eng9a-f1/mut")
MODS = os.path.join(ROOT, "tensor_cuda/build-eng9a-f1/mut_modules")
OUT = os.path.join(ROOT, "artifacts/eng9a_f1/mutants")
CPP = "src/autograd.cpp"
BND = "src/bindings.cpp"
INC = ("#include <atomic>\n", "#include <atomic>\n#include <cstdio>\n")
ACC = "  if (running_node && !(edge_active(running_node, this) && in_running_backward(this))) return;\n"
DTOR_B = "  ~RunningBackward() { running_backward = prev; }\n"
ROOT_RN = "    RunningNode root(nullptr);\n"
SITE_210 = "          replay_inputs.push_back(Tensor::make(t.data(), in_running_backward(t.v.get())));\n"
SITE_235 = "          if (in_running_backward(inputs[i].v.get()) && replay_inputs[i].grad().defined()) {\n"
SNAP = "tensor_cuda/tests/test_eng9a_f1_snapshot.py"
STATE = "tensor_cuda/tests/test_eng9a_autograd_state.py"
HOST = SNAP + "::test_host_flag_change_in_a_running_backward_waits_for_the_next_call"
STAND = SNAP + "::test_stand_in_flag_change_in_a_running_backward_waits_for_the_next_call"


def m(id_):
    return f'std::fprintf(stderr, "ENG9AF1_MUTANT_LINE {id_}\\n");'


MUTANTS = {
    "mF1": {"what": "accumulate_grad tests the live requires_grad (round 1's rule)",
            "file": CPP,
            "edits": [(ACC, "  if (running_node) {\n    " + m("mF1") + "\n"
                            "    if (!(edge_active(running_node, this) && requires_grad)) return;\n  }\n")],
            "kill": HOST + "[h_vjp_freeze_single_branch]", "row": "h_vjp_freeze_single_branch"},
    "mF2": {"what": "the running backward's snapshot is cleared, not restored, after a nested backward",
            "file": CPP,
            "edits": [(DTOR_B, "  ~RunningBackward() {\n    if (prev) " + m("mF2") + "\n"
                               "    running_backward = nullptr;\n  }\n")],
            "kill": HOST + "[h_nested_snapshot]", "row": "h_nested_snapshot"},
    "mF3": {"what": "the running node is set to null, not restored, after the nested replay",
            "file": CPP,
            "edits": [(ROOT_RN, "    struct NullAfterNested {\n      bool nested;\n      ~NullAfterNested() {\n"
                                "        if (nested) {\n          " + m("mF3") + "\n"
                                "          running_node = nullptr;\n        }\n      }\n"
                                "    } null_after_nested{running_node != nullptr};\n" + ROOT_RN)],
            "kill": STATE + "::test_gradient_needs_active_edge_and_requires_grad_at_backward"
                            "[checkpoint_input_frozen_then_unfrozen]", "row": "checkpoint_input_frozen_then_unfrozen",
            "also_run": STAND + "[s_mirror_also_used]"},
    "mF4": {"what": "both checkpoint sites read the live requires_grad (round 1's checkpoint closure)",
            "file": BND,
            "edits": [(SITE_210, "          " + m("mF4") + "\n"
                                 "          replay_inputs.push_back(Tensor::make(t.data(), t.requires_grad()));\n"),
                      (SITE_235, "          if (inputs[i].requires_grad() && replay_inputs[i].grad().defined()) {\n")],
            "kill": HOST + "[h_ckpt_freeze_single_branch]", "row": "h_ckpt_freeze_single_branch"},
}


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def build(label):
    p = subprocess.run([sys.executable, "-B", "-P", os.path.join(ROOT, "scripts/eng9a_f1_build.py"), label, SRC,
                        "--build-dir", BUILD, "--receipts", "artifacts/eng9a_f1/mutants/build"], cwd=ROOT,
                       capture_output=True, text=True)
    print(p.stdout[-400:], p.stderr[-400:], flush=True)
    if p.returncode:
        raise SystemExit(f"build {label} exit {p.returncode}")
    d = os.path.join(MODS, label)
    os.makedirs(d, exist_ok=True)
    shutil.copy2(os.path.join(SRC, "tensor_cuda", SO), os.path.join(d, SO))
    return sha(os.path.join(d, SO))


def mutate(text, edits):
    text = text.replace(*INC) if INC[0] in text else text
    for old, new in edits:
        if text.count(old) != 1:
            raise SystemExit(f"edit target not found once: {old!r}")
        text = text.replace(old, new)
    return text


def cmd_build():
    if not os.path.exists(SRC):
        shutil.copytree(F_SRC, SRC, ignore=shutil.ignore_patterns("*.so", "__pycache__"))
    f_text = {f: open(os.path.join(F_SRC, f)).read() for f in (CPP, BND)}
    os.makedirs(OUT, exist_ok=True)
    rec = {"source": SRC, "build_dir": BUILD,
           "F_sha256": {f: hashlib.sha256(t.encode()).hexdigest() for f, t in f_text.items()}, "builds": {}}
    for f, t in f_text.items():
        open(os.path.join(SRC, f), "w").write(t)
    rec["builds"]["control"] = {"module_sha256": build("control")}
    for mid, spec in MUTANTS.items():
        target = os.path.join(SRC, spec["file"])
        for f, t in f_text.items():
            if open(os.path.join(SRC, f)).read() != t:
                open(os.path.join(SRC, f), "w").write(t)
        open(target, "w").write(mutate(f_text[spec["file"]], spec["edits"]))
        with open(os.path.join(OUT, f"{mid}.diff"), "w") as fh:
            fh.write(subprocess.run(["diff", "-u", os.path.join(F_SRC, spec["file"]), target],
                                    capture_output=True, text=True).stdout)
        rec["builds"][mid] = {"what": spec["what"], "file": spec["file"], "source_sha256": sha(target),
                              "module_sha256": build(mid), "diff": f"artifacts/eng9a_f1/mutants/{mid}.diff"}
    for f, t in f_text.items():
        open(os.path.join(SRC, f), "w").write(t)
    restored = build("restored")
    rec["builds"]["restored"] = {"module_sha256": restored,
                                 "source_sha256": {f: sha(os.path.join(SRC, f)) for f in f_text}}
    rec["restored_equals_control"] = restored == rec["builds"]["control"]["module_sha256"]
    rec["restored_sources_equal_F"] = rec["builds"]["restored"]["source_sha256"] == rec["F_sha256"]
    json.dump(rec, open(os.path.join(OUT, "MUTANT_BUILDS.json"), "w"), indent=1)
    print(json.dumps({k: v["module_sha256"][:12] for k, v in rec["builds"].items()}), rec["restored_equals_control"])


def pkg_for(mid):
    pkg = f"/tmp/eng9af1_mut/pkg_{mid}"
    dst = os.path.join(pkg, "tensor_cuda")
    if not os.path.exists(dst):
        shutil.copytree(os.path.join(F_SRC, "tensor_cuda"), dst,
                        ignore=shutil.ignore_patterns("*.so", "__pycache__"))
    shutil.copy2(os.path.join(MODS, mid, SO), os.path.join(dst, SO))
    return pkg


def run_ids(mid, ids, label):
    pkg = pkg_for(mid)
    tree = "/tmp/eng9af1_tree_F"
    rec_dir = f"/tmp/eng9af1_mut/rows_{mid}_{label}"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="99", PYTHONPATH=pkg, PYTHONDONTWRITEBYTECODE="1",
               TMPDIR="/tmp/eng9af1_tmp/mut", ENG9A_ROW_RECORD_DIR=rec_dir, ENG9AF1_ROW_RECORD_DIR=rec_dir)
    os.makedirs("/tmp/eng9af1_tmp/mut", exist_ok=True)
    junit = os.path.join(OUT, f"junit_{mid}_{label}.xml")
    p = subprocess.run([sys.executable, "-B", "-m", "pytest", "-q", "-s", "-p", "no:cacheprovider", "-rfE",
                        "--rootdir=" + tree, f"--basetemp=/tmp/eng9af1_pt/mut_{mid}_{label}", "--junitxml=" + junit,
                        *[os.path.join(tree, i) for i in ids]], cwd=tree, env=env, capture_output=True, text=True,
                       timeout=900)
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    from eng9a_f1_gates import junit_outcomes
    outs = junit_outcomes(junit) if os.path.exists(junit) else {}
    markers_proc = sorted({l.strip() for l in (p.stdout + p.stderr).splitlines() if l.startswith("ENG9AF1_MUTANT_LINE")})
    rows = {}
    if os.path.isdir(rec_dir):
        for n in sorted(os.listdir(rec_dir)):
            r = json.load(open(os.path.join(rec_dir, n)))
            tail = {l.strip() for l in (r.get("stderr_tail") or "").splitlines() if l.startswith("ENG9AF1_MUTANT_LINE")}
            rows[n[:-5]] = {"markers": sorted(set(r["markers"]) | tail), "exit": r["exit"]}
    return {"ids": ids, "exit": p.returncode, "outcomes": outs, "markers_in_pytest_process": markers_proc,
            "row_markers": rows, "module": os.path.join(pkg, "tensor_cuda", SO),
            "module_sha256": sha(os.path.join(pkg, "tensor_cuda", SO)), "tail": p.stdout[-1500:]}


def cmd_kill():
    builds = json.load(open(os.path.join(OUT, "MUTANT_BUILDS.json")))["builds"]
    res = {"mutants": {}}
    for mid, spec in MUTANTS.items():
        kill = run_ids(mid, [spec["kill"]], "kill")
        full = run_ids(mid, [SNAP, STATE], "full")
        outcome = kill["outcomes"].get(spec["kill"])
        marker = f"ENG9AF1_MUTANT_LINE {mid}" in kill["row_markers"].get(spec["row"], {}).get("markers", [])
        row = {"what": spec["what"], "module_sha256": builds[mid]["module_sha256"],
               "module_matches_build": kill["module_sha256"] == builds[mid]["module_sha256"],
               "killing_row": spec["kill"], "killing_row_outcome": outcome, "marker_in_killing_row": marker,
               "killed_by_named_row": outcome == "failed" and marker, "kill_run": kill,
               "full_file_outcomes": full["outcomes"], "full_file_row_markers": full["row_markers"]}
        if spec.get("also_run"):
            also = run_ids(mid, [spec["also_run"]], "also")
            row["also_run_row"] = spec["also_run"]
            row["also_run_outcome"] = also["outcomes"].get(spec["also_run"])
            row["also_run_markers"] = also["row_markers"]
        res["mutants"][mid] = row
        print(mid, "named row", outcome, "marker", marker, "killed", row["killed_by_named_row"],
              "also", row.get("also_run_outcome"), flush=True)
    res["killed_by_named_row"] = sum(r["killed_by_named_row"] for r in res["mutants"].values())
    res["verdict"] = "PASS" if res["killed_by_named_row"] == len(MUTANTS) else "FAIL"
    json.dump(res, open(os.path.join(ROOT, "artifacts/eng9a_f1/GF6_MUTANTS.json"), "w"), indent=1)
    print("GF6", res["verdict"], res["killed_by_named_row"], "of", len(MUTANTS))


if __name__ == "__main__":
    {"build": cmd_build, "kill": cmd_kill}[sys.argv[1]]()
