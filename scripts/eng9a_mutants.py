"""ENG9-A GA7 mutants: six registered defects in a copy of Build E's autograd.cpp, each built incrementally in one
mutant build directory, then its named killing row run on the mutant module with the marker captured.

  python3 -B -P scripts/eng9a_mutants.py build      copy /tmp/eng9a_src_E/tensor_cuda -> /tmp/eng9a_mut/src, build the
                                                    unmutated copy (control), each mutant, then the restored copy
  python3 -B -P scripts/eng9a_mutants.py kill       run each mutant's killing row (and test_eng9a_autograd_state.py in
                                                    full) on its module -> artifacts/eng9a/GA7_MUTANTS.json

Each mutant prints "ENG9A_MUTANT_LINE <id>" on stderr from inside the mutated branch (L41). Sources are restored to
Build E's text after the last mutant and rebuilt; the restored module's sha256 must equal the control's.

Prior art: mutation testing (DeMillo, Lipton and Sayward, 1978) as the house rules use it; ENG8 mutant runners (this
repo). No other prior art known to me.
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SO = "_tensor_cuda.cpython-312-x86_64-linux-gnu.so"
SRC = "/tmp/eng9a_mut/src/tensor_cuda"
BUILD = os.path.join(ROOT, "tensor_cuda/build-eng9a/mut")
MODS = os.path.join(ROOT, "tensor_cuda/build-eng9a/mut_modules")
OUT = os.path.join(ROOT, "artifacts/eng9a/mutants")
FILE = "src/autograd.cpp"
INC = ("#include <atomic>\n", "#include <atomic>\n#include <cstdio>\n")
ACC = "  if (running_node && !(edge_active(running_node, this) && requires_grad)) return;\n"
DECL = "static thread_local bool t_grad_enabled = true;\n"
SET_CB = "  if (callback_grad_mode) callback_grad_mode = e;\n"
SET_T = "  else t_grad_enabled = e;\n"
DTOR = "  ~RunningNode() { running_node = prev; }\n"


def m(id_):
    return f'std::fprintf(stderr, "ENG9A_MUTANT_LINE {id_}\\n");'


MUTANTS = {
    "mA1": {"what": "accumulate_grad ignores the running node",
            "edits": [(ACC, f"  if (running_node) {m('mA1')}\n")],
            "kill": "tensor_cuda/tests/test_eng9a_autograd_state.py::test_frozen_operand_gets_no_gradient[add]",
            "row": "add"},
    "mA2": {"what": "running node not restored after a nested backward",
            "edits": [(DTOR, f"  ~RunningNode() {{ {m('mA2')} }}\n")],
            "kill": "tensor_cuda/tests/test_eng9a_autograd_state.py::test_checkpoint_inside_graph_gives_inputs_their_gradients",
            "row": "checkpoint_nested"},
    "mA3": {"what": "forward-time test only (the backward-time requires_grad test dropped)",
            "edits": [(ACC, "  if (running_node) {\n    if (!edge_active(running_node, this)) return;\n"
                            f"    if (!requires_grad) {m('mA3')}\n  }}\n")],
            "kill": "tensor_cuda/tests/test_eng9a_autograd_state.py::"
                    "test_gradient_needs_active_edge_and_requires_grad_at_backward[flip_active_then_frozen]",
            "row": "flip_active_then_frozen"},
    "mA4": {"what": "t_grad_enabled declared static instead of thread_local",
            "edits": [(DECL, "static bool t_grad_enabled = true;\n"),
                      (SET_T, f"  else {{ {m('mA4')} t_grad_enabled = e; }}\n")],
            "kill": "tensor_cuda/tests/test_eng9a_autograd_state.py::"
                    "test_no_grad_on_one_thread_leaves_another_thread_recording",
            "row": "thread_no_grad_cross"},
    "mA5": {"what": "set_grad_enabled writes the thread-local even inside a callback",
            "edits": [(SET_CB, f"  if (callback_grad_mode) {{ {m('mA5')} callback_grad_mode = e; t_grad_enabled = e; }}\n")],
            "kill": "tensor_cuda/tests/test_bwd_r1_review.py::"
                    "test_host_callback_grad_mode_is_local_and_backward_has_one_lane",
            "row": None,
            "supplementary": "tensor_cuda/tests/test_eng9a_autograd_state.py::"
                             "test_no_grad_inside_a_vjp_leaves_the_thread_mode_unchanged"},
    "mA6": {"what": "new threads default to off (the first thread to read the mode starts on)",
            "edits": [(DECL, "static bool mutant_initial_mode() {\n  static std::atomic<bool> first{true};\n"
                             "  if (first.exchange(false)) return true;\n"
                             f"  {m('mA6')}\n  return false;\n}}\n"
                             "static thread_local bool t_grad_enabled = mutant_initial_mode();\n")],
            "kill": "tensor_cuda/tests/test_eng9a_autograd_state.py::test_every_new_thread_starts_with_grad_enabled",
            "row": "thread_fresh"},
}


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def build(label):
    p = subprocess.run([sys.executable, "-B", "-P", os.path.join(ROOT, "scripts/eng9a_build.py"), label, SRC,
                        "--build-dir", BUILD, "--receipts", "artifacts/eng9a/mutants/build"], cwd=ROOT,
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
        shutil.copytree("/tmp/eng9a_src_E/tensor_cuda", SRC, ignore=shutil.ignore_patterns("*.so", "__pycache__"))
    target = os.path.join(SRC, FILE)
    e_text = open("/tmp/eng9a_src_E/tensor_cuda/" + FILE).read()
    os.makedirs(OUT, exist_ok=True)
    rec = {"source": SRC, "build_dir": BUILD, "E_autograd_sha256": hashlib.sha256(e_text.encode()).hexdigest(),
           "builds": {}}
    open(target, "w").write(e_text)
    rec["builds"]["control"] = {"module_sha256": build("control")}
    for mid, spec in MUTANTS.items():
        text = mutate(e_text, spec["edits"])
        open(target, "w").write(text)
        with open(os.path.join(OUT, f"{mid}.diff"), "w") as f:
            f.write(subprocess.run(["diff", "-u", "/tmp/eng9a_src_E/tensor_cuda/" + FILE, target],
                                   capture_output=True, text=True).stdout)
        rec["builds"][mid] = {"what": spec["what"], "source_sha256": sha(target), "module_sha256": build(mid),
                              "diff": f"artifacts/eng9a/mutants/{mid}.diff"}
    open(target, "w").write(e_text)
    restored = build("restored")
    rec["builds"]["restored"] = {"module_sha256": restored, "source_sha256": sha(target)}
    rec["restored_equals_control"] = restored == rec["builds"]["control"]["module_sha256"]
    rec["restored_source_equals_E"] = sha(target) == rec["E_autograd_sha256"]
    json.dump(rec, open(os.path.join(OUT, "MUTANT_BUILDS.json"), "w"), indent=1)
    print(json.dumps({k: v["module_sha256"][:12] for k, v in rec["builds"].items()}), rec["restored_equals_control"])


def pkg_for(mid):
    pkg = f"/tmp/eng9a_mut/pkg_{mid}"
    dst = os.path.join(pkg, "tensor_cuda")
    if not os.path.exists(dst):
        shutil.copytree("/tmp/eng9a_src_E/tensor_cuda/tensor_cuda", dst,
                        ignore=shutil.ignore_patterns("*.so", "__pycache__"))
    shutil.copy2(os.path.join(MODS, mid, SO), os.path.join(dst, SO))
    return pkg


def run_ids(mid, ids, label):
    pkg = pkg_for(mid)
    tree = "/tmp/eng9a_tree_E"
    rec_dir = f"/tmp/eng9a_mut/rows_{mid}_{label}"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="99", PYTHONPATH=pkg, PYTHONDONTWRITEBYTECODE="1",
               TMPDIR="/tmp/eng9a_tmp/mut", ENG9A_ROW_RECORD_DIR=rec_dir)
    os.makedirs("/tmp/eng9a_tmp/mut", exist_ok=True)
    junit = os.path.join(OUT, f"junit_{mid}_{label}.xml")
    p = subprocess.run([sys.executable, "-B", "-m", "pytest", "-q", "-s", "-p", "no:cacheprovider", "-rfE",
                        "--rootdir=" + tree, f"--basetemp=/tmp/eng9a_pt/mut_{mid}_{label}", "--junitxml=" + junit,
                        *[os.path.join(tree, i) for i in ids]], cwd=tree, env=env, capture_output=True, text=True,
                       timeout=900)
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    from eng9a_gates import junit_outcomes
    outs = junit_outcomes(junit) if os.path.exists(junit) else {}
    markers_proc = sorted({l.strip() for l in (p.stdout + p.stderr).splitlines() if l.startswith("ENG9A_MUTANT_LINE")})
    rows = {}
    if os.path.isdir(rec_dir):
        for n in sorted(os.listdir(rec_dir)):
            r = json.load(open(os.path.join(rec_dir, n)))
            rows[n[:-5]] = {"markers": r["markers"], "exit": r["exit"]}
    return {"ids": ids, "exit": p.returncode, "outcomes": outs, "markers_in_pytest_process": markers_proc,
            "row_markers": rows, "module": os.path.join(pkg, "tensor_cuda", SO),
            "module_sha256": sha(os.path.join(pkg, "tensor_cuda", SO)), "tail": p.stdout[-1500:]}


def cmd_kill():
    builds = json.load(open(os.path.join(OUT, "MUTANT_BUILDS.json")))["builds"]
    res = {"mutants": {}}
    for mid, spec in MUTANTS.items():
        kill = run_ids(mid, [spec["kill"]], "kill")
        full = run_ids(mid, ["tensor_cuda/tests/test_eng9a_autograd_state.py"], "full")
        outcome = kill["outcomes"].get(spec["kill"])
        if spec["row"]:
            marker = f"ENG9A_MUTANT_LINE {mid}" in kill["row_markers"].get(spec["row"], {}).get("markers", [])
        else:
            marker = f"ENG9A_MUTANT_LINE {mid}" in kill["markers_in_pytest_process"]
        row = {"what": spec["what"], "module_sha256": builds[mid]["module_sha256"],
               "module_matches_build": kill["module_sha256"] == builds[mid]["module_sha256"],
               "killing_row": spec["kill"], "killing_row_outcome": outcome, "marker_in_killing_row": marker,
               "killed_by_named_row": outcome == "failed" and marker, "kill_run": kill,
               "full_file_outcomes": full["outcomes"], "full_file_row_markers": full["row_markers"]}
        if spec.get("supplementary"):
            sup = run_ids(mid, [spec["supplementary"]], "supplementary")
            row["supplementary_row"] = spec["supplementary"]
            row["supplementary_outcome"] = sup["outcomes"].get(spec["supplementary"])
            row["supplementary_marker"] = f"ENG9A_MUTANT_LINE {mid}" in \
                sup["row_markers"].get("callback_no_grad_inside_vjp", {}).get("markers", [])
            row["supplementary_run"] = sup
        res["mutants"][mid] = row
        print(mid, "named row", outcome, "marker", marker, "killed", row["killed_by_named_row"],
              "supplementary", row.get("supplementary_outcome"), row.get("supplementary_marker"), flush=True)
    res["killed_by_named_row"] = sum(r["killed_by_named_row"] for r in res["mutants"].values())
    res["verdict"] = "PASS" if res["killed_by_named_row"] == len(MUTANTS) else "FAIL"
    json.dump(res, open(os.path.join(ROOT, "artifacts/eng9a/GA7_MUTANTS.json"), "w"), indent=1)
    print("GA7", res["verdict"], res["killed_by_named_row"], "of", len(MUTANTS))


if __name__ == "__main__":
    {"build": cmd_build, "kill": cmd_kill}[sys.argv[1]]()
