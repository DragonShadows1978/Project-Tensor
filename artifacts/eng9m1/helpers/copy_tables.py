"""ENG9-M1: the substitution tables of copy_tools.py."""
BUILD = [
    ('"""ENG9C-F1 build helper: scripts/eng9c_build.py with its literals changed (TMPDIR, receipts, STOPPED, build dir, floors)."""',
     '"""ENG9-M1 build helper: scripts/eng9c_f1_build.py with its literals changed (artifacts/eng9m1/COPIED_SCRIPTS.json)."""'),
    ("/mnt/ForgeRealm/tmp/eng9cf1_tmp", "/mnt/ForgeRealm/tmp/eng9m1_tmp"),
    ("artifacts/eng9c_f1/", "artifacts/eng9m1/"),
    ('FLOORS = {"/mnt/ForgeRealm": 40 * 10 ** 9, "/mnt/ForgeRealm/tmp": 10 * 10 ** 9, "/": 20 * 10 ** 9}',
     'FLOORS = {"/mnt/ForgeRealm": 25 * 10 ** 9, "/mnt/ForgeRealm/tmp": 10 * 10 ** 9, "/tmp": 15 * 10 ** 9}'),
    ("range(21)", "range(31)"),
    ("tensor_cuda/build-eng9c-f1", "tensor_cuda/build-eng9m1"),
    ('"-j10"', '"-j4"'),
]
TABLES = {"scripts/eng9m1_build.py": ("scripts/eng9c_f1_build.py", BUILD)}

EBR = "../tensor_fork_apa_wt_eng9b"
SUITE = [
    ('''"""ENG9B-F1 suite runner (GBF6, GBF8): round 1's scripts/eng9b_suite.py with the changes listed in COPIED.json.

  python3 -B -P scripts/eng9b_f1_suite.py tree <E|F>
  python3 -B -P scripts/eng9b_f1_suite.py run <series> <E|F> --lane <cpu99|gpu> [--group core|tcs] [--budget <s>]
                                            [--only <path>...]   (--only last)

E = c89d32bf4 with engine E and tc_signal SE; F = afc32d6ab plus OVERLAY with engine E and tc_signal SF. Trees, basetemps and
TMPDIR are under /mnt/ForgeRealm/tmp/eng9bf1_*; receipts under artifacts/eng9b_f1/suite/.

Prior art: pytest's hook API; ENG9-B's and ENG8's suite runners (this repo). No other prior art known to me.
"""''',
     '''"""ENG9-M1 suite runner: scripts/eng9b_f1_suite.py with the changes listed in artifacts/eng9m1/COPIED_SCRIPTS.json.

  python3 -B -P scripts/eng9m1_suite.py tree <P|BF|B>
  python3 -B -P scripts/eng9m1_suite.py run <series> <P|BF> --lane <cpu99|cpuempty|gpu> [--group core|tcs] [--budget <s>]
                                            [--only <path>...]   (--only last)

P = a587cbb98 with engine P and tc_signal SF; BF = bbb556f72 with engine E and tc_signal SF; B = 903961130 with engine B
and its own tc_signal (the reference child of gf1_values_P and gf8_*_P; no suite series). Trees, basetemps and TMPDIR are
under /mnt/ForgeRealm/tmp/eng9m1_*; receipts under artifacts/eng9m1/suite/.

Prior art: pytest's hook API; ENG9-B's and ENG8's suite runners (this repo). No other prior art known to me.
"""'''),
    ('COMMITS = {"E": "c89d32bf4", "F": "afc32d6ab"}', 'COMMITS = {"P": "a587cbb98", "BF": "bbb556f72", "B": "903961130"}'),
    ('BUILDS = {"E": ("E", "SE"), "F": ("E", "SF")}', 'BUILDS = {"P": ("P", "SF"), "BF": ("E", "SF"), "B": ("B", "TCSIG")}'),
    ('BUILD_DIRS = {"E": "artifacts/eng9b/build", "SE": "artifacts/eng9b/build", "SF": "artifacts/eng9b_f1/build"}',
     'BUILD_DIRS = {"P": "artifacts/eng9m1/build", "E": "artifacts/eng9b/build", "SF": "artifacts/eng9b_f1/build",\n'
     '              "B": "artifacts/eng9c/build", "TCSIG": "artifacts/eng9c/build"}\n'
     f'EB = "{EBR}"\n'
     'PKGS = {"P": "tensor_cuda/build-eng9m1/P/module", "E": EB + "/tensor_cuda/build-eng9b/E/pkg/tensor_cuda",\n'
     '        "SF": EB + "/tc_signal/build-eng9b-f1/SF/pkg/tc_signal", "B": "tensor_cuda/build-eng9c/B/module",\n'
     '        "TCSIG": "tensor_cuda/build-eng9c/tcsig/module"}',
     "adaptation", "E and SF live in the eng9b worktree, and BUILD_P.json (ENG9-C's build record shape) has no pkg field"),
    ('''OVERLAY = ["tc_signal/src/dlpack_operand.cpp", "tc_signal/src/dlpack_operand.h", "tc_signal/src/bindings.cpp",
           "tc_signal/src/lstm_bindings.cpp", "tc_signal/tc_signal/__init__.py", "tc_signal/tc_signal/_conv_backward.py",
           "tc_signal/tests/test_eng9b_f1_exit.py", "tensor_cuda/tests/test_eng9b_f1_verdict_import.py",
           "tensor_cuda/tests/test_int4_reference_cpu.py", "tensor_cuda/tests/int4_cases.py",
           "artifacts/tx3_f1/INT4_CONTRACT.md", "scripts/eng9b_f1_*.py"]''', "OVERLAY = []"),
    ('FLOORS = {"/mnt/ForgeRealm": 25 * 10 ** 9, "/mnt/ForgeRealm/tmp": 10 * 10 ** 9}',
     'FLOORS = {"/mnt/ForgeRealm": 25 * 10 ** 9, "/mnt/ForgeRealm/tmp": 10 * 10 ** 9, "/tmp": 15 * 10 ** 9}'),
    ('REC = os.path.join(ROOT, "artifacts/eng9b_f1")', 'REC = os.path.join(ROOT, "artifacts/eng9m1")'),
    ("/mnt/ForgeRealm/tmp/eng9bf1_", "/mnt/ForgeRealm/tmp/eng9m1_"),
    ('if arm == "F":', 'if arm == "P":'),
    ('mod = os.path.join(ROOT, rec["pkg"], pkg, so)', "mod = os.path.join(ROOT, PKGS[build], so)", "adaptation", "as PKGS"),
    ('".eng9bf1"', '".eng9m1"'),
    ('f"eng9bf1 budget', 'f"eng9m1 budget'),
    ("ENG9BF1_FLOOR_ONCE", "ENG9M1_FLOOR_ONCE"),
    ("else 21)", "else 31)"),
    ('excl, hits = l58_excluded(tree) if lane == "cpu99" else ([], [])', 'excl, hits = l58_excluded(tree) if lane == "none" else ([], [])',
     "literal", "ENG9-B's L58 file exclusion is off: the order needs every test ID, as ENG9C-F1's series ran"),
    ('"ENG9B-F1 suite"', '"ENG9-M1 suite"'),
]
TABLES["scripts/eng9m1_suite.py"] = ("scripts/eng9b_f1_suite.py", SUITE)

PFX = "/tmp/eng9c_|/tmp/eng9af1_|/mnt/ForgeRealm/tmp/eng9cf1_)"
COMPARE = [
    ('"""ENG9C-F1 GCF5 and GPU-suite compare: scripts/eng9c_compare.py plus normalised failure messages (record key E = base C, F = D)."""',
     '"""ENG9-M1 compare: scripts/eng9c_f1_compare.py plus one normaliser rule for git\'s not-a-repository texts (artifacts/eng9m1/COPIED_SCRIPTS.json)."""'),
    ("(?:" + PFX + "tree_[A-Z]", "(?:" + PFX[:-1] + "|/mnt/ForgeRealm/tmp/eng9bf1_|/mnt/ForgeRealm/tmp/eng9m1_)tree_[A-Z]+"),
    ("(?:" + PFX + "pt/", "(?:" + PFX[:-1] + "|/mnt/ForgeRealm/tmp/eng9bf1_|/mnt/ForgeRealm/tmp/eng9m1_)pt/"),
    ("(?:" + PFX + "tmp/", "(?:" + PFX[:-1] + "|/mnt/ForgeRealm/tmp/eng9bf1_|/mnt/ForgeRealm/tmp/eng9m1_)tmp/"),
    ('''(r"\\b\\d+\\.\\d+ ?s(?:econds)?\\b", "<SECONDS>"))]''',
     '''(r"\\b\\d+\\.\\d+ ?s(?:econds)?\\b", "<SECONDS>"),
    (r"(?: returncode=128, stdout='', stderr=')?fatal: not a git repository \\(or any of the parent directories\\): \\.git"
     r"|(?:fatal: not a git repository \\(or any pa|[ \\w=]*\\.\\.\\.)rent up to mount point [^)\\n]*\\)(?:\\\\n|\\nE +)"
     r"Stopping at filesystem boundary \\(GIT_DISCOVERY_ACROSS_FILESYSTEM not set\\)\\.", "<NOT_A_GIT_REPOSITORY>"))]''',
     "adaptation", "M2's one added normaliser rule; it also covers pytest's shortened repr of the same text"),
]
TABLES["scripts/eng9m1_compare.py"] = ("scripts/eng9c_f1_compare.py", COMPARE)

COPYLINE = "(artifacts/eng9m1/COPIED_SCRIPTS.json)"
STEP = [
    ('"""ENG9C-F1 GPU step: the command each staged line runs inside its lease (artifacts/eng9c_f1/GPU_LINES.json)."""',
     f'"""ENG9-M1 GPU step: scripts/eng9c_f1_gpu_step.py with this check\'s arms and lines {COPYLINE}."""'),
    ('RECEIPTS = {"B": "artifacts/eng9c/build/BUILD_B.json", "D": "artifacts/eng9c_f1/build/BUILD_D.json"}',
     'RECEIPTS = {"B": "artifacts/eng9c/build/BUILD_B.json", "P": "artifacts/eng9m1/build/BUILD_P.json",\n'
     '            "BF": "artifacts/eng9b/build/BUILD_E.json"}'),
    ('FR = "/mnt/ForgeRealm/tmp/eng9cf1_"', 'FR = "/mnt/ForgeRealm/tmp/eng9m1_"'),
    ('TREES = {"B": FR + "tree_B", "D": FR + "tree_D"}', 'TREES = {"B": FR + "tree_B", "P": FR + "tree_P", "BF": FR + "tree_BF"}'),
    ('TCSIG_RECEIPT = "artifacts/eng9c/build/BUILD_TCSIG.json"',
     'TCSIG_RECEIPT = {"B": "artifacts/eng9c/build/BUILD_TCSIG.json", "P": "artifacts/eng9b_f1/build/BUILD_SF.json"}',
     "adaptation", "arm P's tc_signal is SF (the order's Arms), arm B's is the pre-ENG9 module"),
    ('''def tcsig_pkg():
    rec = json.load(open(os.path.join(ROOT, TCSIG_RECEIPT)))
    src = os.path.join(ROOT, rec["module_copy_rel"])
    if sha(src) != rec["module_sha256"]:
        raise SystemExit("REFUSED (L103): tc_signal module differs from its receipt")
    pkg = FR + "gpu/tcsig_pkg"
    dst = os.path.join(pkg, "tc_signal")
    os.makedirs(dst, exist_ok=True)
    tree = TREES["D"] + "/tc_signal/tc_signal"
    for n in sorted(os.listdir(tree)):
        if n.endswith(".py"):
            with open(os.path.join(tree, n), "rb") as a, open(os.path.join(dst, n), "wb") as b:
                b.write(a.read())
    with open(src, "rb") as a, open(os.path.join(dst, os.path.basename(src)), "wb") as b:
        b.write(a.read())
    return pkg, rec["module_sha256"]
''', '''def tcsig_pkg(arm):
    rec = json.load(open(os.path.join(ROOT, TCSIG_RECEIPT[arm])))
    pkg = os.path.join(TREES[arm], "tc_signal")
    if sha(os.path.join(pkg, "tc_signal", SO.replace("tensor_cuda", "tc_signal"))) != rec["module_sha256"]:
        raise SystemExit("REFUSED (L103): tc_signal module differs from its receipt")
    return pkg, rec["module_sha256"]
''', "adaptation", "each arm's suite tree already holds its own tc_signal package and module, so no package is assembled"),
    ("scripts/eng9c_f1_gpu_child.py", "scripts/eng9m1_gpu_child.py"),
    ('"ENG9CF1_CHILD "', '"ENG9M1_CHILD "'),
    ("json.loads(ls[-1][14:])", "json.loads(ls[-1][13:])"),
    ('    for arm in ("D", "B"):\n        tree, got = tree_pkg(arm)\n        rc, rec, err',
     '    for arm in ("P", "B"):\n        tree, got = tree_pkg(arm)\n        rc, rec, err'),
    ('''    tcsig = "-"
    res = {"children": {}}
    if kind == "voice":
        tcsig, res["tc_signal_sha256"] = tcsig_pkg()
    for label, arm in (("B", "B"), ("D", "D"), ("B2", "B")):
        tree, got = tree_pkg(arm)
''', '''    res = {"children": {}, "tc_signal_sha256": {}}
    for label, arm in (("B", "B"), ("P", "P"), ("B2", "B")):
        tree, got = tree_pkg(arm)
        tcsig = "-"
        if kind == "voice":
            tcsig, res["tc_signal_sha256"][label] = tcsig_pkg(arm)
''', "adaptation", "the tc_signal package is per arm"),
    ('res["D_vs_B"] = compare_arrays(os.path.join(scratch, "B"), os.path.join(scratch, "D"))',
     'res["P_vs_B"] = compare_arrays(os.path.join(scratch, "B"), os.path.join(scratch, "P"))'),
    ('os.path.join(ROOT, "artifacts/eng9c_f1/gpu", line)', 'os.path.join(ROOT, "artifacts/eng9m1/gpu", line)'),
    ('''    line = sys.argv[1]
    out =''', '''    line = sys.argv[1]
    if line.startswith("tcs_"):
        sys.path.insert(0, os.path.join(ROOT, "scripts"))
        import eng9m1_gpu_step_tcs
        return eng9m1_gpu_step_tcs.main()
    out =''', "adaptation", "tcs lines run ENG9B-F1's step logic and environment (no NVIDIA_TF32_OVERRIDE), after this file's lease check"),
    ('ENG8H_FLOOR_ONCE="1"', 'ENG9M1_FLOOR_ONCE="1"'),
    ("arm = line[4]", 'arm = line.split("_")[1]', "adaptation", "arm BF has two letters"),
    ('scripts/eng9c_f1_suite.py"), "run",\n                                 f"gpu_{arm}", arm, "--budget", "200"]',
     'scripts/eng9m1_suite.py"), "run",\n                                 f"gpu_{arm}", arm, "--lane", "gpu", "--group", "core", "--budget", "200"]',
     "adaptation", "the copied suite tool takes the lane and the group"),
    ('"ENG9CF1 gpu step"', '"ENG9M1 gpu step"'),
]
TABLES["scripts/eng9m1_gpu_step.py"] = ("scripts/eng9c_f1_gpu_step.py", STEP)

STEP_TCS = [
    ('''"""ENG9B-F1 GPU step: the command each staged line runs inside its forge-gpu-run lease (artifacts/eng9b_f1/GPU_LINES.json).

  python3 -B -P scripts/eng9b_f1_gpu_step.py tcs_F_<nn>

One budgeted part (200 s) of series gpu_tcs_F (scripts/eng9b_f1_suite.py, lane gpu, group tcs) after the L103 module
checks and a child that records which modules load and what device they see. RESULT.json holds the records.

Prior art: scripts/eng9b_gpu_step.py (round 1, copied and edited).''',
     f'''"""ENG9-M1 GPU step, tcs lines: scripts/eng9b_f1_gpu_step.py with arm P's literals {COPYLINE}.

scripts/eng9m1_gpu_step.py calls main() after its lease check; the lines never start this file themselves.

Prior art: scripts/eng9b_f1_gpu_step.py (copied and edited).'''),
    ('"artifacts/eng9b_f1/gpu"', '"artifacts/eng9m1/gpu"'),
    ("/mnt/ForgeRealm/tmp/eng9bf1_tmp/gpu", "/mnt/ForgeRealm/tmp/eng9m1_tmp/gpu"),
    ('''BUILDS = {"E": ("artifacts/eng9b/build", "_tensor_cuda.cpython-312-x86_64-linux-gnu.so"),
          "SF": ("artifacts/eng9b_f1/build", "_tc_signal.cpython-312-x86_64-linux-gnu.so")}''',
     '''BUILDS = {"P": ("artifacts/eng9m1/build", "tensor_cuda", "_tensor_cuda.cpython-312-x86_64-linux-gnu.so"),
          "SF": ("artifacts/eng9b_f1/build", "tc_signal", "_tc_signal.cpython-312-x86_64-linux-gnu.so")}
TREE = "/mnt/ForgeRealm/tmp/eng9m1_tree_P"''', "adaptation", "BUILD_P.json has no package folder, so both packages are read from arm P's suite tree"),
    ("    d, so = BUILDS[arm]", "    d, package, so = BUILDS[arm]", "adaptation", "as BUILDS"),
    ('p = os.path.join(ROOT, rec["pkg"])', "p = os.path.join(TREE, package)", "adaptation", "as BUILDS"),
    ('os.path.join(p, rec["package"], so)', "os.path.join(p, package, so)", "adaptation", "as BUILDS"),
    ('"tcs_F_"', '"tcs_P_"'),
    ('"GBF8 suite part"', '"tc_signal suite part"'),
    ('"gpu_tcs_F"', '"gpu_tcs_P"'),
    ("ENG9BF1_FLOOR_ONCE", "ENG9M1_FLOOR_ONCE"),
    ('parents["E"][0]', 'parents["P"][0]'),
    ('scripts/eng9b_f1_suite.py', 'scripts/eng9m1_suite.py'),
    ('                             "F", "--lane"', '                             "P", "--lane"'),
    ('"ENG9B-F1 gpu step"', '"ENG9M1 gpu step"'),
]
TABLES["scripts/eng9m1_gpu_step_tcs.py"] = ("scripts/eng9b_f1_gpu_step.py", STEP_TCS)

CHILD = [
    ('''"""ENG9C-F1 GPU-line child: gf1_values' APA gradient rows on the TensorCUDA package given, in its own process.

  python3 -B -P scripts/eng9c_f1_gpu_child.py gf1_D <tensor_cuda pkg parent>
  python3 -B -P scripts/eng9c_f1_gpu_child.py gf1_B <tensor_cuda pkg parent>
Prints one line "ENG9CF1_CHILD <json>".''',
     f'''"""ENG9-M1 GPU-line child: scripts/eng9c_f1_gpu_child.py with arm P in place of D {COPYLINE}.

  python3 -B -P scripts/eng9m1_gpu_child.py gf1_P <tensor_cuda pkg parent>
  python3 -B -P scripts/eng9m1_gpu_child.py gf1_B <tensor_cuda pkg parent>
Prints one line "ENG9M1_CHILD <json>".'''),
    ("from eng9c_f1_gpu_step import", "from eng9m1_gpu_step import"),
    ("def gf1_d(tc)", "def gf1_p(tc)"),
    ('{"gf1_D": gf1_d, "gf1_B": gf1_b}', '{"gf1_P": gf1_p, "gf1_B": gf1_b}'),
    ('print("ENG9CF1_CHILD "', 'print("ENG9M1_CHILD "'),
]
TABLES["scripts/eng9m1_gpu_child.py"] = ("scripts/eng9c_f1_gpu_child.py", CHILD)


def between(src, start, end):
    import os
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    s = open(os.path.join(root, src)).read()
    i = s.index(start)
    return s[i:s.index(end, i)]


NOGF4 = "ENG9C-F1's gf4 line is not staged here, so its code is left out"
S = "scripts/eng9c_f1_gpu_step.py"
STEP[2:2] = [
    (between(S, "GF4_FILES = [", "RECEIPTS = "), "", "adaptation", NOGF4),
    (between(S, "def junit_outcomes", "def child("), "", "adaptation", NOGF4),
    ('    elif line == "gf4_D":\n        res.update(kind="GCF4 GPU rows", **gf4(out, env))\n', "", "adaptation", NOGF4),
    ("import xml.etree.ElementTree as ET  # noqa: E402\n", "", "adaptation", NOGF4),
    ('elif line == "gf1_values":', 'elif line == "gf1_values_P":'),
    ('elif line in ("gf8_voice", "gf8_grapa"):', 'elif line in ("gf8_voice_P", "gf8_grapa_P"):'),
]
STEP.append(('        res.update(kind="GPU suite part",', '        res.update(kind="GPU suite part", module_sha256=module_sha,',
             "adaptation", "the step itself checks the tree's module against its build record"))
STEP.append(('        arm = line.split("_")[1]\n', '        arm = line.split("_")[1]\n        module_sha = tree_pkg(arm)[1]\n',
             "adaptation", "the step itself checks the tree's module against its build record"))

L = "scripts/eng9c_f1_gpu_line.py"
LINES = '''def lines():
    out = {}

    def suite_lines(arm, gate):
        for i in range(1, SUITE_LINES + 1):
            out[f"gpu_{arm}_{i:02d}"] = {
                "min": 480, "timeout": 500, "peak_host_bytes": 6 * GIB, "gate": gate,
                "expect": f"one budgeted part (200 s) of series gpu_{arm}; a line after the series completes prints "
                          "'already complete'",
                "estimate_s": "<= 272 (gpu_D_01 to _05 ran 272, 213, 215, 121 and 2 s)"}

    suite_lines("BF", "core group on BF (engine E): the B side of the gpu lane's expectation table; no reading of its own")
    suite_lines("P", "M4's pass rule on lane gpu, core group (scripts/eng9m1_classify.py against EXPECTED_gpu.json)")
    for i in range(1, TCS_LINES + 1):
        out[f"tcs_P_{i:02d}"] = {
            "min": 480, "timeout": 500, "peak_host_bytes": 6 * GIB,
            "gate": "E5 on lane gpu: series gpu_tcs_P against B0 (artifacts/eng9b_f1/suite/gpu_tcs_F)",
            "expect": "one budgeted part (200 s) of series gpu_tcs_P (group tcs); a line after the series completes "
                      "prints 'already complete'",
            "estimate_s": "<= 215 (tcs_F_01 to _03: parts of 206, 206 and 48 s)"}
    out["gf1_values_P"] = {
        "min": 180, "timeout": 300, "peak_host_bytes": 2 * GIB,
        "gate": "gf1_values: APA gradients on the device against artifacts/eng9c_f1/APA_READERS.json",
        "expect": "ENG9C-F1's gf1_values with child P in place of D: gated cells' gradients after the write equal the "
                  "no-write run's bitwise; child B (Build B, no saved-slot check) changes only declared readers and "
                  "shows the stale read",
        "estimate_s": "6 (gf1_values ran 6 s)"}
    for kind, peak, est in (("voice", 8, "35 (gf8_voice ran 35 s)"), ("grapa", 10, "90 (gf8_grapa ran 90 s)")):
        out[f"gf8_{kind}_P"] = {
            "min": 180, "timeout": 470, "peak_host_bytes": peak * GIB,
            "gate": {"voice": "Voice: wave_with_grad + loss_and_backward on HP1 LJ001-0004 / af_jessica",
                     "grapa": "GRAPA: one training step of GRAPA_MLA(MLAConfig200)"}[kind],
            "expect": "children B, P, B again: 0 mismatching elements, P against B (unsigned views after dtype and shape "
                      "checks); L19 under R-F8; frozen operands have .grad None; no refusal raised"
                      + ("; P runs with tc_signal SF, B with the pre-ENG9 tc_signal" if kind == "voice" else ""),
            "estimate_s": est}
    for name, l in out.items():
        l["command"] = (f"forge-gpu-run --min {l['min']} --max 540 --label eng9m1-{name} -- timeout {l['timeout']}s "
                        f"python3 -B -P scripts/eng9m1_gpu_step.py {name}")
        s = suite_series(name)
        l["write_once"] = [f"{OUT}/gpu/{name}/"] + (
            [f"{OUT}/suite/{s}/part_<n>/", f"{FR}pt/{s}_<n>/ (pytest basetemp)"]
            if s else [f"{FR}gpu/{name}/ (arrays and scratch, rewritten)"])
        l["preflight"] = f"python3 -B -P scripts/eng9m1_gpu_line.py preflight {name}"
        l["post_device_steps"] = post_steps(name)
    return out


def suite_series(name):
    return name.rsplit("_", 1)[0].replace("tcs_", "gpu_tcs_") if name.startswith(("gpu_", "tcs_")) else None


def post_steps(name):
    if name == "gf1_values_P":
        return ["eng9m1_gpu_child.py compare() and L19 classes, driven under the stand-in in HOST_PROOF.json; "
                "eng9m1_gpu_verdict.py gf1, driven on fixtures in VERDICT_FIXTURES.json"]
    if name.startswith("gf8_"):
        return ["eng9m1_gpu_step.py compare_arrays and eng9m1_gpu_verdict.py gf8, driven on constructed arrays in "
                "HOST_PROOF.json and on fixtures in VERDICT_FIXTURES.json"]
    return ["eng9m1_suite.py per-ID plugin and merge (driven on the CPU by M4's series) and eng9m1_classify.py on lane gpu "
            "(driven on constructed series in HOST_PROOF.json)"]


'''
STAGE = '''def stage():
    data = {"written_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "cwd": "worktree root",
            "how_to_run": "python3 -B -P scripts/eng9m1_gpu_line.py run <line> (runs preflight, then exactly 'command')",
            "order": ["gpu_BF_01 to gpu_BF_05", "expect_gpu (lead step, CPU only, not through forge)", "gpu_P_01 to gpu_P_05",
                      "tcs_P_01 to tcs_P_03", "gf1_values_P", "gf8_voice_P", "gf8_grapa_P", "after_all"],
            "expect_gpu": "CUDA_VISIBLE_DEVICES=99 python3 -B -P scripts/eng9m1_classify.py expect gpu   (-> "
                          "artifacts/eng9m1/EXPECTED_gpu.json, write-once; the gpu_P lines' preflight refuses without it)",
            "after_all": ["CUDA_VISIBLE_DEVICES=99 python3 -B -P scripts/eng9m1_gpu_verdict.py   (-> "
                          "artifacts/eng9m1/GPU_VERDICT.json and M6_GPU_CLASSIFY.json)"],
            "retry": "forge exit 75 or 76, or 124 (timeout, never a pass): the lead moves artifacts/eng9m1/gpu/<line>/ to "
                     "artifacts/eng9m1/gpu/<line>.attempt<k>/ (never delete), then reruns; any other exit is recorded and "
                     "not retried",
            "scope": "the lead runs each line in a systemd scope with MemoryMax=12G and OOMPolicy=continue; no line sets "
                     "RLIMIT_AS or touches CUDA_VISIBLE_DEVICES",
            "mutants": "none staged",
            "lines": lines()}
'''
LINE = [
    ('"""ENG9C-F1 staged GPU lines: scripts/eng9c_gpu_line.py with this round\'s lines, arms, receipts and scratch."""',
     f'"""ENG9-M1 staged GPU lines: scripts/eng9c_f1_gpu_line.py with this check\'s lines, arms, receipts and scratch {COPYLINE}."""'),
    ("SUITE_LINES = 5\n", "SUITE_LINES = 5\nTCS_LINES = 3\n"),
    ('RECEIPTS = {"B": "artifacts/eng9c/build/BUILD_B.json", "D": "artifacts/eng9c_f1/build/BUILD_D.json"}',
     'RECEIPTS = {"B": "artifacts/eng9c/build/BUILD_B.json", "P": "artifacts/eng9m1/build/BUILD_P.json",\n'
     '            "BF": "artifacts/eng9b/build/BUILD_E.json"}'),
    ('MODULES = {"B": "tensor_cuda/build-eng9c/B/module", "D": "tensor_cuda/build-eng9c-f1/D/module"}',
     'MODULES = {"B": "tensor_cuda/build-eng9c/B/module", "P": "tensor_cuda/build-eng9m1/P/module",\n'
     f'           "BF": "{EBR}/tensor_cuda/build-eng9b/E/pkg/tensor_cuda"}}'),
    ('FR = "/mnt/ForgeRealm/tmp/eng9cf1_"', 'FR = "/mnt/ForgeRealm/tmp/eng9m1_"'),
    ('SUITE = {"B": ("scripts/eng9c_f1_suite.py", FR + "tree_B"), "D": ("scripts/eng9c_f1_suite.py", FR + "tree_D")}',
     'SUITE = {a: ("scripts/eng9m1_suite.py", FR + "tree_" + a) for a in ("B", "P", "BF")}'),
    ('TCSIG_RECEIPT = "artifacts/eng9c/build/BUILD_TCSIG.json"\n', "", "adaptation", "the suite tool's tree check covers each arm's tc_signal module"),
    ('OUT = "artifacts/eng9c_f1"', 'OUT = "artifacts/eng9m1"'),
    (between(L, "def lines():", "def stage():"), LINES, "adaptation", "this check's 16 lines; min, max and timeout are the copied lines'"),
    (between(L, "def stage():", '    with open(os.path.join(ROOT, OUT, "GPU_LINES.json"), "x")'), STAGE, "adaptation", "this check's run order and lead steps"),
    (between(L, "def preflight_tcsig():", "def preflight(name):"), "", "adaptation", "the suite tool's tree check covers each arm's tc_signal module"),
    ('''    if name.startswith("gpu_"):
        return {name[4]: preflight_arm(name[4])}
    out = {"D": preflight_arm("D")}
    if name != "gf4_D":
        out["B"] = preflight_arm("B")
    if name == "gf8_voice":
        out["tc_signal"] = preflight_tcsig()
    return out
''', '''    if name.startswith("gpu_P_") and not dry_run and not os.path.exists(os.path.join(ROOT, OUT, "EXPECTED_gpu.json")):
        raise SystemExit("REFUSED: EXPECTED_gpu.json is absent (run the expect_gpu step first)")
    if name.startswith(("gpu_", "tcs_")):
        arm = name.split("_")[1]
        return {arm: preflight_arm(arm)}
    return {a: preflight_arm(a) for a in ("P", "B")}
''', "adaptation", "arms per line; the gpu lane's table must exist before a gpu_P line"),
    ("def preflight(name):", "def preflight(name, dry_run=False):", "adaptation", "a dry run does not need the lead's expect_gpu step"),
    ('''["lines"][name]
    pre = preflight(name)
    os.makedirs(FR + "tmp", exist_ok=True)
    log = FR + "tmp/forge_dry.log"''', '''["lines"][name]
    pre = preflight(name, dry_run=True)
    os.makedirs("/tmp/eng9m1s_scratch", exist_ok=True)
    log = "/tmp/eng9m1s_scratch/forge.log"''', "literal", "the order's FORGE_GPU_RUN_LOG path; the dry_run flag as above"),
    ("gpu_logs/eng9c_f1_gpu_{name}.log", "gpu_logs/eng9m1_gpu_{name}.log"),
]
TABLES["scripts/eng9m1_gpu_line.py"] = (L, LINE)

LS = "scripts/eng9c_f1_lease_side.py"
LEASE = [
    ('"""ENG9C-F1 L79 lease side: scripts/eng9c_lease_side.py with this round\'s lines, receipts, scratch and sealed folders."""',
     f'"""ENG9-M1 L79 lease side: scripts/eng9c_f1_lease_side.py with this check\'s lines, receipts, scratch and sealed folders {COPYLINE}."""'),
    ("/mnt/ForgeRealm/tmp/eng9cf1_tmp/leasebin", "/mnt/ForgeRealm/tmp/eng9m1_tmp/leasebin"),
    ('''[f"artifacts/eng9c_f1/suite/gpu_{name[4]}"] if name.startswith("gpu_") else [])''',
     '''[f"artifacts/eng9m1/suite/{name.rsplit('_', 1)[0].replace('tcs_', 'gpu_tcs_')}"] if name.startswith(("gpu_", "tcs_")) else [])''',
     "adaptation", "arm BF has two letters; the tcs lines have their own series"),
    ("artifacts/eng9c_f1/", "artifacts/eng9m1/"),
    ('''("kind", "module_sha256", "runner_exit", "exit", "CUDA_VISIBLE_DEVICES",
                                                           "series")''', '''("kind", "module_sha256", "modules", "child", "runner_exit", "exit",
                                                           "CUDA_VISIBLE_DEVICES", "series")''', "literal", "the tcs step's fields"),
]
TABLES["scripts/eng9m1_lease_side.py"] = (LS, LEASE)

V = "scripts/eng9c_f1_gpu_verdict.py"
SUITEV = '''def suite():
    out = os.path.join(ROOT, "artifacts/eng9m1/M6_GPU_CLASSIFY.json")
    if not os.path.exists(os.path.join(ROOT, "artifacts/eng9m1/EXPECTED_gpu.json")):
        return {g: {"verdict": "MISSING", "reasons": ["EXPECTED_gpu.json is absent"]} for g in ("gpu_P", "tcs_P")}
    p = subprocess.run([sys.executable, "-B", "-P", os.path.join(ROOT, "scripts/eng9m1_classify.py"), "classify", "gpu",
                        "artifacts/eng9m1/M6_GPU_CLASSIFY.json"], cwd=ROOT, capture_output=True, text=True)
    if p.returncode not in (0, 1) or not os.path.exists(out):
        return {g: {"verdict": "MISSING", "stderr": p.stderr[-800:]} for g in ("gpu_P", "tcs_P")}
    r = json.load(open(out))["lanes"]["gpu"]
    return {n: {"verdict": r[g]["verdict"], "classify": os.path.relpath(out, ROOT), "n_unexpected": r[g].get("n_unexpected"),
                "class_R": len(r[g].get("class_R", [])), "class_M": len(r[g].get("class_M", []))} for n, g in (("gpu_P", "core"), ("tcs_P", "tcs"))}


'''
VERDICT = [
    ('"""ENG9C-F1 GPU verdict: reads the staged lines\' RESULT.json files and series gpu_D; writes artifacts/eng9c_f1/GPU_VERDICT.json."""',
     f'"""ENG9-M1 GPU verdict: scripts/eng9c_f1_gpu_verdict.py with arm P in place of D and the suite lanes read by eng9m1_classify.py {COPYLINE}."""'),
    (between(V, "GF4_REQUIRED = (", "RECEIPTS = "), "", "adaptation", NOGF4),
    ('RECEIPTS = {"B": "artifacts/eng9c/build/BUILD_B.json", "D": "artifacts/eng9c_f1/build/BUILD_D.json"}\nC_GF4 = "artifacts/eng9c/gpu/gc4_C/RESULT.json"\n',
     'RECEIPTS = {"B": "artifacts/eng9c/build/BUILD_B.json", "P": "artifacts/eng9m1/build/BUILD_P.json"}\n'),
    ('os.path.join(root, "artifacts/eng9c_f1/gpu", line, "RESULT.json")', 'os.path.join(root, "artifacts/eng9m1/gpu", line, "RESULT.json")'),
    (between(V, "def c_reference():", "def cell_id("), "", "adaptation", NOGF4),
    ('    for arm in ("D", "B"):\n        c = ch.get(arm)', '    for arm in ("P", "B"):\n        c = ch.get(arm)'),
    ('((ch.get("D") or {}).get("record") or {}).get("rows")', '((ch.get("P") or {}).get("record") or {}).get("rows")'),
    ('(("B", "B"), ("D", "D"), ("B2", "B"))', '(("B", "B"), ("P", "P"), ("B2", "B"))'),
    ('((ch.get("D") or {}).get("record") or {}).get("frozen")', '((ch.get("P") or {}).get("record") or {}).get("frozen")'),
    ('res.get("D_vs_B")', 'res.get("P_vs_B")'), ('"no D-against-B comparison"', '"no P-against-B comparison"'),
    ("frozen operands with .grad on D (or differing from B): D {fc}", "frozen operands with .grad on P (or differing from B): P {fc}"),
    ('"D_vs_B_mismatches"', '"P_vs_B_mismatches"'), ('"frozen_D": fc', '"frozen_P": fc'),
    (between(V, "def suite():", "def fixtures():"), SUITEV, "adaptation", "the gpu lane is read by the classifier (M3, M4's pass rule, E5), not by a compare with one series"),
    ('sha = {"B": "b" * 64, "D": "d" * 64}', 'sha = {"B": "b" * 64, "P": "d" * 64}'),
    ('"D": child("D", 0)', '"P": child("P", 0)'), ('"D_vs_B": dict(arr)', '"P_vs_B": dict(arr)'),
    ('["D_vs_B"]', '["P_vs_B"]'), ('["children"]["D"]', '["children"]["P"]'),
    (between(V, '    ref = {"tensor_cuda/tests/test_checkpoint.py::test_a"', "    def x(n):"), "", "adaptation", NOGF4),
    ('        "D": {"exit": 0, "module_sha256": sha["D"],\n              "record": {"module_sha256": sha["D"]',
     '        "P": {"exit": 0, "module_sha256": sha["P"],\n              "record": {"module_sha256": sha["P"]'),
    ('at(moved1, "D"', 'at(moved1, "P"'), ('at(refused1, "D"', 'at(refused1, "P"'), ('at(floor1, "D"', 'at(floor1, "P"'),
    ('at(l19_1, "D"', 'at(l19_1, "P"'),
    ('    v4 = lambda r: gf4(r, sha["D"], ref)["verdict"]\n', "", "adaptation", NOGF4),
    (between(V, '            "gf4_pass"', '            "gf8_pass"'), "", "adaptation", NOGF4),
    ("/mnt/ForgeRealm/tmp/eng9cf1_tmp", "/mnt/ForgeRealm/tmp/eng9m1_tmp"),
    ('''"artifacts/eng9c_f1/gpu/gf4_D"))
        json.dump(good4, open(os.path.join(d, "artifacts/eng9c_f1/gpu/gf4_D/RESULT.json"), "w"))
        rows["load_present"] = ("PASS" if load("gf4_D", d) == good4 else "FAIL", "PASS")
        rows["load_absent_is_missing"] = (v8(load("gf8_voice", d)), "MISSING")''',
     '''"artifacts/eng9m1/gpu/gf8_grapa_P"))
        json.dump(good8, open(os.path.join(d, "artifacts/eng9m1/gpu/gf8_grapa_P/RESULT.json"), "w"))
        rows["load_present"] = ("PASS" if load("gf8_grapa_P", d) == good8 else "FAIL", "PASS")
        rows["load_absent_is_missing"] = (v8(load("gf8_voice_P", d)), "MISSING")'''),
    ('"artifacts/eng9c_f1/VERDICT_FIXTURES.json"', '"artifacts/eng9m1/VERDICT_FIXTURES.json"'),
    ('for arm in ("B", "D")}', 'for arm in ("B", "P")}'),
    ('''    res = {"gf1_values": gf1(load("gf1_values"), shas, readers()), "gf4_D": gf4(load("gf4_D"), shas["D"], c_reference()),
           "gf8_voice": gf8(load("gf8_voice"), shas), "gf8_grapa": gf8(load("gf8_grapa"), shas), "gpu_D": suite()}''',
     '''    res = {**suite(), "gf1_values_P": gf1(load("gf1_values_P"), shas, readers()),
           "gf8_voice_P": gf8(load("gf8_voice_P"), shas), "gf8_grapa_P": gf8(load("gf8_grapa_P"), shas)}''',
     "adaptation", "this check's lines"),
    ('"artifacts/eng9c_f1/GPU_VERDICT.json"', '"artifacts/eng9m1/GPU_VERDICT.json"'),
]
TABLES["scripts/eng9m1_gpu_verdict.py"] = (V, VERDICT)

H = "scripts/eng9c_f1_host_proof.py"
SUITEH = '''def collect(arm, group):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="99", PYTHONDONTWRITEBYTECODE="1", TMPDIR=HP, PATH=STUB_BIN + os.pathsep + os.environ["PATH"],
               PYTHONPATH=os.pathsep.join(os.path.join(TREES[arm], p) for p in ("tensor_cuda", "tc_signal")))
    code = ("import sys; sys.path.insert(0, %r); import eng9m1_gpu_step as s; print('MODULE', s.tree_pkg(%r)[1])" % (os.path.join(ROOT, "scripts"), arm))
    if group == "tcs":
        code += "; import eng9m1_gpu_step_tcs as t; print('MODULE', *(t.pkg(a)[1] for a in ('P', 'SF')))"
    m = subprocess.run([sys.executable, "-B", "-P", "-c", code], env=env, capture_output=True, text=True, timeout=120)
    targets = {"core": ["tensor_cuda/tests", "tests"], "tcs": ["tc_signal/tests"]}[group]
    p = subprocess.run([sys.executable, "-B", "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider", "--continue-on-collection-errors",
                        "--rootdir=" + TREES[arm], "--ignore=" + os.path.join(TREES[arm], "tensor_cuda/tests/test_terrain_render.py"),
                        *[os.path.join(TREES[arm], t) for t in targets]], cwd=TREES[arm], env=env, capture_output=True, text=True, timeout=900)
    ids = [l for l in p.stdout.splitlines() if "::" in l and not l.startswith(("ERROR", "FAILED"))]
    errs = sorted({l.split()[1] for l in p.stdout.splitlines() if l.startswith("ERROR ")})
    ok = m.returncode == 0 and bool(ids) and errs == (["tensor_cuda/tests/test_selector_accuracy.py"] if group == "core" else [])
    return {"arm": arm, "group": group, "module_check": m.stdout.split()[1:], "module_check_exit": m.returncode, "pytest_exit": p.returncode,
            "ids_collected": len(ids), "collection_errors": errs, "ok": ok, "terminal": "collected" if ok else "FAILED: " + (m.stderr + p.stdout)[-400:]}


def classify_fixtures():
    base = HP + "/classify"
    load = lambda p: json.load(open(os.path.join(ROOT, p)))
    rule = load("artifacts/eng9m1/EXPECTED_RULE.json")
    bf, tcs = load("artifacts/eng9c_f1/suite/gpu_D/outcomes.json"), load("artifacts/eng9b_f1/suite/gpu_tcs_F/outcomes.json")
    failures = {}
    for i in range(1, bf["parts"] + 1):
        failures.update(load(f"artifacts/eng9c_f1/suite/gpu_D/part_{i}/outcomes.json")["failures"])
    first = lambda o, want: next(k for k, v in sorted(o["outcomes"].items()) if v == want and "/test_eng" not in k)
    core_id, bad_id, tcs_id = first(bf, "passed"), first(bf, "failed"), first(tcs, "passed")
    rows = {}
    for name, want in (("pass", "PASS"), ("core_flip", "FAIL"), ("core_absent", "FAIL"), ("core_new_id", "FAIL"), ("tcs_flip", "FAIL"),
                       ("wrong_module", "FAIL"), ("incomplete", "FAIL"), ("collection_error", "FAIL"), ("message", "PASS")):
        root = os.path.join(base, name)
        core, sig = json.loads(json.dumps(bf)), json.loads(json.dumps(tcs))
        fails = dict(failures)
        if name == "core_flip":
            core["outcomes"][core_id] = "failed"
        if name == "core_absent":
            del core["outcomes"][core_id]
        if name == "core_new_id":
            core["outcomes"][core_id + "[constructed]"] = "passed"
        if name == "tcs_flip":
            sig["outcomes"][tcs_id] = "failed"
        if name == "incomplete":
            core["complete"] = False
        if name == "collection_error":
            core["collection_errors"]["tests/constructed.py"] = "constructed"
        if name == "message":
            fails[bad_id] = "constructed message"
        mods = dict(rule["P_modules"], **({"tensor_cuda": "0" * 64} if name == "wrong_module" else {}))
        for series, o, m, f in (("gpu_BF", bf, None, failures), ("gpu_P", core, mods, fails), ("gpu_tcs_P", sig, mods, tcs["failures"])):
            d = os.path.join(root, "artifacts/eng9m1/suite", series, "part_1")
            os.makedirs(d, exist_ok=True)
            json.dump({"CUDA_VISIBLE_DEVICES": None, "failures": f}, open(os.path.join(d, "outcomes.json"), "w"))
            json.dump(dict(o, modules=m or {"tensor_cuda": "constructed"}), open(os.path.join(os.path.dirname(d), "outcomes.json"), "w"))
        json.dump(rule, open(os.path.join(root, "artifacts/eng9m1/EXPECTED_RULE.json"), "w"))
        tool = [sys.executable, "-B", "-P", os.path.join(ROOT, "scripts/eng9m1_classify.py")]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="99")
        for old in ("EXPECTED_gpu.json",):
            if os.path.exists(os.path.join(root, "artifacts/eng9m1", old)):
                os.replace(os.path.join(root, "artifacts/eng9m1", old), os.path.join(root, "artifacts/eng9m1", old + ".old"))
        e = subprocess.run(tool + ["expect", "gpu", "--root", root], env=env, capture_output=True, text=True, timeout=120)
        c = subprocess.run(tool + ["classify", "gpu", "artifacts/eng9m1/M6.json", "--root", root], env=env, capture_output=True, text=True, timeout=120)
        r = json.load(open(os.path.join(root, "artifacts/eng9m1/M6.json"))) if e.returncode == 0 and c.returncode in (0, 1) else {"verdict": (e.stderr + c.stderr)[-400:]}
        m = len(r["lanes"]["gpu"]["core"]["class_M"]) if "lanes" in r else None
        rows[name] = {"want": want, "got": r["verdict"], "class_M": m, "ok": r["verdict"] == want and m == (1 if name == "message" else 0), "terminal": "verdict " + r["verdict"]}
    return {"note": "series gpu_BF and gpu_P are ENG9C-F1's gpu_D and gpu_tcs_P is B0's gpu_tcs_F, relabelled, with one constructed change per row; "
                    "they prove the reader, not arm P", "rows": rows, "verdict": "PASS" if all(r["ok"] for r in rows.values()) else "FAIL"}


'''
HOST = [
    ('"""ENG9C-F1 L79 host proof: scripts/eng9c_host_proof.py on Builds D and B, plus gf1_values\' child under the stand-in."""',
     f'"""ENG9-M1 L79 host proof: scripts/eng9c_f1_host_proof.py on arms P and B, plus the suite lines\' collection and module checks and the classifier on constructed series {COPYLINE}."""'),
    ('FR = "/mnt/ForgeRealm/tmp/eng9cf1_"', 'FR = "/mnt/ForgeRealm/tmp/eng9m1_"'),
    ('TCSIG_PKG = FR + "gpu/tcsig_pkg"\n', ""),
    ('TREES = {"B": FR + "tree_B", "D": FR + "tree_D"}', 'TREES = {"B": FR + "tree_B", "P": FR + "tree_P", "BF": FR + "tree_BF"}'),
    (between(H, "def tcsig_pkg():", "def consumer("), SUITEH, "adaptation", "the suite and tcs lines' rows (L79 host proof); each arm's tree holds its own tc_signal, so no package is assembled"),
    ("scripts/eng9c_f1_gpu_child.py", "scripts/eng9m1_gpu_child.py"),
    ('"ENG9CF1_CHILD "', '"ENG9M1_CHILD "'), ("json.loads(ls[-1][14:])", "json.loads(ls[-1][13:])"),
    ("import eng9c_f1_gpu_step as s", "import eng9m1_gpu_step as s"),
    ('''    tcsig = tcsig_pkg()
''', '''    os.makedirs(HP, exist_ok=True)
''', "adaptation", "as tcsig_pkg"),
    ('''        for arm in ("D", "B"):
            row = consumer(kind, arm, tcsig if kind == "voice" else "-")''',
     '''        for arm in ("P", "B"):
            row = consumer(kind, arm, os.path.join(TREES[arm], "tc_signal") if kind == "voice" else "-")''',
     "adaptation", "as tcsig_pkg"),
    ('for arm in ("D", "B")}', 'for arm in ("P", "B")}'),
    ('''    json.dump(res, open(os.path.join(ROOT, "artifacts/eng9c_f1/HOST_PROOF.json"), "w"), indent=1)''',
     '''    res["suite_lines"] = {f"{a}_{g}": collect(a, g) for a, g in (("BF", "core"), ("P", "core"), ("P", "tcs"))}
    print("collect", {k: (r["ok"], r["ids_collected"]) for k, r in res["suite_lines"].items()}, flush=True)
    res["classify"] = classify_fixtures()
    print("classify", res["classify"]["verdict"], {k: r["got"] for k, r in res["classify"]["rows"].items()})
    json.dump(res, open(os.path.join(ROOT, "artifacts/eng9m1/HOST_PROOF.json"), "w"), indent=1)''',
     "adaptation", "the suite and tcs lines' rows"),
]
TABLES["scripts/eng9m1_host_proof.py"] = (H, HOST)
