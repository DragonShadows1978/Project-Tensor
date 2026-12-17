"""ENG8-M1 M1/M4/M5 literal copies of the ENG8H-F4 tools -> scripts/eng8m1_*.py + artifacts/eng8m1/COPIED_SCRIPTS.json."""
import difflib
import json
import os
import re
import sys

ROOT = sys.argv[1]
PAT = re.compile(r"eng8hf[0-9]|eng8h_f[0-9]|H3|H2|eng8hf4")
COMMON = [("/tmp/eng8hf4_", "/tmp/eng8m1s_"), ("artifacts/eng8h_f4/", "artifacts/eng8m1/")]
SCRIPTS = [("eng8hf4_gpu_step.py", "eng8m1_gpu_step.py"), ("eng8hf4_gpu_line.py", "eng8m1_gpu_line.py"),
           ("eng8hf4_gpu_verdict.py", "eng8m1_gpu_verdict.py"), ("eng8hf4_suite.py", "eng8m1_suite.py"),
           ("eng8hf4_compare.py", "eng8m1_compare.py"), ("eng8hf4_lease_side.py", "eng8m1_lease_side.py"),
           ("eng8hf4_build.py", "eng8m1_build.py")]
ARM = [("gh5_H3", "gh5_P"), ("xent_H3", "xent_P"), ("gpu_H3", "gpu_P"), ("BUILD_H3", "BUILD_P"), ("Build H3", "Build P")]
FILES = {
    "build": {
        "head": ('"""ENG8H-F4 build helper: scripts/eng8hf3_build.py',
                 '"""ENG8-M1 build helper: scripts/eng8hf4_build.py with literals changed (artifacts/eng8m1/COPIED_SCRIPTS.json:'
                 ' receipts dir, scratch, STOPPED path, -j4). ENG8H-F4 text: scripts/eng8hf3_build.py'),
        "subs": COMMON + [("artifacts/eng8h_f4/build", "artifacts/eng8m1/build"), ('"-j6"', '"-j4"')],
    },
    "suite": {
        "head": ('"""ENG8H-F4 GHI3/GHI4 suite runner:',
                 '"""ENG8-M1 M4/M5 suite runner: scripts/eng8hf4_suite.py with the literals in artifacts/eng8m1/COPIED_SCRIPTS.json'
                 ' changed (BASE b966fce66, arm P without overlay, receipts and scratch). ENG8H-F4 text:'),
        "subs": COMMON + [('BASE = "ed595ee10"', 'BASE = "b966fce66"'), ("artifacts/eng8h_f4/suite", "artifacts/eng8m1/suite"),
                          ("artifacts/eng8h_f4/STOPPED.txt", "artifacts/eng8m1/STOPPED.txt")],
    },
    "compare": {
        "head": ('"""ENG8H-F4 GHI3 compare (', '"""ENG8-M1 M4 plain compare: scripts/eng8hf4_compare.py with the registration '
                 'literal changed to artifacts/eng8m1/INTENDED_CHANGES.json (absent; used here without --gate). ENG8H-F4 text: GHI3 compare ('),
        "subs": COMMON,
    },
    "gpu_line": {
        "head": ('"""ENG8H-F4 staged GPU lines (', '"""ENG8-M1 M5 staged GPU lines: scripts/eng8hf4_gpu_line.py with the literals in '
                 'artifacts/eng8m1/COPIED_SCRIPTS.json changed (arm P, lines gh5_P, xent_P, gpu_P_01 to _06, labels eng8m1-<line>, '
                 'receipts, scratch). ENG8H-F4 text: staged GPU lines ('),
        "subs": [("/tmp/eng8hf4_tmp/fgr_dry_{name}.log", "/tmp/eng8m1s_scratch/forge.log")] + COMMON + SCRIPTS + ARM + [
            ("eng8hf4-{name}", "eng8m1-{name}"), ("--label eng8hf4-<line>", "--label eng8m1-<line>"),
            ("/tmp/eng8m1s_tree_H3", "/tmp/eng8m1s_tree_P"), ("eng8hf4_gpu_verdict.xent", "eng8m1_gpu_verdict.xent"),
            ("stand-in on H3 and G (HOST_PROOF.json)", "stand-in on H3 and G (artifacts/eng8h_f4/HOST_PROOF.json)"),
            ("(driven on CPU by the cpu99_H3 / cpuempty_H3 series)", "(driven on CPU by the cpu99_P / cpuempty_P series)"), ("logs/eng8hf4_gpu_{name}.log", "logs/eng8m1_gpu_{name}.log"),
            ('RECEIPTS = {"H3": "artifacts/eng8m1/build/BUILD_P.json"}', 'RECEIPTS = {"P": "artifacts/eng8m1/build/BUILD_P.json"}'),
            ('"tree", "H3"]', '"tree", "P"]'), ('preflight_arm("H3")', 'preflight_arm("P")'),
            ('"GHI4 GH5 on H3"', '"ENG8-M1 M5 GH5 on P (F4 rule)"'),
            ('"GHI4 cross_entropy class rows on H3"', '"ENG8-M1 M5 cross_entropy class rows on P (F4 rule)"'),
            ('"GHI4 suite per test ID, F (T22) against H3"',
             '"ENG8-M1 M5 suite per test ID: M4 pass rule on lane gpu against artifacts/eng8m1/EXPECTED_P.json"'),
            ('"python3 -B -P scripts/eng8m1_compare.py artifacts/eng8h_f1/suite/gpu_F "\n                          '
             '"artifacts/eng8m1/suite/gpu_P artifacts/eng8m1/GHI4_GPU_COMPARE.json --gate --lane gpu"',
             '"python3 -B -P scripts/eng8m1_classify.py --lanes gpu   (artifacts/eng8m1/EXPECTED_P.json against "\n'
             '                          "artifacts/eng8m1/suite/gpu_P -> artifacts/eng8m1/M5_GPU_CLASSIFY.json)"'),
            ("(F's gpu_F took 3 \"\n                     \"parts)", "(H3's gpu_H3 took 3 \"\n                     \"parts)"),
            ("line dropped and xent_P added)", "line dropped and xent_H3 added)"),
            ('"eng8m1_compare.py --gate --lane gpu, driven on a constructed gpu_P series (HOST_PROOF.json); the new "',
             '"eng8m1_classify.py --lanes gpu against EXPECTED_P.json (its rule run on the CPU series in M4); the F4 "'),
        ],
    },
    "gpu_step": {
        "head": ('"""ENG8H-F4 GPU step (', '"""ENG8-M1 M5 GPU step: scripts/eng8hf4_gpu_step.py with the literals in '
                 'artifacts/eng8m1/COPIED_SCRIPTS.json changed (arm P, lines, receipts, scratch). ENG8H-F4 text: GPU step ('),
        "subs": COMMON + SCRIPTS + ARM + [
            ('RECEIPTS = {"H3": "artifacts/eng8m1/build/BUILD_P.json"}', 'RECEIPTS = {"P": "artifacts/eng8m1/build/BUILD_P.json"}'),
            ('pkg_for("H3")', 'pkg_for("P")'), ('"gpu_P", "H3", "--budget"', '"gpu_P", "P", "--budget"'),
            ("dropped and the xent_P line added)", "dropped and the xent_H3 line added)"),
            ("compared per test ID\n  with Build F's series artifacts/eng8h_f1/suite/gpu_F (T22).",
             "read per test ID\n  against artifacts/eng8m1/EXPECTED_P.json (M4's pass rule, lane gpu)."),
        ],
    },
    "gpu_verdict": {
        "head": ('"""ENG8H-F4 GPU verdicts (', '"""ENG8-M1 M5 GPU verdicts: scripts/eng8hf4_gpu_verdict.py with the literals in '
                 'artifacts/eng8m1/COPIED_SCRIPTS.json changed (arm P lines, receipts). ENG8H-F4 text: GPU verdicts ('),
        "subs": COMMON + SCRIPTS + ARM + [
            ("dropped and the xent_P verdict added)", "dropped and the xent_H3 verdict added)"),
            ("The suite compare is scripts/eng8m1_compare.py artifacts/eng8h_f1/suite/gpu_F artifacts/eng8m1/suite/gpu_P\n... --gate --lane gpu.",
             "The suite reading is scripts/eng8m1_classify.py --lanes gpu against artifacts/eng8m1/EXPECTED_P.json."),
        ],
    },
    "lease_side": {
        "head": ('"""ENG8H-F4 (Build H3;', '"""ENG8-M1 M5 lease side: scripts/eng8hf4_lease_side.py with the literals in '
                 'artifacts/eng8m1/COPIED_SCRIPTS.json changed (lines, receipts, scratch). ENG8H-F4 text: (Build H3;'),
        "subs": COMMON + SCRIPTS + ARM,
    },
}


def main():
    out = {"rule": "copies of the seven ENG8H-F4 tools with literals changed; each changed line by file:line (old -> new)",
           "census_pattern": PAT.pattern, "files": {}}
    for key, spec in FILES.items():
        src = os.path.join(ROOT, f"scripts/eng8hf4_{key}.py")
        dst = os.path.join(ROOT, f"scripts/eng8m1_{key}.py")
        text = open(src).read()
        head_old, head_new = spec["head"]
        assert text.startswith(head_old), (key, text[:80])
        body = text[len(head_old):]
        unused = []
        for a, b in spec["subs"]:
            if a not in body:
                unused.append(a)
            body = body.replace(a, b)
        new = head_new + body
        with open(dst, "w") as f:
            f.write(new)
        os.chmod(dst, os.stat(src).st_mode & 0o777)
        a_lines, b_lines = text.splitlines(), new.splitlines()
        changes = []
        sm = difflib.SequenceMatcher(a=a_lines, b=b_lines, autojunk=False)
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag == "equal":
                continue
            changes.append({"src_lines": f"scripts/eng8hf4_{key}.py:{i1 + 1}-{i2}", "dst_lines": f"scripts/eng8m1_{key}.py:{j1 + 1}-{j2}",
                            "old": a_lines[i1:i2], "new": b_lines[j1:j2]})
        census_src = sum(1 for l in a_lines if PAT.search(l))
        left = [f"scripts/eng8m1_{key}.py:{i + 1}: {l}" for i, l in enumerate(b_lines) if PAT.search(l)]
        out["files"][f"scripts/eng8m1_{key}.py"] = {
            "source": f"scripts/eng8hf4_{key}.py", "line_count_src": len(a_lines), "line_count_dst": len(b_lines),
            "census_hits_src": census_src, "unused_substitutions": unused, "changes": changes,
            "census_hits_left_in_copy": left}
        print(key, "census", census_src, "changes", len(changes), "unused", unused, "left", len(left))
    with open(os.path.join(ROOT, "artifacts/eng8m1/COPIED_SCRIPTS.json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
