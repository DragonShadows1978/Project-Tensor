"""ENG8-M1 r2 literal copies of round 1's tools -> scripts/eng8m1r2_*.py + artifacts/eng8m1/r2/COPIED_SCRIPTS.json."""
import difflib
import json
import os
import re
import sys

ROOT = sys.argv[1]
PAT = re.compile(r"eng8m1|BASE|_P\b|\"P\"")
KEEP = "artifacts/eng8m1/build/BUILD_P.json"
TOOLS = ["suite", "compare", "classify", "gpu_line", "gpu_step", "gpu_verdict", "lease_side"]
ROLE = {"suite": "suite runner", "compare": "plain compare", "classify": "classifier", "gpu_line": "staged GPU lines",
        "gpu_step": "GPU step", "gpu_verdict": "GPU verdicts", "lease_side": "lease side"}


def generic(s, unused):
    def lit(a, b):
        if a not in s:
            unused.append(a)
        return s.replace(a, b)

    def rx(p, b):
        n = re.subn(p, b, s)
        if n[1] == 0:
            unused.append("re:" + p)
        return n[0]
    s = lit(KEEP, "\0KEEP\0") if KEEP in s else s
    s = s.replace("artifacts/eng8m1/", "artifacts/eng8m1/r2/")
    s = s.replace("/tmp/eng8m1s_", "/tmp/eng8m1r2_")
    s = s.replace("\0KEEP\0", KEEP)
    s = re.sub(r"scripts/eng8m1_", "scripts/eng8m1r2_", s)
    s = re.sub(r"\beng8m1_(suite|compare|classify|gpu_line|gpu_step|gpu_verdict|lease_side)", r"eng8m1r2_\1", s)
    s = s.replace("logs/eng8m1_gpu_", "logs/eng8m1r2_gpu_")
    s = s.replace("eng8m1-", "eng8m1r2-")
    s = re.sub(r"\b(gh5|xent)_P(?![0-9A-Za-z])", r"\1_P2", s)
    s = re.sub(r"\bgpu_P(?![0-9A-Za-z])", "gpu_P2", s)
    s = re.sub(r"\b(cpu99|cpuempty)_P(?![0-9A-Za-z])", r"\1_P2", s)
    s = re.sub(r"\bEXPECTED_P(?![0-9A-Za-z])", "EXPECTED_P2", s)
    return s


EXTRA = {
    "suite": [
        ('BASE = "b966fce66"', 'BASE = "1c4594080"'),
        ('f"artifacts/eng8m1/build/BUILD_{arm}.json"', '"artifacts/eng8m1/build/BUILD_P.json"'),
        ('os.path.join(ROOT, "tensor_cuda/build-eng8h", arm, "module", SO)', 'os.path.join(ROOT, "tensor_cuda/build-eng8h", "P", "module", SO)'),
        ("""if re.search(r'(artifacts["\\' /,)]+)' + re.escape(d) + r'\\b', text) or re.search(r'["\\']' + re.escape(d) + r'["\\']', text):""",
         """if d == "narrowf2" or re.search(r'(artifacts["\\' /,)]+)' + re.escape(d) + r'\\b', text) or re.search(r'["\\']' + re.escape(d) + r'["\\']', text):"""),
        ("""TREE_RULE = "artifacts/<d> is included when a tracked test file (tensor_cuda/tests, tests) names it after 'artifacts'\"""",
         """TREE_RULE = "artifacts/<d> is included when a tracked test file (tensor_cuda/tests, tests) names it after 'artifacts'; artifacts/narrowf2 is also always included (scripts/narrowi1_models.py:329 reads artifacts/narrowf2/gpu/<line>/VERDICT.json; ENG8-M1 round 1 M4: six test_g5_model_gpu_fit rows failed without it)\""""),
    ],
    "gpu_line": [('"tree", "P"]', '"tree", "P2"]'), ('/tmp/eng8m1r2_tree_P"', '/tmp/eng8m1r2_tree_P2"')],
    "gpu_step": [('"gpu_P2", "P", "--budget"', '"gpu_P2", "P2", "--budget"')],
    "classify": [('"artifacts/eng8m1", default', '"artifacts/eng8m1/r2/", default')],
}
# the suite/classify/gpu_line extras that must run BEFORE or AFTER the generic pass
PRE = {"suite": {0, 1, 2, 3, 4}}  # BASE and the arm-literal edits are applied before the generic pass
POST = {"gpu_line", "gpu_step", "classify"}


def main():
    out = {"rule": "copies of round 1's seven tools (scripts/eng8m1_*.py) with literals changed; each changed line by file:line (old -> new)",
           "census_pattern_L08": PAT.pattern, "files": {}}
    for key in TOOLS:
        src = os.path.join(ROOT, f"scripts/eng8m1_{key}.py")
        dst = os.path.join(ROOT, f"scripts/eng8m1r2_{key}.py")
        text = open(src).read()
        assert text.startswith('"""ENG8-M1 ')
        unused = []
        body = text
        if key in PRE:
            for i, (a, b) in enumerate(EXTRA[key]):
                if a not in body:
                    unused.append(a)
                body = body.replace(a, b)
        # keep the original docstring opening, add the r2 lead in front
        body = generic(body, unused)
        if key in POST:
            for a, b in EXTRA[key]:
                if a not in body:
                    unused.append(a)
                body = body.replace(a, b)
        lead = f'"""ENG8-M1 r2 {ROLE[key]} (arm P2): scripts/eng8m1_{key}.py with the literals in artifacts/eng8m1/r2/COPIED_SCRIPTS.json changed (BASE, arm P2, receipts, scratch, labels). Round 1 text: '
        new = lead + body[len('"""'):]
        with open(dst, "w") as f:
            f.write(new)
        os.chmod(dst, os.stat(src).st_mode & 0o777)
        a_lines, b_lines = text.splitlines(), new.splitlines()
        assert len(a_lines) == len(b_lines), (key, len(a_lines), len(b_lines))
        changes = []
        sm = difflib.SequenceMatcher(a=a_lines, b=b_lines, autojunk=False)
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag == "equal":
                continue
            changes.append({"src_lines": f"scripts/eng8m1_{key}.py:{i1 + 1}-{i2}", "dst_lines": f"scripts/eng8m1r2_{key}.py:{j1 + 1}-{j2}",
                            "old": a_lines[i1:i2], "new": b_lines[j1:j2]})
        census_src = [f"scripts/eng8m1_{key}.py:{i + 1}" for i, l in enumerate(a_lines) if PAT.search(l)]
        census_dst = [f"scripts/eng8m1r2_{key}.py:{i + 1}" for i, l in enumerate(b_lines) if PAT.search(l)]
        out["files"][f"scripts/eng8m1r2_{key}.py"] = {
            "source": f"scripts/eng8m1_{key}.py", "line_count_src": len(a_lines), "line_count_dst": len(b_lines),
            "census_hits_src_count": len(census_src), "census_hits_src_lines": census_src,
            "census_hits_dst_count": len(census_dst), "census_hits_dst_lines": census_dst,
            "unused_substitutions": unused, "changed_hunks": len(changes), "changes": changes}
        print(key, "census src", len(census_src), "dst", len(census_dst), "hunks", len(changes), "unused", unused)
    with open(os.path.join(ROOT, "artifacts/eng8m1/r2/COPIED_SCRIPTS.json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
