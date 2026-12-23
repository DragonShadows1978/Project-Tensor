"""ENG9A-F1 GF6: scripts/eng9a_f1_mutants.py's cmd_build split into steps so each call stays under the tool's 600 s cap."""
# Prior art: none beyond scripts/eng9a_f1_mutants.py (this repo); no prior art known to me.
import hashlib
import json
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import eng9a_f1_mutants as m  # noqa: E402

PARTIAL = os.path.join(m.OUT, "MUTANT_BUILDS.partial.json")


def load():
    if os.path.exists(PARTIAL):
        return json.load(open(PARTIAL))
    f_text = {f: open(os.path.join(m.F_SRC, f)).read() for f in (m.CPP, m.BND)}
    return {"source": m.SRC, "build_dir": m.BUILD, "driver": "artifacts/eng9a_f1/mutants/stepwise_build.py",
            "F_sha256": {f: hashlib.sha256(t.encode()).hexdigest() for f, t in f_text.items()}, "builds": {}}


def main():
    step = sys.argv[1]
    if not os.path.exists(m.SRC):
        shutil.copytree(m.F_SRC, m.SRC, ignore=shutil.ignore_patterns("*.so", "__pycache__"))
    f_text = {f: open(os.path.join(m.F_SRC, f)).read() for f in (m.CPP, m.BND)}
    os.makedirs(m.OUT, exist_ok=True)
    rec = load()
    for f, t in f_text.items():
        if open(os.path.join(m.SRC, f)).read() != t:
            open(os.path.join(m.SRC, f), "w").write(t)
    if step in ("control", "restored"):
        rec["builds"][step] = {"module_sha256": m.build(step),
                               "source_sha256": {f: m.sha(os.path.join(m.SRC, f)) for f in f_text}}
    elif step in m.MUTANTS:
        spec = m.MUTANTS[step]
        target = os.path.join(m.SRC, spec["file"])
        open(target, "w").write(m.mutate(f_text[spec["file"]], spec["edits"]))
        with open(os.path.join(m.OUT, f"{step}.diff"), "w") as fh:
            fh.write(subprocess.run(["diff", "-u", os.path.join(m.F_SRC, spec["file"]), target],
                                    capture_output=True, text=True).stdout)
        rec["builds"][step] = {"what": spec["what"], "file": spec["file"], "source_sha256": m.sha(target),
                               "module_sha256": m.build(step), "diff": f"artifacts/eng9a_f1/mutants/{step}.diff"}
        open(target, "w").write(f_text[spec["file"]])
    elif step == "finalize":
        rec["restored_equals_control"] = rec["builds"]["restored"]["module_sha256"] == \
            rec["builds"]["control"]["module_sha256"]
        rec["restored_sources_equal_F"] = rec["builds"]["restored"]["source_sha256"] == rec["F_sha256"]
        json.dump(rec, open(os.path.join(m.OUT, "MUTANT_BUILDS.json"), "w"), indent=1)
        print(json.dumps({k: v["module_sha256"][:12] for k, v in rec["builds"].items()}),
              rec["restored_equals_control"], rec["restored_sources_equal_F"])
        return
    json.dump(rec, open(PARTIAL, "w"), indent=1)
    print(step, rec["builds"][step]["module_sha256"], flush=True)


if __name__ == "__main__":
    main()
