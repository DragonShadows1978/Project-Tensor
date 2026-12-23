"""ENG9-B GB5 (Part B3): the SP4G-PIN2 merge removed exactly four test IDs; every other SP4G ID keeps its outcome; the
four lab files are AST-identical to the removed functions.

  python3 -B -P scripts/eng9b_gb5.py      -> artifacts/eng9b/GB5.json

Inputs: artifacts/eng9b/suite/gb5_S6/outcomes.json (git archive of 6f23891f7) and gb5_B (git archive of b64eeb39d),
both run by scripts/eng9b_suite.py with the same engine and tc_signal modules; the test files read with git show.

Prior art: Python's ast module (ast.dump comparison, as SP4G-PIN2's G1_G4_AST.json). No other prior art known to me.
"""
import ast
import json
import os
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "artifacts/eng9b")
OLD, NEW = "6f23891f7", "b64eeb39d"
GONE = {"a3": "test_a3_registration_preservation_and_real_prefix_geometry",
        "a4": "test_a4_registration_preservation_and_transitive_gate",
        "a5": "test_a5_propagation_ungated_and_registration_preserved",
        "a6": "test_a6_registration_preserved_and_literal_bound_failures_reported"}


def show(commit, path):
    return subprocess.run(["git", "-C", ROOT, "show", f"{commit}:{path}"], capture_output=True, text=True,
                          check=True).stdout


def fn(src, name):
    for n in ast.walk(ast.parse(src)):
        if isinstance(n, ast.FunctionDef) and n.name == name:
            return n
    return None


def main():
    o = json.load(open(os.path.join(OUT, "suite/gb5_S6/outcomes.json")))
    n = json.load(open(os.path.join(OUT, "suite/gb5_B/outcomes.json")))
    a, b = o["outcomes"], n["outcomes"]
    gone_ids = {f"tensor_cuda/tests/test_apa_sp4g_{k}.py::{v}" for k, v in GONE.items()}
    only_old = sorted(set(a) - set(b))
    only_new = sorted(set(b) - set(a))
    changed = sorted(k for k in set(a) & set(b) if a[k] != b[k])
    ast_rows = []
    for k, name in GONE.items():
        old = fn(show(OLD, f"tensor_cuda/tests/test_apa_sp4g_{k}.py"), name)
        newt = fn(show(NEW, f"tensor_cuda/tests/test_apa_sp4g_{k}.py"), name)
        lab = fn(show(NEW, f"artifacts/apa_sp4g/lab_test_test_apa_sp4g_{k}.py"), name)
        ast_rows.append({"file": k, "function": name, "removed_from_test_file": old is not None and newt is None,
                         "lab_has_it": lab is not None,
                         "ast_identical": old is not None and lab is not None and ast.dump(old) == ast.dump(lab)})
    checks = {
        "only_in_6f23891f7_is_exactly_the_four": set(only_old) == gone_ids,
        "nothing_only_in_b64eeb39d": not only_new,
        "every_other_id_keeps_its_outcome": not changed,
        "collection_drops_by_4": len(a) - len(b) == 4,
        "no_collection_errors": not o["collection_errors"] and not n["collection_errors"],
        "lab_files_ast_identical": all(r["removed_from_test_file"] and r["ast_identical"] for r in ast_rows),
        "same_modules": o["modules"] == n["modules"],
    }
    rec = {"gate": "GB5", "verdict": "PASS" if all(checks.values()) else "FAIL", "checks": checks,
           "ids_6f23891f7": len(a), "ids_b64eeb39d": len(b), "only_in_6f23891f7": only_old,
           "outcome_of_removed_at_6f23891f7": {k: a.get(k) for k in only_old}, "only_in_b64eeb39d": only_new,
           "changed_outcomes": changed, "counts_6f23891f7": o["counts"], "counts_b64eeb39d": n["counts"],
           "ast": ast_rows, "modules": n["modules"],
           "note": "clean-export layout (git archive trees): 43 SP4G IDs fail on both commits, the export-dependent "
                   "failures S0-B recorded as O2; in the worktree layout S0-B measured 103 passed and the 4 failed"}
    json.dump(rec, open(os.path.join(OUT, "GB5.json"), "w"), indent=1)
    print("GB5", rec["verdict"], checks, "removed:", rec["outcome_of_removed_at_6f23891f7"])


if __name__ == "__main__":
    main()
