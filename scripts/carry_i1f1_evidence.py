"""CARRY-I1-F1 census, per-ID CPU gates, mutant and audit receipts."""
# Project-Tensor CARRY-I1 (2026), scripts/carry_i1_suite.py:103-140,198-230 and its audit helpers.
# Mutation testing (1978), xUnit Test Patterns (2007), FIPS 180-4 (2015). unverified — lead to check.
import collections
import difflib
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

os.environ.setdefault("CARRY_I1_ROUND", "f1")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import carry_i1_suite as suite
from carry_i1_build import ART, ENTRY, PRODUCT, ROOT, ROUND1, TMP, archive, check, floors, new_files, now, save, sha
from carry_i1_gpu_line import DENSE, MANIFEST, preflight
from carry_i1_gpu_verdict import verify
from carry_i1_host import require
from carry_i1_suite import DISPATCH, RULE, checked_tree, comparisons, product_change, read, receipt

START = "be8a4a8df"
PACKAGE = "tensor_cuda/tensor_cuda"
E_MODULE = "f839953f84cc505a394ca8c8e2b12e3a06ba817ad820edc4283a7851fb73739d"
MARKER = "CARRYI1F1_MUTANT_LINE mS3"
SCRIPTS = tuple(f"scripts/carry_i1_{n}.py" for n in ("build", "gpu_line", "gpu_step", "gpu_verdict", "host", "suite"))
PREEXISTING = ["!! logs/carry_i1_r1.log", "!! logs/carry_i1_r2.log"]
PREFIXES = ("CARRYI1_K2 ", "CARRYI1_K3 ", "CARRYI1_STORAGE ")
COUNTS = {"K2": 26, "K3": 18, "K6_CLEAN_EXPORT": 44}
GREP_ENTRY = 'grep -rn "_dense_sp\\|apa_selective_attention_sp" tensor_cuda/tensor_cuda'
GREP_L197 = 'grep -rn "def apa_selective_attention_sp" tensor_cuda/tensor_cuda'
GREP_L58 = 'grep -rn "CUDA_VISIBLE_DEVICES" tensor_cuda/tensor_cuda tensor_cuda/tests scripts'
GREP_NATIVE = ('grep -rnE "apa_sp1_1_baseline_diagnostics|apa_sp2_scores|apa_sp2_baseline_thresholds|apa_spo2_dump|'
               '_spo2\\.[a-z0-9_]+\\(" tensor_cuda/tensor_cuda --include=*.py')
GREP_BINDING = 'grep -nE "m\\.def\\(\\"(apa_selective_attention_sp|apa_sp1_1_|apa_sp2_)" tensor_cuda/src/bindings.cpp'
ENTRIES = [
    dict(entry="apa_selective_attention_sp", sites=["apa_sp2.py: def", "__init__.py: export"], dense_native="_C.apa_selective_attention_sp_epsilon through _dense_sp",
         guard="R-F1: _check_dense_carry() after the PackedSpKeys return, before the packed-margin check and _dense_sp"),
    dict(entry="quantize_sp2_keys", sites=["apa_sp2.py: def"], dense_native="none (builds the dense key tensor)",
         guard="Round 1: resolve_storage and packed_ineligible_reason in apa_packed.py call _check_dense_carry()"),
    dict(entry="_dense_sp", sites=["apa_sp2.py: def and one call"], dense_native="_C.apa_selective_attention_sp_epsilon",
         guard="Private. Its only caller in the package is apa_selective_attention_sp, behind R-F1"),
    dict(entry="_C.apa_selective_attention_sp, _C.apa_selective_attention_sp_epsilon, _C.apa_sp1_1_baseline_diagnostics, "
               "_C.apa_sp2_scores, _C.apa_sp2_baseline_thresholds", sites=["bindings.cpp"], dense_native="themselves",
         guard="none", out_of_scope="R-C5: raw natives and baseline paths"),
    dict(entry="_C.apa_selective_attention_sp_d1 and _C.apa_spo2_dump", sites=["__init__.py: _apa_spo2_entry, _spo2.run"],
         dense_native="_spo2.run", guard="none", out_of_scope="R-C5: D1 and dump paths"),
    dict(entry="_C.apa_selective_attention_sp_d1_packed", sites=["__init__.py: _apa_spq4_entry"],
         dense_native="none (packed keys)", guard="none", out_of_scope="R-C5: raw _spo2 packed default"),
    dict(entry="ApaDecodeSession", sites=["apa_decode_session.py"], dense_native="none (session-owned packed keys)",
         guard="none", out_of_scope="R-C5: session"),
    dict(entry="EB2b, EB3 and EB4 entries", sites=["__init__.py: eb2b_run, eb3_run, eb4_run"],
         dense_native="none (packed keys)", guard="none", out_of_scope="R-C5: EB entries"),
]


def shell(command, cwd=ROOT):
    r = subprocess.run(["bash", "-c", command], cwd=cwd, capture_output=True, text=True)
    require(r.returncode in (0, 1) and not r.stderr, f"{command} rc {r.returncode} {r.stderr[-300:]}")
    return dict(command=command, exit=r.returncode, hits=r.stdout.splitlines())


def git(*args):
    return subprocess.check_output(["git", "--no-optional-locks", *args], cwd=ROOT, text=True)


class PerId(suite.Reports):
    def __init__(self):
        super().__init__()
        self.records = {}

    def pytest_runtest_logreport(self, report):
        super().pytest_runtest_logreport(report)
        row = self.records.setdefault(report.nodeid, dict(message="", rows=[], markers=[]))
        if report.when == "call":
            row["rows"] = [json.loads(s.split(p, 1)[1]) for s in report.capstdout.splitlines() for p in PREFIXES
                           if s.startswith(p)]
            row["markers"] = [s for s in report.capstderr.splitlines() if "_MUTANT_LINE " in s]
        if report.failed or report.skipped:
            crash = getattr(report.longrepr, "reprcrash", None)
            row["message"] = str(crash.message if crash else report.longrepr)[:600]

    def finish(self, rc):
        records = {k: dict(outcome=self.ids.get(k), **v) for k, v in self.records.items()}
        return dict(super().finish(rc), records=records)


def worker(root, temp, output, engine, *targets):
    suite.Reports = PerId
    save(output, suite.run_pytest(Path(root), Path(temp), list(targets), [], engine == "engine"))


def per_id(name, root, targets, engine, **extra):
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "99" and os.environ.get("TMPDIR") == str(TMP), "CPU environment")
    require(not {"APA_P1D_SRC", "CARRYI1_MUTANT", "TC_APA_SP_CARRY"} & set(os.environ), "unexpected variable")
    scratch = TMP / "runs" / name
    scratch.mkdir(parents=True)
    cmd = ["timeout", "550s", "nice", "-n", "19", "python3", "-B", "-P", str(Path(__file__).resolve()), "worker",
           str(root), str(scratch / "pytest"), str(scratch / "outcomes.json"), "engine" if engine else "source", *targets]
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", **extra)
    start = now()
    r = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, errors="replace")
    (scratch / "process.log").write_text(r.stdout + r.stderr)
    require(r.returncode == 0, f"{name} worker exit {r.returncode} {r.stderr[-600:]}")
    rep = read(scratch / "outcomes.json")
    rep.update(command=cmd, environment=extra, start=start, end=now(), visibility="99", root=str(root),
               log=str(scratch / "process.log"), log_sha256=sha(scratch / "process.log"))
    return rep


def expected_ids(files):
    return {i for i in read(ROUND1 / "EXPECTED_CHANGES.json")["only_new_ids"] if i.split("::")[0] in files}


def judge_unit(rep, gate):
    want = expected_ids(rep["files"])
    got = {k: v["outcome"] for k, v in rep["records"].items()}
    ok = (len(want) == COUNTS[gate] and set(got) == want and set(got.values()) == {"passed"}
          and not any(v["message"] for v in rep["records"].values()) and rep["module_sha256"] == E_MODULE)
    if gate != "K3":
        for n, i in enumerate(DENSE):
            rows = rep["records"][i]["rows"] if i in got else []
            ok = ok and len(rows) == 1 and rows[0]["calls"] == [] and "TC_APA_SP_CARRY" in (rows[0]["error"] or "")
    return "PASS" if ok else "RED"


def unit(gate):
    files = {"K2": [DISPATCH], "K3": [RULE], "K6_CLEAN_EXPORT": [DISPATCH, RULE]}[gate]
    root = checked_tree("E")
    rep = per_id(gate, root, files, True)
    rep.update(gate=gate, files=files, tree_receipt=receipt("TREE", "E").name,
               tree_receipt_sha256=sha(receipt("TREE", "E")))
    rep["verdict"] = judge_unit(rep, gate)
    if gate == "K6_CLEAN_EXPORT":
        live = per_id("K6_WORKTREE", ROOT, files, False)
        rep["worktree"] = {k: live[k] for k in ("command", "counts", "outcomes", "root", "log_sha256")}
        rep["worktree_outcomes_equal"] = live["outcomes"] == rep["outcomes"]
        if not rep["worktree_outcomes_equal"]:
            rep["verdict"] = "RED"
    save(ART / f"{gate}.json", rep)
    print(ART / f"{gate}.json", rep["verdict"], rep["counts"], rep.get("worktree", {}).get("counts"))
    return int(rep["verdict"] != "PASS")


def k0():
    head = git("rev-parse", "HEAD").strip()
    require(git("rev-parse", START).strip() == head, "start commit")
    root = TMP / "k0_start"
    info = archive(root, "k0_start", [PACKAGE, "tensor_cuda/src/bindings.cpp", "tensor_cuda/tests", "artifacts/apa_p1d",
                                      "scripts", "pyproject.toml"], [], head)
    census = {k: shell(c, root) for k, c in (("dense_entries", GREP_ENTRY), ("L197", GREP_L197), ("natives", GREP_NATIVE),
                                            ("bindings", GREP_BINDING), ("L58", GREP_L58))}
    old = (ROUND1 / "L58_CENSUS.txt").read_text().splitlines()
    fresh = census.pop("L58")
    l58 = dict(command=GREP_L58, start_lines=len(fresh["hits"]), round1_lines=len(old),
               added_since_round1=sorted(set(fresh["hits"]) - set(old)), absent_since_round1=sorted(set(old) - set(fresh["hits"])))
    rep = per_id("K0_START", root, DENSE, False)
    instances = {k: dict(outcome=v["outcome"], message=v["message"], calls=[c[0] for c in v["rows"][0]["calls"]],
                         route=v["rows"][0]["route"]) for k, v in rep["records"].items()}
    ok = (set(instances) == set(DENSE) and all(v["outcome"] == "failed" and v["calls"] == ["dense_epsilon"]
                                               for v in instances.values())
          and len(census["L197"]["hits"]) == 1 and len(census["dense_entries"]["hits"]) == 9)
    save(ART / "K0.json", dict(gate="K0", time=now(), start_commit=head, archive=info, census=census, entries=ENTRIES,
                              L55_instances=instances, L55_command=rep["command"], L58=l58,
                              verdict="PASS" if ok else "RED"))
    print(ART / "K0.json", ok, {k: len(v["hits"]) for k, v in census.items()}, collections.Counter(
        (v["outcome"], *v["calls"]) for v in instances.values()), l58["start_lines"], l58["round1_lines"],
        len(l58["added_since_round1"]), len(l58["absent_since_round1"]))
    return int(not ok)


def k1():
    build = check("E")
    info = read(receipt("TREE", "E"))
    root = checked_tree("E")
    before, after = (info["product_change"][ENTRY][k] for k in ("before", "after"))
    changed = {p: pin for p, pin in info["overlay"].items() if pin["before"] != pin["after"]}
    modules = dict(build=sha(build["module"]), export=sha(root / build["module_rel"]))
    ok = (build["module_sha256"] == E_MODULE and set(modules.values()) == {E_MODULE}
          and before == build["tree_sha256"][ENTRY] and product_change(info) == {ENTRY: after}
          and {p for p in changed if p.startswith("tensor_cuda/")} == {ENTRY})
    save(ART / "K1.json", dict(gate="K1", time=now(), build_receipt="artifacts/carry_i1/BUILD_E.json",
                              build_receipt_sha256=sha(ROUND1 / "BUILD_E.json"), module_sha256=modules,
                              export=str(root), export_base=info["base"], python_change={ENTRY: dict(before=before, after=after)},
                              native_sources_equal_build=True, changed_in_overlay=changed, verdict="PASS" if ok else "RED"))
    print(ART / "K1.json", ok, modules, sorted(changed))
    return int(not ok)


def mutant():
    root = checked_tree("E")
    copy = TMP / "mS3" / PACKAGE
    copy.mkdir(parents=True)
    for p in sorted((root / PACKAGE).glob("*.py")):
        shutil.copyfile(p, copy / p.name)
        require(sha(p) == sha(copy / p.name), str(p))
    target = copy / Path(ENTRY).name
    lines = target.read_text().splitlines(keepends=True)
    hits = [i for i, s in enumerate(lines) if s == "    _check_dense_carry()\n"]
    require(len(hits) == 1, f"anchor {hits}")
    new = f'    print("{MARKER}", file=__import__("sys").stderr, flush=True)\n'
    pins = dict(before_sha256=sha(target), line=hits[0] + 1, old=lines[hits[0]], new=new)
    lines[hits[0]] = new
    target.write_text("".join(lines))
    pins["after_sha256"] = sha(target)
    killer = f"{DISPATCH}::test_dispatch[dense-row-1]"
    controls = [f"{DISPATCH}::test_dispatch[dense-{v}-1]" for v in ("unset", "empty", "split")]
    rep = per_id("K8_mS3", root, [killer, *controls], False, APA_P1D_SRC=str(copy))
    row = rep["records"][killer]
    control = read(ART / "K2.json")["records"][killer]["outcome"]
    ok = (control == "passed" and row["outcome"] == "failed" and row["markers"] == [MARKER]
          and "selector refusal must precede native calls" in row["message"]
          and [c[0] for c in row["rows"][0]["calls"]] == ["dense_epsilon"]
          and all(rep["records"][c]["outcome"] == "passed" for c in controls))
    save(ART / "K8.json", dict(gate="K8", time=now(), mutant="mS3", copy=str(target), edit=pins, killer=killer,
                              clean_control=control, killed=ok, records=rep["records"], command=rep["command"],
                              environment=rep["environment"], log=rep["log"], log_sha256=rep["log_sha256"],
                              round1_mutants="Stand as recorded in artifacts/carry_i1/MUTANTS.json. Not re-run.",
                              verdict="PASS" if ok else "RED"))
    print(ART / "K8.json", "KILLED" if ok else "RED", row["message"][:120], row["markers"])
    return int(not ok)


def edits():
    rows = {}
    for p in (*SCRIPTS, ENTRY):
        a, b = git("show", f"{START}:{p}"), (ROOT / p).read_text()
        old, new = a.splitlines(), b.splitlines()
        changes = [dict(op=k, before_line=i + 1, before=old[i:j], after_line=u + 1, after=new[u:v])
                   for k, i, j, u, v in difflib.SequenceMatcher(None, old, new, autojunk=False).get_opcodes() if k != "equal"]
        blob = subprocess.check_output(["git", "--no-optional-locks", "show", f"{START}:{p}"], cwd=ROOT)
        rows[p] = dict(before_sha256=hashlib.sha256(blob).hexdigest(), after_sha256=sha(ROOT / p),
                       removed=sum(len(c["before"]) for c in changes), added=sum(len(c["after"]) for c in changes), changes=changes)
    changed = git("diff", "--name-only", START).split()
    require(set(changed) == set(rows), f"unlisted edit {changed}")
    save(ART / "EDITED_FILES.json", dict(base=START, time=now(), files=rows))
    print(ART / "EDITED_FILES.json", {p: (r["removed"], r["added"]) for p, r in rows.items()})


def lease_merge():
    lines = read(MANIFEST)["order"]
    parts = [read(p) for p in sorted((TMP / "lease_side").glob("part_*.json"))]
    rows = {k: v for p in parts for k, v in p["rows"].items()}
    require(sum(len(p["rows"]) for p in parts) == len(rows) and set(rows) == set(lines), "lease rows")
    summary = {}
    for n in lines:
        p = TMP / "lease_side" / n / "results" / n / "RESULT.json"
        r = read(p) if p.exists() else {}
        summary[n] = dict(exit=rows[n]["exit"], status=rows[n]["status"], step_verdict=r.get("verdict"),
                          peak_host_bytes=r.get("peak_host_bytes"),
                          suite_counts={a: x["counts"] for a, x in r.get("runs", {}).items()},
                          dense_rows={t: r["runs"]["E"]["outcomes"].get(t) for t in DENSE} if DISPATCH in
                          str(r.get("runs", {}).get("E", {}).get("args")) else None)
    save(ART / "LEASE_SIDE.json", dict(method=parts[0]["method"], round1_scratch="read-only binds",
                                      rows={n: rows[n] for n in lines}, summary=summary, device_run=False))
    print(ART / "LEASE_SIDE.json", len(rows), collections.Counter((s["exit"], s["status"], s["step_verdict"])
                                                               for s in summary.values()))


def validate():
    out = {g: dict(stated=read(ART / f"{g}.json")["verdict"], recomputed=judge_unit(read(ART / f"{g}.json"), g))
           for g in COUNTS}
    k6 = read(ART / "K6.json")
    b, e = ({k: v[i] for k, v in k6["per_id"].items() if v[i] is not None} for i in (0, 1))
    for t, attempts in k6["retries"].items():
        if any(set(x) == {t} and x == y for x, y in attempts):
            e[t] = b[t]
    again = comparisons(b, e, True, read(ROUND1 / "EXPECTED_CHANGES.json"))
    raw = {a: dict(collections.ChainMap(*(read(receipt("K6", a, "_" + g))["outcomes"] for g in ("core", "signal")))) for a in "BE"}
    out["K6"] = dict(stated=k6["verdict"], recomputed="PASS" if again["pass"] and again == k6["final"] else "RED",
                     per_id_equals_suite_receipts=raw["B"] == {k: v[0] for k, v in k6["per_id"].items() if v[0] is not None}
                     and raw["E"] == {k: v[1] for k, v in k6["per_id"].items() if v[1] is not None},
                     existing_ids=again["base_count"], after_ids=again["after_count"], differences=len(again["differences"]),
                     lost=len(again["lost"]), new_ids=len(again["additional_ids"]), new_not_passed=len(again["bad_new"]))
    prior = dict(collections.ChainMap(*(read(ROUND1 / f"K6_E_r1_{g}.json")["outcomes"] for g in ("core", "signal"))))
    moved = {k: [prior.get(k), raw["E"].get(k)] for k in sorted({*prior, *raw["E"]}) if prior.get(k) != raw["E"].get(k)}
    out["L186"] = dict(changed_against_round1_E=moved, expected=set(moved) == set(DENSE)
                       and all(v == ["failed", "passed"] for v in moved.values()))
    ok = (all(r["stated"] == r["recomputed"] == "PASS" for g, r in out.items() if g != "L186")
          and out["K6"]["per_id_equals_suite_receipts"] and out["L186"]["expected"])
    save(ART / "VALIDATION.json", dict(time=now(), gates=out, verdict="PASS" if ok else "RED"))
    print(json.dumps(out, indent=1), "PASS" if ok else "RED")
    return int(not ok)


def audit():
    manifest = read(MANIFEST)
    fixtures, dry = read(ART / "VERDICT_FIXTURES.json"), read(ART / "DRY_RUNS.json")
    require(set(manifest["lines"]) == set(fixtures["lines"]) == set(dry) and len(dry) == 21, "line sets")
    for n, spec in manifest["lines"].items():
        require(preflight(n) == spec and dry[n] == dict(exit=78, verdict="PASS"), n)
        require(verify(n, spec, fixtures["lines"][n]["accepted_fixture"])["verdict"] == "PASS", n)
    old = read(ROUND1 / "GPU_LINES.json")["lines"]
    for n, spec in old.items():
        new = manifest["lines"][n + "_f1"]
        for k in ("kind", "cases", "mutant", "files", "builds", "min", "max", "margin", "timeout", "module_sha256"):
            require(spec.get(k) == new.get(k), f"{n} {k}")
    require(not git("diff", "--name-only", START, "--", "artifacts", "orders", "docs", "tensor_cuda/tests", "tests",
                    "tensor_cuda/CHANGELOG.md"), "protected edit")
    require(not git("diff", "--check"), "whitespace")
    require(not list(TMP.glob("*.tar")), "tar left")
    names = {p.stem for p in (ROOT / "scripts").glob("carry_i1*.py")}
    require(not names & sys.stdlib_module_names, "L109")
    files = [p for p in sorted(ART.rglob("*")) if p.is_file()]
    private = [str(p) for p in [*files, *(ROOT / s for s in SCRIPTS), Path(__file__)]
               if re.search("/" + "home/|/" + "Users/", p.read_text(errors="replace"))]
    require(not private, f"home paths {private}")
    allowed = {*SCRIPTS, ENTRY, os.path.relpath(__file__, ROOT)}
    out = ART / "K9.json"
    with out.open("x") as stream:
        status = git("status", "--porcelain", "--ignored").splitlines()
        full = git("status", "--porcelain", "-uall", "--ignored").splitlines()
        outside = [s for s in full if s not in PREEXISTING and s[3:] not in allowed
                   and not s[3:].startswith("artifacts/carry_i1_f1/")]
        ok = not outside and all(s in full for s in PREEXISTING)
        json.dump(dict(gate="K9", time=now(), head=git("rev-parse", "HEAD").strip(), status_porcelain_ignored=status,
                       status_uall_ignored=full, preexisting=PREEXISTING, outside_scope=outside,
                       round1_committed_files_modified=[s[3:] for s in full if s.startswith(" M")],
                       sha256={s[3:]: sha(ROOT / s[3:]) for s in full if s not in PREEXISTING and s[3:] != os.path.relpath(out, ROOT)},
                       plan_sha256=sha(MANIFEST), artifact_bytes=sum(p.stat().st_size for p in files),
                       retained_scratch=sorted(str(p) for p in TMP.iterdir()), verdict="PASS" if ok else "RED"), stream, indent=1)
        stream.write("\n")
    print(out, "PASS" if ok else f"RED {outside}", len(full), sha(MANIFEST))
    return int(not ok)


if __name__ == "__main__":
    action, *rest = sys.argv[1:]
    raise SystemExit({"worker": worker, "unit": unit, "k0": k0, "k1": k1, "mutant": mutant, "edits": edits,
                      "lease_merge": lease_merge, "validate": validate, "audit": audit}[action](*rest))
