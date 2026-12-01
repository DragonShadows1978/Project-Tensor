"""Compare per-ID pytest outcomes and normalized failure reasons between a before and an after arm."""

import argparse
import json
from pathlib import Path
import re


PRODUCT_SKIP = "TensorCUDA build product absent: "
_TMP = re.compile(r"/tmp/[^\s'\"):,\]]*")
_HEX = re.compile(r"0x[0-9a-fA-F]+")
_FLOAT = re.compile(r"(?<![\w.])-?\d+\.\d+(?:e-?\d+)?")


def read(path):
    return json.loads(Path(path).read_text())


def detail_reason(detail):
    lines = [line[1:].strip() for line in detail.splitlines() if line.startswith("E ")]
    if lines:
        return lines[0]
    return detail.strip().splitlines()[-1] if detail.strip() else ""


# Prior art: pytest reprcrash messages; normalizing run-specific paths and addresses is standard
# log-diffing practice. Comparing (outcome, normalized reason) per ID: no prior art known to me.
def normalize(reason, root):
    text = (reason or "").strip().splitlines()[0] if (reason or "").strip() else ""
    if root:
        text = text.replace(root.rstrip("/"), "<ROOT>")
    return _HEX.sub("0x?", text)


def entry_reason(entry):
    if "reason" in entry:
        return entry["reason"]
    return detail_reason(entry.get("detail", "")) if entry.get("outcome") in ("failed", "skipped") else ""


def outcome_map(receipts):
    collection, phases, products = {}, {}, {}
    for receipt in receipts:
        root = receipt.get("root", "")
        for entry in receipt["collection_outcomes"]:
            if entry["id"] in collection:
                raise ValueError(f"duplicate collector {entry['id']}")
            if entry["id"]:
                collection[entry["id"]] = (entry["outcome"], normalize(entry_reason(entry), root))
        for entry in receipt["phases"]:
            if (entry["id"], entry["phase"]) in phases:
                raise ValueError(f"duplicate phase {entry['id']} {entry['phase']}")
            phases[(entry["id"], entry["phase"])] = (entry["outcome"], normalize(entry_reason(entry), root))
            products[entry["id"]] = receipt.get("build_products", {})
    return collection, phases, products


# Prior art: pytest phase reports (2004 onward), McKeeman (1998) differential testing; REV3 P4 (2026) baseline membership.
def verdict(before, after, lab, intended, default_collection=None, before_default=None):
    b_col, b, _ = outcome_map(before)
    a_col, a, products = outcome_map(after)
    def ids(receipts):
        return {n for receipt in receipts for n in receipt["collected"]}
    def phases(rows, node):
        return {phase: rows[node, phase] for phase in ("setup", "call", "teardown") if (node, phase) in rows}
    def complete(group):
        return (set(group) == ({"setup", "call", "teardown"} if group.get("setup", ("",))[0] == "passed"
                               else {"setup", "teardown"}))
    b_ids, a_ids, lab_ids = ids(before), ids(after), ids(lab)
    default = set(default_collection or ())
    baseline = set(before_default or ())
    if any(n not in b_ids for n, _ in b) or any(n not in a_ids for n, _ in a):
        raise ValueError("phase outside shard collection")
    rows = {r["id"]: r for r in intended}
    moves = {n: r["lab"] + "::" + n.split("::", 1)[1] for n, r in rows.items() if r["change"] == "retire-to-lab"}
    rewrites = {n for n, r in rows.items() if r["change"] == "rewrite"}
    missing_lab = sorted(n for n, target in moves.items() if target not in lab_ids)
    retired_present = sorted(moves.keys() & (a_ids | default))
    default_lab = sorted(lab_ids & default)
    production = ("tensor_cuda/tests/", "tc_signal/tests/")
    missing_default = sorted(n for n in baseline - default - moves.keys() if n.startswith(production))
    omitted = sorted(n for n in (baseline - b_ids) | (default - a_ids)
                     if n.startswith(production) and not n.startswith("tensor_cuda/tests/test_terrain_render.py::"))
    unexpected = []
    missing_rewrites = sorted(rewrites - a_ids)
    excused = []
    rewrite_failures = []
    missing_evidence = omitted
    if not before or not after or not b or not a or not baseline or not default:
        missing_evidence.append("paired runs and both default inventories required")
    if any(r.get("exit", 0) not in (0, 1, 5) for r in before + after):
        missing_evidence.append("incomplete pytest run")
    if any(r.get("exit", 0) or any(c["outcome"] == "failed" for c in r["collection_outcomes"]) for r in lab):
        missing_evidence.append("incomplete lab collection")
    collection_changes = [n for n in sorted(b_col.keys() | a_col.keys()) if b_col.get(n) != a_col.get(n)]
    for node in sorted(b_ids | a_ids | rows.keys() | {n for n, _ in b} | {n for n, _ in a}):
        old, new = phases(b, node), phases(a, node)
        row = rows.get(node, {})
        change = row.get("change")
        origin = node.partition("::")[0]
        if (node in b_ids and not complete(old)) or (node in a_ids and not complete(new)):
            missing_evidence.append(node)
        if old.get("call") == ("passed", "") and node in baseline and (node not in default and node not in moves):
            missing_default.append(node)
        if node in moves:
            continue
        if node in rewrites and not (node in a_ids and node in b_ids and (node in default or node not in baseline)):
            missing_evidence.append(node)
        if change == "return-to-suite" and not (node in b_ids & a_ids & baseline & default):
            registered = row.get("new_cpu", "").removeprefix("collection skipped: ")
            if (node in a_ids or node in b_ids or b_col.get(origin) != ("skipped", "Skipped: " + registered)
                    or b_col.get(origin) != a_col.get(origin)):
                missing_evidence.append(node)
        skip = row.get("skip_reason")
        if node == "tensor_cuda/tests/test_apa_p1f1_cpu.py::test_r9_non_packed_module_raises_clear_error_before_allocating":
            skip = PRODUCT_SKIP + "non-packed module"
        product = (skip or "").removeprefix(PRODUCT_SKIP).removeprefix("external pinned fixture absent: ")
        phase = "setup" if change == "return-to-suite" else "call"
        expected = {"setup": ("passed", ""), "call": ("passed", ""), "teardown": ("passed", "")}
        if skip and new.get(phase) == ("skipped", "Skipped: " + skip) and products.get(node, {}).get(product) is False:
            expected[phase] = new[phase]
            if phase == "setup":
                expected.pop("call")
            if expected == new:
                excused.append(node)
                continue
        if any(outcome == "skipped" and reason.startswith(("Skipped: " + PRODUCT_SKIP,
               "Skipped: external pinned fixture absent: ")) for outcome, reason in new.values()):
            missing_evidence.append(node)
        if node in rewrites:
            if new != expected:
                rewrite_failures.append(node)
            continue
        if change == "reason-change" and old != new:
            def registered(key):
                return ("failed", "apa_sp4g_common.Red: " + row[key].removeprefix("failed: "))
            if old.get("call") == registered("old_cpu") and new.get("call") == registered("new_cpu"):
                old["call"] = new["call"]
        for phase in sorted(old.keys() | new.keys()):
            if old.get(phase) != new.get(phase):
                unexpected.append(dict(id=node, phase=phase, before=old.get(phase), after=new.get(phase)))
    errors = dict(unexpected=unexpected, missing_lab_ids=missing_lab, retired_present=retired_present,
                  default_lab_ids=default_lab, missing_default=missing_default, missing_evidence=missing_evidence,
                  rewrite_failures=rewrite_failures, rewrites_not_collected=missing_rewrites,
                  collection_changes=collection_changes)
    return dict(passed=not any(errors.values()), **errors, excused_product_skips=excused,
                counts=dict(before_ids=len(b_ids), after_ids=len(a_ids), compared_phases=len(b.keys() | a.keys())))


def smoke():
    phases = [dict(id="a::b", phase=p, outcome="passed", reason="") for p in ("setup", "call", "teardown")]
    run = dict(root="/r", phases=phases, collected=["a::b"], collection_outcomes=[])
    assert verdict([run], [run], [], [], run["collected"], run["collected"])["passed"]
    assert not verdict([run], [run], [], [], [], run["collected"])["passed"]
    return 0


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="action", required=True)
    cpu = sub.add_parser("cpu")
    cpu.add_argument("--before", nargs="+", required=True)
    cpu.add_argument("--after", nargs="+", required=True)
    cpu.add_argument("--lab", nargs="*", default=[])
    cpu.add_argument("--default-collection", required=True)
    cpu.add_argument("--before-default", required=True)
    cpu.add_argument("--intended", required=True)
    cpu.add_argument("--out", required=True)
    sub.add_parser("smoke")
    args = parser.parse_args()
    if args.action == "smoke":
        return smoke()
    default = read(args.default_collection)["collected"] if args.default_collection else None
    result = verdict([read(p) for p in args.before], [read(p) for p in args.after], [read(p) for p in args.lab],
                     read(args.intended), default, read(args.before_default)["collected"])
    result["inputs"] = dict(before=args.before, after=args.after, lab=args.lab, intended=args.intended,
                            default_collection=args.default_collection, before_default=args.before_default,
                            before_root=[read(p).get("root") for p in args.before],
                            after_root=[read(p).get("root") for p in args.after])
    for arm, paths in (("before", args.before + [args.before_default]),
                       ("after", args.after + args.lab + [args.default_collection])):
        receipts = [read(path) for path in paths]
        fields = ("root", "commit", "patch_sha256", "driver_sha256")
        identity = {k: receipts[0].get(k) for k in fields}
        result[arm + "_identity"] = identity
        if (not identity["commit"] or not identity["driver_sha256"] or
                any(any(r.get(k) != identity[k] for k in fields) or not r.get("collection_finished") for r in receipts)):
            result["missing_evidence"].append(arm + " export provenance or collection")
            result["passed"] = False
    if result["before_identity"]["driver_sha256"] != result["after_identity"]["driver_sha256"]:
        result["missing_evidence"].append("paired driver identity")
        result["passed"] = False
    with open(args.out, "x") as file:
        json.dump(result, file, indent=2)
        file.write("\n")
    print(json.dumps({k: (len(v) if isinstance(v, list) else v) for k, v in result.items() if k != "inputs"}))
    return int(not result["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
