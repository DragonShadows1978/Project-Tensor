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
    text = _TMP.sub("<TMP>", text)
    text = _HEX.sub("0x?", text)
    return _FLOAT.sub("<f>", text)


def entry_reason(entry):
    if "reason" in entry:
        return entry["reason"]
    return detail_reason(entry.get("detail", "")) if entry.get("outcome") in ("failed", "skipped") else ""


def outcome_map(receipts):
    collection, phases, products = {}, {}, {}
    for receipt in receipts:
        root = receipt.get("root", "")
        for entry in receipt["collection_outcomes"]:
            if entry["id"]:
                collection[entry["id"]] = (entry["outcome"], normalize(entry_reason(entry), root))
        for entry in receipt["phases"]:
            phases[(entry["id"], entry["phase"])] = (entry["outcome"], normalize(entry_reason(entry), root))
            products[entry["id"]] = receipt.get("build_products", {})
    return collection, phases, products


def verdict(before, after, lab, intended, default_collection=None):
    b_col, b, _ = outcome_map(before)
    a_col, a, a_products = outcome_map(after)
    labs = {s for result in lab for s in result["collected"]}
    moves = {x["id"]: x["lab"] + "::" + x["id"].split("::", 1)[1] for x in intended if x["change"] == "retire-to-lab"}
    rewrites = {x["id"] for x in intended if x["change"] == "rewrite"}
    returned = {x["id"]: x["skip_reason"] for x in intended if x["change"] == "return-to-suite"}
    outcome_only = {x["id"] for x in intended if x["change"] in ("message-only", "reason-change")}
    excused, unexcused = [], []
    for (node, phase), (outcome, reason) in a.items():
        if outcome == "skipped" and reason.startswith(f"Skipped: {PRODUCT_SKIP}"):
            product = reason.split(PRODUCT_SKIP, 1)[1]
            absent = a_products.get(node, {}).get(product) is False
            (excused if absent and (node in returned or node in rewrites) else unexcused).append(
                dict(id=node, phase=phase, product=product, product_present=not absent))
    affected = moves.keys() | rewrites | {x["id"] for x in excused}
    unexpected = []
    for node, phase in sorted(b.keys() | a.keys()):
        if node in affected:
            continue
        before_value, after_value = b.get((node, phase)), a.get((node, phase))
        if node in outcome_only:
            same = (before_value or (None,))[0] == (after_value or (None,))[0]
        else:
            same = before_value == after_value
        if not same:
            unexpected.append(dict(id=node, phase=phase, before=before_value, after=after_value))
    before_ids = {n for r in before for n in r.get("collected", ())}
    after_ids = {n for r in after for n in r.get("collected", ())}
    root_ids = set(default_collection) if default_collection is not None else None
    if root_ids is not None:
        returned_missing = sorted(returned.keys() - (before_ids & after_ids & root_ids))
    else:
        returned_missing = sorted(n for n in returned if not (n in before_ids and n in after_ids) and not (
            b_col.get(n.split("::", 1)[0]) is not None and b_col.get(n.split("::", 1)[0]) == a_col.get(n.split("::", 1)[0])))
    missing_lab = sorted(n for n, target in moves.items() if target not in labs) if lab else []
    moved_present = sorted(moves.keys() & (after_ids | (root_ids or set()) | {n for n, _ in a}))
    default_lab = sorted(labs & root_ids) if root_ids is not None else []
    rewrite_failures = sorted(n for n in rewrites if n in after_ids and a.get((n, "call"), ("",))[0] != "passed")
    rewrite_absent = sorted(n for n in rewrites if n not in after_ids)
    collection_changes = sorted(n for n in b_col.keys() | a_col.keys()
                                if b_col.get(n) != a_col.get(n) and n not in affected)
    ok = not any((unexpected, missing_lab, moved_present, default_lab, rewrite_failures, returned_missing,
                  unexcused, collection_changes))
    return dict(passed=ok, unexpected=unexpected, collection_changes=collection_changes,
                missing_lab_ids=missing_lab, retired_present=moved_present, default_lab_ids=default_lab,
                rewrite_failures=rewrite_failures, rewrites_not_collected=rewrite_absent,
                returned_missing=returned_missing, excused_product_skips=excused, unexcused_product_skips=unexcused,
                counts=dict(before_ids=len(before_ids), after_ids=len(after_ids), compared_phases=len(b.keys() | a.keys()),
                            affected_ids=len(affected)))


def smoke():
    def receipt(rows, products=None, root="/r"):
        return dict(root=root, build_products=products or {}, collection_outcomes=[],
                    collected=sorted({r[0] for r in rows}),
                    phases=[dict(id=i, phase=p, outcome=o, reason=m) for i, p, o, m in rows])
    keep = ("t::keep", "call", "failed", "AssertionError: x at /r/a.py")
    changes = [dict(id="t::move", change="retire-to-lab", lab="lab"), dict(id="t::fix", change="rewrite"),
               dict(id="t::ret", change="return-to-suite", skip_reason=PRODUCT_SKIP + "pybind11 headers")]
    lab = [dict(collected=["lab::move"])]
    before = [receipt([keep, ("t::move", "call", "failed", "E"), ("t::ret", "call", "passed", "")])]
    good = receipt([("t::keep", "call", "failed", "AssertionError: x at /s/a.py"), ("t::fix", "call", "passed", ""),
                    ("t::ret", "call", "passed", "")], root="/s")
    assert verdict(before, [good], lab, changes)["passed"]
    other = receipt([("t::keep", "call", "failed", "KeyError: y"), ("t::fix", "call", "passed", ""),
                     ("t::ret", "call", "passed", "")])
    assert not verdict(before, [other], lab, changes)["passed"]
    assert not verdict(before, [good], [dict(collected=[])], changes)["passed"]
    skip = ("t::ret", "setup", "skipped", f"Skipped: {PRODUCT_SKIP}pybind11 headers")
    absent = receipt([keep, ("t::fix", "call", "passed", ""), skip], {"pybind11 headers": False})
    present = receipt([keep, ("t::fix", "call", "passed", ""), skip], {"pybind11 headers": True})
    assert verdict(before, [absent], lab, changes)["passed"]
    assert not verdict(before, [present], lab, changes)["passed"]
    broken = receipt([keep, ("t::fix", "call", "failed", "E"), ("t::ret", "call", "passed", "")])
    assert not verdict(before, [broken], lab, changes)["passed"]
    timing = receipt([("t::keep", "call", "failed", "AssertionError: x at /r/a.py"), ("t::fix", "call", "passed", ""),
                      ("t::ret", "call", "passed", "")])
    assert verdict(before, [timing], lab, changes)["passed"]
    module_skip = dict(root="/r", build_products={}, collected=[], phases=[],
                       collection_outcomes=[dict(id="t", outcome="skipped", reason="Skipped: no CUDA device")])
    returned_only = [dict(id="t::ret", change="return-to-suite", skip_reason=PRODUCT_SKIP + "pybind11 headers")]
    assert verdict([module_skip], [module_skip], [], returned_only)["passed"]
    assert not verdict([module_skip], [dict(module_skip, collection_outcomes=[])], [], returned_only)["passed"]
    print("smoke ok")
    return 0


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="action", required=True)
    cpu = sub.add_parser("cpu")
    cpu.add_argument("--before", nargs="+", required=True)
    cpu.add_argument("--after", nargs="+", required=True)
    cpu.add_argument("--lab", nargs="*", default=[])
    cpu.add_argument("--default-collection")
    cpu.add_argument("--intended", required=True)
    cpu.add_argument("--out", required=True)
    sub.add_parser("smoke")
    args = parser.parse_args()
    if args.action == "smoke":
        return smoke()
    default = read(args.default_collection)["collected"] if args.default_collection else None
    result = verdict([read(p) for p in args.before], [read(p) for p in args.after], [read(p) for p in args.lab],
                     read(args.intended), default)
    result["inputs"] = dict(before=args.before, after=args.after, lab=args.lab, intended=args.intended,
                            default_collection=args.default_collection,
                            before_root=[read(p).get("root") for p in args.before],
                            after_root=[read(p).get("root") for p in args.after])
    with open(args.out, "x") as file:
        json.dump(result, file, indent=2)
        file.write("\n")
    print(json.dumps({k: (len(v) if isinstance(v, list) else v) for k, v in result.items() if k != "inputs"}))
    return int(not result["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
