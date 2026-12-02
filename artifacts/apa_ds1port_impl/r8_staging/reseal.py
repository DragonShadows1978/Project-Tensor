import argparse
from collections import Counter
import difflib
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

ART = Path("artifacts/apa_ds1port_impl")
BUILD = Path("tensor_cuda/build-ds1port")
R7 = "f5e02ea6dd97f6ad6949375ebd6a8b35be994511417ed9c6dfb155daec03397f"


def read(path):
    return json.loads(path.read_text())


def save(path, data, indent=1):
    path.write_text(json.dumps(data, indent=indent) + "\n")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check(path, digest):
    actual = sha(path)
    assert actual == digest, (str(path), actual, digest)
    return actual


def verify_r7(root, manifest):
    for name, digest in manifest["scripts"].items():
        check(root / name, digest)
    for name, digest in manifest["cpu_receipts"].items():
        check(root / ART / name, digest)
    for name, digest in manifest["inputs"].items():
        check(root / name, digest)
    g0 = read(root / ART / "G0_SOURCES.json")
    check(root / ART / g0["patch_file"], g0["patch"])
    for name, digest in g0["auxiliary"].items():
        check(root / name, digest)
    # Project-Tensor A7 G0 (2026), r7 digest pins and build receipts.
    exports = {}
    for build in g0["builds"].values():
        receipt = read(root / ART / build["source_receipt"])
        module = root / receipt["module"]
        assert build["module"] == receipt["module_sha256"]
        check(module, build["module"])
        for name, digest in receipt["source_sha256"].items():
            check(module.parents[2] / name, digest)
        exports[receipt["arm"]] = dict(module=build["module"], sources=receipt["source_sha256"])
    inputs = {}
    for row in read(root / ART / "TEST_READS_A5.json").values():
        for file in row["copies"].values():
            inputs[file] = check(root / file, row["sha256"])
    return dict(builds=exports, auxiliary=g0["auxiliary"], fixture_copies=inputs, inputs=manifest["inputs"],
                cpu_receipts=manifest["cpu_receipts"], r7_scripts=manifest["scripts"])


def nested(m, reads):
    shards = {}
    for name, job in m["lines"].items():
        if job["step"] != "suite":
            continue
        target = m["suite"][job["key"]]["file"]
        selected = [row for row in reads if not row["relative"]
                    and any(target.startswith(reader) for reader in row["readers"])]
        for arm in ("B", "P"):
            count = sum(arm in row["copies"] for row in selected)
            if count:
                shards.setdefault(name, dict(target=target))[arm] = count
    return shards


def diag_jobs(template):
    lines = {}
    for job in ("copy", "speed"):
        for build in ("B", "P"):
            label = f"sptk8-memory-{job}-{build}-q17-32768"
            key = f"q17/32768/{job}/{build}"
            out = str(ART / "gpu" / (label + "-r8"))
            argv = template["argv"][:]
            argv[argv.index("--label") + 1] = "ds1port-" + label
            argv[argv.index("scripts/apa_ds1port_step.py") + 1] = "sptk8-memory"
            argv[argv.index("--key") + 1] = key
            argv[-1] = out
            lines[label] = dict(template, argv=argv, key=key, out=out, step="sptk8-memory")
    return lines


def update(root, proof, export, paths, variant, stage):
    m = read(root / ART / "STAGED_MANIFEST.json")
    diag = diag_jobs(m["lines"]["copy-memory-q17-32768"])
    wraps = proof["nested"]
    r7_exits = proof["r7_exits"]
    old_lines = m["lines"]
    f_steps = {"copy", "copy-memory", "speed", "logit-cell", "logit-window"}
    f_runs = [label for label, job in old_lines.items() if job["step"] in f_steps] if variant == "C" else []
    reruns = [{"line": label, "reason": "A9.1", "out": job["out"]} for label, job in diag.items()]
    carried = []
    excluded = []
    m["lines"] = dict(diag)
    for label, job in old_lines.items():
        if job.get("not_runnable"):
            m["lines"][label] = job
            excluded.append(dict(line=label, reason=job["not_runnable"], out=job["out"]))
            continue
        actual = r7_exits[label]
        if label in wraps:
            reason = "A8.1 nested device bind"
        elif job["mutant"]:
            reason = "A9.4 mutant"
        elif label == "copy-q17-32768" or label.startswith("speed-q17-32768-"):
            reason = "A9 32K copy/speed"
        elif label in f_runs:
            reason = "F changes SP prefill"
        elif actual != job["expected_live"]:
            reason = "no accepted r7 receipt at sealing"
        else:
            reason = None
        if reason:
            out = job["out"].removesuffix("-r7") + "-r8"
            m["lines"][label] = dict(job, out=out, argv=[*job["argv"][:-1], out])
            reruns.append(dict(line=label, reason=reason, out=out, r7_exit=actual, expected_live=job["expected_live"]))
        else:
            assert actual == job["expected_live"]
            m["lines"][label] = job
            carried.append(dict(line=label, out=job["out"], r7_exit=actual, expected_live=job["expected_live"]))
    for row in reruns[:len(diag)]:
        row.update(r7_exit=None, expected_live=0)
    m["a9"] = dict(alternative=variant, first=list(diag),
                   f_content_lines=[label for label in f_runs if old_lines[label]["step"] != "copy-memory"
                                    and not old_lines[label]["mutant"]])
    if variant == "R":
        m["a9"]["limitation"] = "DS1PORT-SPTK8-32K-CAPACITY"
    assert m["base_ok"] and "copy-q17-32768" in m["base_ok"]
    assert list(m["lines"])[:4] == list(diag) and all(not line["mutant"] for line in diag.values())
    stage.mkdir(exist_ok=True)
    for name in paths:
        dest = stage / "payload" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(paths[name], dest)
        shutil.copy2(paths[name], export / name)
        m["scripts"][name] = sha(dest)

    for name, digest in m["scripts"].items():
        check(export / name, digest)
    manifest = stage / "STAGED_MANIFEST.json"
    save(manifest, m)
    sidecar = stage / "STAGED_MANIFEST.sha256"
    sidecar.write_text(f"{sha(manifest)}  STAGED_MANIFEST.json\n")
    diff = stage.parent / f"PORT_A9_{variant}.patch"
    with diff.open("w") as stream:
        new = {**paths, str(ART / manifest.name): manifest, str(ART / sidecar.name): sidecar}
        for name, replacement in sorted(new.items()):
            old = root / name
            stream.writelines(difflib.unified_diff(
                old.read_text().splitlines(keepends=True) if old.exists() else [],
                replacement.read_text().splitlines(keepends=True),
                fromfile=f"a/{name}" if old.exists() else "/dev/null", tofile=f"b/{name}"))
    save(stage / "L118.json", dict(carried=carried, rerun=reruns, excluded=excluded, f_prefill_lines=f_runs,
                                   base_ok={label: m["lines"][label]["out"] for label in m["base_ok"]}))
    with (stage / "L118.tsv").open("w") as stream:
        stream.write("class\tline\tout\tr7_exit\treason\n")
        for category, rows in (("carried", carried), ("rerun", reruns), ("excluded", excluded)):
            for row in rows:
                stream.write(f"{category}\t{row['line']}\t{row['out']}\t{row.get('r7_exit')}\t{row.get('reason', '')}\n")
    pins = {name: m["scripts"][name] for name in paths}
    pins[str(ART / manifest.name)] = sha(manifest)
    pins[str(ART / sidecar.name)] = sha(sidecar)
    (stage / "APPLIED.sha256").write_text("".join(f"{digest}  {name}\n" for name, digest in sorted(pins.items())))
    for file in (manifest, sidecar):
        shutil.copy2(file, export / ART / file.name)
    print(variant, sha(manifest), len(reruns), len(carried), len(excluded), Counter(row["reason"] for row in reruns))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("scratch", type=Path)
    parser.add_argument("stage", type=Path)
    args = parser.parse_args()
    root, scratch, stage = args.root, args.scratch, args.stage
    assert scratch.is_relative_to("/tmp")
    manifest = root / ART / "STAGED_MANIFEST.json"
    check(manifest, R7)
    m = read(manifest)
    proof = verify_r7(root, m)
    proof["r7_seal"] = R7
    proof["nested"] = nested(m, list(read(root / ART / "TEST_READS_A5.json").values()))
    exits = {}
    for label, job in m["lines"].items():
        receipt = root / job["out"] / "exit.json"
        if receipt.is_file():
            data = read(receipt)
            assert data["line"] == label, str(receipt)
            exits[label] = data["exit"]
        else:
            exits[label] = None
    proof["r7_exits"] = exits
    proof["r7_failed_nested"] = [label for label in proof["nested"] if exits[label] != m["lines"][label]["expected_live"]]
    proof["r7_failed_suite"] = [label for label, line in m["lines"].items()
                                if line["step"] == "suite" and exits[label] != line["expected_live"]]
    save(stage / "R7_INPUTS.json", proof)
    assert len(proof["r7_failed_suite"]) == 32
    for variant in ("C", "R"):
        overlay = scratch / "payload" / variant
        paths = {str(file.relative_to(overlay)): file for file in overlay.rglob("*.py")}
        update(root, proof, scratch / f"export-{variant}", paths, variant, stage / variant)


if __name__ == "__main__":
    main()
