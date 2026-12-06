#!/bin/bash
set -uo pipefail
root=/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1merge
receipts=$root/artifacts/ds1t1/r3/host
script=artifacts/ds1t1/r3/ds1t1_gpu.py
s=/tmp/ds1t1r3_scratch
cd "$root" || exit 2
mkdir "$s/standin" "$s/host" || exit 2
printf '#!/bin/sh\nexit 0\n' > "$s/standin/forge-gpu-lease-check"
chmod +x "$s/standin/forge-gpu-lease-check"
lines="after md1 md2 md3 md4 md5"
: > "$receipts/PINS.tsv"
for line in $lines; do
    rc=0; timeout 60s python3 -B -P "$script" pins "$line" > "$receipts/pins-$line.json" 2>&1 || rc=$?
    printf '%s\t%s\n' "$line" "$rc" >> "$receipts/PINS.tsv"
done
rc=0; timeout 60s python3 -B -P artifacts/ds1t1/r2/ds1t1_gpu.py pins after > "$receipts/R2_SCRIPT_PINS_after.log" 2>&1 || rc=$?
echo "$rc" > "$receipts/R2_SCRIPT_PINS_after.exit"
: > "$receipts/HOST_EXITS.tsv"
for line in $lines; do
    rc=0
    env -u FORGE_GPU_LEASE -u FORGE_GPU_LEASE_MODE CUDA_VISIBLE_DEVICES= "PATH=$s/standin:$PATH" DS1T1R2_GPU_OUT="$s/host" \
        timeout 460s python3 -B -P "$script" step "$line" > "$receipts/ds1t1-$line.step.log" 2>&1 || rc=$?
    printf '%s\t%s\n' "ds1t1-$line" "$rc" >> "$receipts/HOST_EXITS.tsv"
    cp "$s/host/ds1t1-$line/step.json" "$receipts/ds1t1-$line.step.json"
    cp "$s/host/ds1t1-$line/outcomes.json" "$receipts/ds1t1-$line.outcomes.json"
    cp "$s/host/ds1t1-$line/pytest.log" "$receipts/ds1t1-$line.pytest.log"
done
rc=0
env -u FORGE_GPU_LEASE -u FORGE_GPU_LEASE_MODE CUDA_VISIBLE_DEVICES= DS1T1R2_GPU_OUT="$s/host_nolease" \
    timeout 60s python3 -B -P "$script" step after > "$receipts/NO_LEASE_REFUSAL.log" 2>&1 || rc=$?
echo "$rc" > "$receipts/NO_LEASE_REFUSAL.exit"
if [ -e "$s/host_nolease" ]; then echo "folder created" >> "$receipts/NO_LEASE_REFUSAL.log"; else echo "no folder created: $s/host_nolease absent" >> "$receipts/NO_LEASE_REFUSAL.log"; fi
rc=0
env -u FORGE_GPU_LEASE -u FORGE_GPU_LEASE_MODE CUDA_VISIBLE_DEVICES= "PATH=$s/standin:$PATH" DS1T1R2_GPU_OUT="$s/host" \
    timeout 60s python3 -B -P "$script" step after > "$receipts/EXISTING_FOLDER_REFUSAL.log" 2>&1 || rc=$?
echo "$rc" > "$receipts/EXISTING_FOLDER_REFUSAL.exit"
: > "$receipts/JUDGE_ON_HOST.tsv"
for line in $lines; do
    rc=0; DS1T1R2_GPU_OUT="$s/host" timeout 60s python3 -B -P "$script" judge "$line" > "$receipts/judge-on-host-$line.log" 2>&1 || rc=$?
    printf '%s\t%s\n' "ds1t1-$line" "$rc" >> "$receipts/JUDGE_ON_HOST.tsv"
done
env -u DS1T1R2_GPU_OUT python3 -I -B - "$root/$script" > "$receipts/OUT_DIR_DEFAULT.txt" <<'PY'
import importlib.util, sys
spec = importlib.util.spec_from_file_location("g", sys.argv[1]); g = importlib.util.module_from_spec(spec); spec.loader.exec_module(g)
for line in g.LINES:
    print(line, g.out_dir(line))
PY
python3 -I -B - "$receipts" <<'PY'
import json, sys
from pathlib import Path
r = Path(sys.argv[1])
for line in ("after", "md1", "md2", "md3", "md4", "md5"):
    o = json.loads((r / f"ds1t1-{line}.outcomes.json").read_text())
    st = json.loads((r / f"ds1t1-{line}.step.json").read_text())
    print(line, "exit", o["exit"], "| engine", o["engine"], "| module", st["module"], "| module sha", st["pins"]["module"],
          "| test pin", st["pins"]["test"], "| lease_rc", st["lease_rc"], "| CVD", repr(st["cuda_visible_devices"]),
          "| collected", len(o["collected"]), "| collection", [(c["id"], c["outcome"], c["reason"]) for c in o["collection_outcomes"]])
PY
for f in HOST_EXITS.tsv PINS.tsv R2_SCRIPT_PINS_after.exit NO_LEASE_REFUSAL.exit EXISTING_FOLDER_REFUSAL.exit JUDGE_ON_HOST.tsv OUT_DIR_DEFAULT.txt; do echo "== $f"; cat "$receipts/$f"; done
echo "== R2_SCRIPT_PINS_after.log"; cat "$receipts/R2_SCRIPT_PINS_after.log"
echo "== NO_LEASE_REFUSAL.log"; cat "$receipts/NO_LEASE_REFUSAL.log"
echo "== EXISTING_FOLDER_REFUSAL.log"; tail -n 1 "$receipts/EXISTING_FOLDER_REFUSAL.log"
