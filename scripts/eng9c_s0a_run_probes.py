"""Run every probe row in its own child: CUDA_VISIBLE_DEVICES=99, host-memory stand-in preloaded, module from /tmp."""
import hashlib
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PKG_PARENT = sys.argv[1]
STAND_IN = sys.argv[2]
OUT = sys.argv[3]
ROWS = ["i1_mul_inplace_after_forward", "i1_external_write_then_mark_modified", "i1_output_saved_exp", "i1_control_attach_vjp_refuses",
        "i1_control_checkpoint_refuses", "i2_frozen_leaf_add", "i2_frozen_leaf_mul", "i2_frozen_nonleaf",
        "i2_frozen_at_forward_unfrozen_before_backward", "i2_active_at_forward_frozen_before_backward",
        "i2_control_attach_vjp_frozen_slot", "i3_no_grad_leaks_across_threads", "i3_lost_update",
        "i3_checkpoint_forward_leaks", "i3_checkpoint_replay_leaks",
        "i2_eng8h_frozen_after_construction_host", "i2_eng8h_initially_frozen_host"]


def sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


mod = [f for f in os.listdir(os.path.join(PKG_PARENT, "tensor_cuda")) if f.startswith("_tensor_cuda")][0]
result = {"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "module": os.path.join(PKG_PARENT, "tensor_cuda", mod),
          "module_sha256": sha(os.path.join(PKG_PARENT, "tensor_cuda", mod)), "stand_in": STAND_IN,
          "stand_in_sha256": sha(STAND_IN), "probe_sha256": sha(os.path.join(HERE, "eng9c_s0a_probe_autograd.py")),
          "env": {"CUDA_VISIBLE_DEVICES": "99", "LD_PRELOAD": STAND_IN, "TMPDIR": os.environ.get("TMPDIR")},
          "rows": {}}
for row in ROWS:
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="99", LD_PRELOAD=STAND_IN, PYTHONDONTWRITEBYTECODE="1")
    p = subprocess.run([sys.executable, "-B", "-P", os.path.join(HERE, "eng9c_s0a_probe_autograd.py"), PKG_PARENT, row],
                       env=env, capture_output=True, text=True, timeout=180)
    lines = [l for l in p.stdout.splitlines() if l.startswith("ENG9S0AROW ")]
    rec = json.loads(lines[-1][11:]) if lines else {"row": row}
    rec["exit"] = p.returncode
    if p.returncode or not lines:
        rec["stderr_tail"] = p.stderr[-1500:]
    result["rows"][row] = rec
with open(OUT, "w") as f:
    json.dump(result, f, indent=1)
print(json.dumps(result, indent=1))
