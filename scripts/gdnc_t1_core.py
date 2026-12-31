"""Shared row definitions and E3 counters."""
# ENG-GDNC-M0 and GRM Q09 (2026), file pins and pool residual. FIPS 180-4 (2015).
# NVIDIA CUDA 11.2 (2020), memory pool attributes. Unverified — lead to check.
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts/gdnc_t1"
TMP = Path(os.environ["TMPDIR"]).resolve()
GRM = Path("/mnt/ForgeRealm/tmp/gdnc_m0/grm").resolve()
E3 = "93e3d27ce7b792fc75e535b1b32ac43868d534ae7e83e8df9b16fd81a5da6d9f"
PORT = "dc6d7e6520ad7505be688143c3153654d215bb139fae8ddb19f2ce48fbbade16"
MANIFEST = ART / "GPU_LINES.json"
SEED = 20261231
SMALL, LARGE = "A4-gptq-128", "4B-A4-gptq-128"
ROWS = {"T0":(SMALL,129,4)}
for size, package, layers in (("08",SMALL,24),("4",LARGE,32)):
    for length in (386,1000,1601,2400):
        ROWS[f"T1_{size}_{length}"] = (package,length,layers)


def read(path):
    return json.loads(path.read_bytes())


def save(path, data):
    payload = json.dumps(data, indent=1, allow_nan=False, ensure_ascii=False)
    with path.open("x") as stream:
        print(payload.replace(os.path.expanduser("~"), "$HOME"), file=stream)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check(ok, message):
    if not ok:
        raise ValueError(message)


def cpu_only():
    check(os.environ.get("CUDA_VISIBLE_DEVICES") == "99" and not list(Path("/dev").glob("nvidia*")),
          "require hidden and absent devices")


def layout(name):
    package,L,n = ROWS[name]
    cfg = read(ART/"P0.json")["packages"][package]
    full = [i for i,k in enumerate(cfg["layer_types"][:n]) if k=="full_attention"]
    delta = [i for i in range(n) if i not in full]
    check(full==list(range(3,n,4)) and cfg["tie_word_embeddings"], "package layout")
    return dict(name=name, package=package, L=L, layers=n, full=full, delta=delta, X=cfg["hidden_size"],
                vocab=cfg["vocab_size"], factors=2*(6*n+len(full)), rank=16, answer=90, seed=SEED)


def targets(plan):
    for i in range(plan["layers"]):
        for attr in ("gate_proj","up_proj","down_proj"):
            yield i,"mlp",attr
        if i in plan["full"]:
            for attr in ("q_proj","k_proj","v_proj","o_proj"):
                yield i,"self_attn",attr
        else:
            for attr in ("in_proj_qkv","in_proj_z","out_proj"):
                yield i,"linear_attn",attr


def factor_names(plan):
    return [f"{i}.{part}.{attr}.{ab}" for i,part,attr in targets(plan) for ab in "AB"]


def used(s):
    return s["device_total"] - s["device_free"]


def sample(tc, weights=0):
    tc.synchronize()
    s = tc.memory_stats()
    return dict(s, residual=used(s)-s["pool_reserved_current"]-weights)


