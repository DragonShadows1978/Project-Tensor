"""Compute the probe budgets from D1-F1 in bytes."""
# Chen et al. (2016) Training Deep Nets with Sublinear Memory Cost, replay.
# Hu et al. (2021) LoRA, adapter terms. ENG-GDNC-D1-F1 (2026) budgets.
# Local no-adapter counts and phase schedule. Unverified — lead to check.
import json
from pathlib import Path
import sys

from gdnc_m0_build import TMP

ARCHIVE = TMP / "suite_Eg"
sys.path.append(str(ARCHIVE / "scripts"))
import gdnc_d1_tables as d1

if Path(d1.__file__).resolve() != ARCHIVE / "scripts/gdnc_d1_tables.py":
    raise RuntimeError("wrong formula archive")
LIMIT = d1.LIMIT
LENGTHS = (386, 600, 1000, 1601, 2400, 6000)
SIZES = ("0.8B", "4B")
TYPES = ("linear_attention", "full_attention")
CASES = [(s, l, c) for s in SIZES for l in LENGTHS for c in (64, 128)]


def receipt(name):
    return json.loads((d1.ART / (name + ".json")).read_text())


CONFIG = receipt("F0")["configs"]
M1 = {(r["size"], r["L"], r["C"]): r for r in receipt("M1")["rows"]}
MEMORY = receipt("MEMORY")["rows"]
if set(M1) != set(CASES) or len(MEMORY) != 24:
    raise ValueError("design census")


def core(size, L, C):
    row = M1[size, L, C]
    B, H, Hk, Dk, Dv = row["shape"]
    state = 4 * H * Dk * Dv
    V = H * Dv
    stride = 2 * Hk * Dk + V + 2 * H
    tile = 4 * H * (12*C*C + 10*C*max(Dk, Dv) + 16*C)
    gdnc = 4*L*(stride + V) + 3*state + tile
    if B != 1 or row["other32"] != 4*(L*stride+2*H) or row["state32"] != state*((L+C-1)//C):
        raise ValueError("M1 geometry")
    return dict(size=size, L=L, C=C, shape=row["shape"], other32=row["other32"],
                S=row["state32"], output=4*L*V, state=state, tile=tile, gdnc=gdnc)


# ENG-GDNC-D1-F1 (2026) A,D storage. F1 pairs no-adapter routes. Unverified — lead to check.
MODES = {None: "op", "A": "apa_selective", "D": "standard"}


def blocks(size):
    return [block(size,L,route) for L in LENGTHS for route in MODES]


def block(size, L, route):
    kind = TYPES[0] if route is None else TYPES[1]
    d = CONFIG[size]["fields"]
    m = M1[size, L, 128]
    _, ref = d1.budget(size, d, m, False, 16)
    X, I = d["hidden_size"], d["intermediate_size"]
    H, K, V = d["linear_num_value_heads"], d["linear_num_key_heads"]*d["linear_key_head_dim"], d["linear_num_value_heads"]*d["linear_value_head_dim"]
    n, j, D = d["num_attention_heads"], d["num_key_value_heads"], d["head_dim"]
    Q, J = n*D, j*D
    U = 2*K + V
    R = round(D*d["rope_parameters"]["partial_rotary_factor"])
    t = d["linear_conv_kernel_dim"]
    P = sum
    common, delta, full = [I,I,X], [U,V,X], [2*Q,J,J,X]
    rest = 4*L*(8*X+8+P(common)+2*I)
    other = m["other32"]-8*H+4*(L*(P(delta)+3*t*U+6*V+4*H)+(L+2*(t-1))*U)
    base = 4*L*(P(full)+2*Q+3*(Q+J)+4*(n+j)+Q+2*J+2*R+2*(Q+J)+11*R*(n+j)//2+4*Q)
    dense = base+4*L*(2*Q+7*n*L+4*n)
    apa = base+4*L*(J+2*n)
    for key, value, outs in (("Rblock",rest,common),("O",other,delta),("D",dense,full),("A",apa,full)):
        if ref[key]-value != 4*L*sum(2*out+16 for out in outs):
            raise ValueError(key)
    if ref["gdnc"] != core(size,L,128)["gdnc"]:
        raise ValueError("workspace")
    if kind == TYPES[0]:
        terms = dict(Rblock0=rest, O0=other, S=m["state32"], other32=m["other32"])
        absent = {"duplicate raw inputs within O0": m["other32"]-8*H,
                  "gate constants already in weights": 8*H}
    elif route == "A":
        terms = dict(Rblock0=rest, A0=apa)
        absent = {"A0 reconstructed keys": 4*L*J, "A0 log-sum-exp and threshold": 4*L*2*n}
    elif route == "D":
        terms = dict(Rblock0=rest, D0=dense, Mask=ref["mask"])
        absent = {}
    else:
        raise ValueError(route)
    total = sum(terms.values())
    return dict(size=size,L=L,kind=kind,route=route,layer=d["layer_types"].index(kind),X=X,terms=terms,
                formula=total, Bfull0=base, scratch=ref["scratch"], predicted_peak=total+ref["scratch"],
                absent=absent)


def inventories(size):
    rows = []
    for row in MEMORY:
        if row["size"] != size:
            continue
        cells = {k:v["bytes"] for k,v in row["cells"].items()}
        for route, attention in (("D","Dense"),("A","APA")):
            names = ["LoRA16","State","Other Δ",attention,"Rest","Work "+route,"Head90"]
            parts = [[k,cells[k]] for k in names]
            total = cells[route+"16"]
            if cells["Weights"]+sum(n for _,n in parts[:-1]) != total or parts[-2][1] < parts[-1][1]:
                raise ValueError("lifetime sum")
            rows.append(dict(size=size,L=row["L"],replay=row["replay"],route=route,
                             total=total,Weights=cells["Weights"],parts=parts))
    if {(r["L"],r["replay"],r["route"]) for r in rows} != {
            (l,p,k) for l in LENGTHS for p in (False,True) for k in "DA"}:
        raise ValueError("inventory census")
    return rows
