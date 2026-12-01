"""Generated APA inputs for CPU tests."""

from itertools import product


# Prior art: APA-SP2 (Project-Tensor, 2026), existing seven epsilon points.
SP2_EPSILONS = (0.1, 0.03, 0.01, 0.003, 0.001, 0.0003, 0.0001)
SP2_REGISTRATION_SHA256 = "3b8df8bfdd6e3d351395f96ca654bfe9070a26bfaed390d73cc620546a7ff027"


# Prior art: APA-SPD1 (Project-Tensor, 2026), existing shape grid and units.
def spd1_registration():
    shapes = []
    families = (("prefill", (512, 2048, 8192)), ("decode", (2048, 8192, 32768)))
    for kind, lengths in families:
        for size, dim, causal, (heads, kv_heads) in product(
            lengths, (64, 128), (False, True), ((4, 4), (8, 2))
        ):
            base = f"{kind}_s{size}_d{dim}_c{int(causal)}"
            shapes.append(
                dict(id=f"{base}_h{heads}_kv{kv_heads}", kind=kind, family="sp1",
                     B=1, H=heads, KVH=kv_heads, L=size if kind == "prefill" else 1,
                     S=size, D=dim, VD=dim, causal=causal, delta_status="unit test")
            )
    for size in (8192, 32768):
        shapes.append(
            dict(id=f"e1_prefill_l512_s{size}_d128_c1_h16_kv4", kind="prefill", family="e1",
                 B=1, H=16, KVH=4, L=512, S=size, D=128, VD=128, causal=True,
                 delta_status="UNCALIBRATED unit test")
        )
    return {"shapes": shapes}
