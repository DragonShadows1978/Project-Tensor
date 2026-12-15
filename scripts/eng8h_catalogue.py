"""ENG8-H catalogue (copy of artifacts/eng8_s0/scripts/eng8s0_catalogue.py, ENG8 S0): ENG5's H1 catalogue (eng5_catalogue.py, copied byte for byte) plus the public callables bound
at 6b5c257a5 that ENG5's catalogue (taken at 54efb92ce) does not list.

Prior art: ENG5's catalogue (this repo, 2026-11-23) and ENG3's classes (artifacts/eng3/HOST_CENSUS.json); no other
prior art known to me.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eng8h_catalogue_eng5 as base  # noqa: E402

NO, HOST, REF, COMP = base.NO, base.HOST, base.REF, base.COMP
ROWS = base.ROWS
e, S, C = base.e, base.S, base.C
F32, F16, BF16, I64, U8 = base.F32, base.F16, base.BF16, base.I64, base.U8

ADDED = []


def add(key, *a, **k):
    e(key, *a, **k)
    ADDED.append(key)


add("C._masked_nonfinite_keys", NO, ["weights", "value"],
    call=lambda f: C("_masked_nonfinite_keys")(f("weights", (1, 2, 2), F32), f("value", (1, 2, 3), F32)),
    note="matmul.cu masked_nonfinite_keys: returns [] before any CUDA call when value is not CUDA (ENG7 A2 scan)")
add("C._storage_free_stats", NO, [], note="counter read; no tensor operand (ENG6 S1)")
for n in ("_p1_test_run", "_p1_test_run_pitched", "_p1_test_merge_tickets"):
    add("S." + n, NO, [], note="bound only when TC_APA_P1_TEST_HOOKS is defined (bindings.cpp:3010); absent from the "
        "default build, so not callable here")
add("S._session_require_device", NO, [], note="takes an int device index; no tensor operand")
add("S._session_allocate", NO, [], note="allocates a CUDA tensor on the given index; no tensor operand")
add("S._session_upload_table", HOST, ["source"],
    call=lambda f: S("_session_upload_table")(f("source", (16,), F32), 0),
    note="by contract: a CPU float32 source is copied host-to-device (bindings.cpp:3147-3151)")
QB = lambda f, n, L: f(n, (1, 1, L, 128), BF16)
add("S._session_append", COMP, ["k", "v", "codes", "scales", "rotation", "boundaries", "k_rows", "v_rows"],
    call=lambda f: S("_session_append")(QB(f, "k", 4), QB(f, "v", 4), f("codes", (1, 1, 4, 64), U8),
                                        f("scales", (1, 1, 4), F32), f("rotation", (1, 128, 128), F32),
                                        f("boundaries", (15,), F32), 0, QB(f, "k_rows", 1), QB(f, "v_rows", 1)),
    empty_rule="never")
add("S._session_decode", COMP, ["q", "k", "v", "codes", "scales", "rotation", "codebook"],
    call=lambda f: S("_session_decode")(QB(f, "q", 1), QB(f, "k", 4), QB(f, "v", 4), f("codes", (1, 1, 4, 64), U8),
                                        f("scales", (1, 1, 4), F32), f("rotation", (1, 128, 128), F32),
                                        f("codebook", (16,), F32), 4, False),
    empty_rule="never")
PK128 = lambda f: (f("codes", (1, 1, 4, 64), U8), f("scales", (1, 1, 4), F32), f("rotation", (1, 128, 128), F32),
                   f("codebook", (16,), F32))
add("S.eb3_run_pitched", COMP, ["q", "k", "v", "codes", "scales", "rotation", "codebook", "sinks"],
    call=lambda f: S("eb3_run_pitched")(QB(f, "q", 1), QB(f, "k", 4), QB(f, "v", 4), PK128(f), 0.125, 1.0),
    empty_rule="never")
add("S.eb4_run_pitched", COMP, ["q", "k", "v", "vi", "vs", "codes", "scales", "rotation", "codebook", "sinks",
                                "inject"],
    call=lambda f: S("eb4_run_pitched")(QB(f, "q", 1), QB(f, "k", 4), QB(f, "v", 4), f("vi", (1, 1, 4, 64), U8),
                                        f("vs", (1, 1, 4), F32), PK128(f), 0.125, 1.0, 0.5),
    empty_rule="never")
add("S.packed_prepare_pitched", COMP, ["k", "r"],
    call=lambda f: S("packed_prepare_pitched")(QB(f, "k", 4), f("r", (1, 128, 128), F32), 0, 4, 4 * 128, 4),
    empty_rule="never")
add("S.packed_append_pitched", COMP, ["k", "codes", "sc", "rotation", "bnd", "rows"],
    call=lambda f: S("packed_append_pitched")(QB(f, "k", 4), f("codes", (1, 1, 4, 64), U8), f("sc", (1, 1, 4), F32),
                                              f("rotation", (1, 128, 128), F32), f("bnd", (15,), F32), 3,
                                              rows=QB(f, "rows", 1), S=4, k_row_stride=4 * 128, valid_rows=4),
    empty_rule="never")

# Call fix taken from ENG5-F1's catalogue (eng5_f1_catalogue.py): bits=2, K=128 packs (128*2+7)//8 = 32 bytes per row.
ROWS["C.intn_linear"]["call"] = lambda f: C("intn_linear")(
    f("x", (1, 128), F16), f("packed", (2, 32), U8), f("scales", (2, 1), F16), f("zeros", (2, 1), F16), 2, 128)
ROWS["C.intn_linear_fused"]["call"] = lambda f: C("intn_linear_fused")(
    f("x", (1, 128), F16), f("packed", (2, 32), U8), f("scales", (2, 1), F16), f("zeros", (2, 1), F16), 2, 128)

# Static classes at this base (source reading; the host probe row is the measurement).
REF_BASE = {
    "C.write_rows": "kernels.cu write_rows: 'write_rows: CUDA tensors required' for buf and src (BWD hardening)",
    "C.export_rope_rows": "kernels.cu:9185 export_rope_rows_check: cache must be CUDA; :9202 rope_tables_check "
                          "(:9112) tables on the cache's device whenever the export reads",
    "C.export_row_pair": "kernels.cu:9240-9241 both checks before any work (export_rows_check, export_rope_rows_check)",
    "C.export_row_pairs": "kernels.cu:9266 per-pair checks before any work",
    "C.swap_row_pairs_with_rope": "splice_rows' CUDA check first; rope inserts and tables through rope_apply_check",
    "C.evict_row_pairs": "evict_rows' CUDA check first",
    "C.arena_row_pair_transaction": "as swap_row_pairs_with_rope / evict_row_pairs",
    "S._session_append": "packed_launcher.cuh:135 apa_spq1_buffer_check (k CUDA), :138, :267-279 (every operand on "
                         "k's device), :308 apa_session_require_device",
    "S._session_decode": "eb3.cuh apa_eb3 preflight: 'inputs must share one CUDA device'",
    "S.eb3_run_pitched": "eb3.cuh apa_eb3 preflight: 'inputs must share one CUDA device'",
    "S.eb4_run_pitched": "eb4.cuh apa_eb4 preflight: 'inputs must share one CUDA device'",
    "S.packed_prepare_pitched": "packed_launcher.cuh:190-195 (k CUDA, r on k's device)",
    "S.packed_append_pitched": "packed_launcher.cuh:135-138, :264-288 (every operand on k's device)",
}
for _k, _n in REF_BASE.items():
    ROWS[_k]["cls"] = REF
    ROWS[_k]["note"] = "refusal at 6b5c257a5: " + _n

# ENG8-H additions (listed in COPIED_SCRIPTS.json).
add("C._nonfinite_value_keys", NO, ["weights", "value"],
    call=lambda f: C("_nonfinite_value_keys")(f("weights", (1, 2, 2), F32), f("value", (1, 2, 3), F32)),
    note="matmul.cu nonfinite_value_keys (ENG8-A): returns [] before any CUDA call when value is not CUDA")


def operand_modes(key):
    """ENG5-F1's emptyop:<i> / emptyoplast:<i> for every operand index of an entry with a call and operands."""
    r = ROWS[key]
    if r["call"] is None or not r["ops"]:
        return []
    n = len(r["ops"])
    return [f"emptyop:{i}" for i in range(n)] + [f"emptyoplast:{i}" for i in range(n)]
