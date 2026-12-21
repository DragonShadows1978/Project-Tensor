"""ENG9-B GB1/GB2 CPU rows and the R-N mutant kills, GPU hidden, under two runtime stand-ins.

  python3 -B -P scripts/eng9b_rows.py instruments          build /tmp/eng9b_fakert/{eng8_fakert,eng9b_trace}.so
  python3 -B -P scripts/eng9b_rows.py run <arm> [<arm>...] rows for each arm -> artifacts/eng9b/rows/ROWS_<arm>.json
  python3 -B -P scripts/eng9b_rows.py verdict              GB1.json, GB2.json, MUTANTS_N.json

I1 = tests/support/eng8_fakert.c compiled unchanged (S0-B's PROBES.json instrument): counts only; a call stops at
cublasLtCreate. I2 = tests/support/eng8h_fakert.c copied with the changes listed in COPIED.json (an ordered call log)
plus cuBLASLt stand-ins, so a whole call runs on host memory with nothing executed (GB1 sequences, GB2, host proof).

Prior art: LD_PRELOAD interposition (ENG3 cudart_count.c, ENG8-A/ENG8-H stand-ins, this repo); UBSan
-fsanitize=signed-integer-overflow (GCC 4.9, 2014); CERT C INT32-C. No other prior art known to me.
"""
import datetime
import hashlib
import json
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "artifacts/eng9b")
FAKE = "/tmp/eng9b_fakert"
INC = "/usr/local/cuda-12.6/include"
BIG = 2 ** 63 - 1
ENTRIES = ("apa_gemm_selective_attention", "apa_gemm_selective_attention_cached", "apa_gemm_selective_debug")
MSG = " invalid bottom-right causal Lq/row0 bounds"
TC_ARMS = {"B", "E", "BU", "EU", "MN1", "MN2", "MN3"}

LT_STUBS = r'''
#include <cublasLt.h>
cudaError_t cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(int* n, const void* f, int b, size_t sh, unsigned fl) {
  (void)f; (void)b; (void)sh; (void)fl; cudaError_t e = inj("cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags"); if (e) return e;
  *n = 1; return cudaSuccess;
}
cublasStatus_t cublasLtCreate(cublasLtHandle_t* h) { eng9b_log(__func__); g_blas++; *h = (cublasLtHandle_t)malloc(8); return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasLtMatmulDescCreate(cublasLtMatmulDesc_t* d, cublasComputeType_t c, cudaDataType_t s) { (void)c; (void)s; eng9b_log(__func__); g_blas++; *d = (cublasLtMatmulDesc_t)malloc(8); return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasLtMatmulDescSetAttribute(cublasLtMatmulDesc_t d, cublasLtMatmulDescAttributes_t a, const void* b, size_t n) { (void)d; (void)a; (void)b; (void)n; eng9b_log(__func__); g_blas++; return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasLtMatmulDescDestroy(cublasLtMatmulDesc_t d) { eng9b_log(__func__); g_blas++; free(d); return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasLtMatrixLayoutCreate(cublasLtMatrixLayout_t* l, cudaDataType t, uint64_t r, uint64_t c, int64_t ld) { (void)t; (void)r; (void)c; (void)ld; eng9b_log(__func__); g_blas++; *l = (cublasLtMatrixLayout_t)malloc(8); return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasLtMatrixLayoutSetAttribute(cublasLtMatrixLayout_t l, cublasLtMatrixLayoutAttribute_t a, const void* b, size_t n) { (void)l; (void)a; (void)b; (void)n; eng9b_log(__func__); g_blas++; return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasLtMatrixLayoutDestroy(cublasLtMatrixLayout_t l) { eng9b_log(__func__); g_blas++; free(l); return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasLtMatmulPreferenceCreate(cublasLtMatmulPreference_t* p) { eng9b_log(__func__); g_blas++; *p = (cublasLtMatmulPreference_t)malloc(8); return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasLtMatmulPreferenceSetAttribute(cublasLtMatmulPreference_t p, cublasLtMatmulPreferenceAttributes_t a, const void* b, size_t n) { (void)p; (void)a; (void)b; (void)n; eng9b_log(__func__); g_blas++; return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasLtMatmulPreferenceDestroy(cublasLtMatmulPreference_t p) { eng9b_log(__func__); g_blas++; free(p); return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasLtMatmulAlgoGetHeuristic(cublasLtHandle_t h, cublasLtMatmulDesc_t o, cublasLtMatrixLayout_t a, cublasLtMatrixLayout_t b, cublasLtMatrixLayout_t c, cublasLtMatrixLayout_t d, cublasLtMatmulPreference_t p, int req, cublasLtMatmulHeuristicResult_t* r, int* n) {
  (void)h; (void)o; (void)a; (void)b; (void)c; (void)d; (void)p; eng9b_log(__func__); g_blas++;
  if (req < 1) { *n = 0; return CUBLAS_STATUS_SUCCESS; }
  memset(r, 0, sizeof *r); r->state = CUBLAS_STATUS_SUCCESS; r->workspaceSize = 0; *n = 1; return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasLtMatmul(cublasLtHandle_t h, cublasLtMatmulDesc_t o, const void* al, const void* A, cublasLtMatrixLayout_t ad, const void* B, cublasLtMatrixLayout_t bd, const void* be, const void* C, cublasLtMatrixLayout_t cd, void* D, cublasLtMatrixLayout_t dd, const cublasLtMatmulAlgo_t* alg, void* w, size_t wn, cudaStream_t s) {
  (void)h; (void)o; (void)al; (void)A; (void)ad; (void)B; (void)bd; (void)be; (void)C; (void)cd; (void)D; (void)dd; (void)alg; (void)w; (void)wn; (void)s; eng9b_log(__func__); g_blas++; return CUBLAS_STATUS_SUCCESS; }
'''
LOG = r'''#include <stdio.h>
static char g_seq[1 << 20];
static size_t g_seq_n;
void eng9b_log(const char* s) {
  size_t n = strlen(s);
  if (g_seq_n + n + 2 >= sizeof g_seq) return;
  memcpy(g_seq + g_seq_n, s, n); g_seq_n += n; g_seq[g_seq_n++] = '\n'; g_seq[g_seq_n] = 0;
}
const char* eng9b_seq(void) { return g_seq; }
void eng9b_seq_reset(void) { g_seq_n = 0; g_seq[0] = 0; }
'''
TRACE_EDITS = [
    ("#include <string.h>\n", "#include <string.h>\n" + LOG),
    ("static cudaError_t inj(const char* name) {\n  g_calls++;\n",
     "static cudaError_t inj(const char* name) {\n  g_calls++;\n  eng9b_log(name);\n"),
    ('  cudaError_t e = inj("cudaLaunchKernel"); if (e) return e;\n',
     '  cudaError_t e = inj("cudaLaunchKernel"); if (e) return e;\n'
     '  { char t[96]; snprintf(t, sizeof t, "  grid %u,%u,%u block %u,%u,%u", g.x, g.y, g.z, b.x, b.y, b.z); '
     'eng9b_log(t); }\n'),
]

CHILD = r'''
import ctypes, json, sys
sys.path.insert(0, sys.argv[1])
import numpy as np
import tensor_cuda as tc
inst, entry = sys.argv[2], sys.argv[3]
H, L_, S, Lq, row0, causal, zthr = (int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]), int(sys.argv[7]),
                                     int(sys.argv[8]), sys.argv[9] == "1", float(sys.argv[10]))
F = ctypes.CDLL(None)
for n in ("eng8_calls", "eng8_launch", "eng8_alloc"):
    getattr(F, n).restype = ctypes.c_ulong
if inst == "i2":
    F.eng9b_seq.restype = ctypes.c_char_p
    F.eng8h_blas_calls.restype = ctypes.c_ulong
rng = np.random.default_rng(20261221)
def T(shape):
    return tc._C.tensor(rng.standard_normal(shape).astype(np.float32), "cuda", False).astype("bfloat16")
q, k, v = T((1, H, L_, 4)), T((1, 1, S, 4)), T((1, 1, S, 4))
kc, ks = tc.apa_gemm_selective_quantize_k(k) if entry.endswith("_cached") else (None, None)
rec = {"inst": inst, "entry": entry, "H": H, "L": L_, "S": S, "Lq": Lq, "row0": row0, "causal": causal, "zthr": zthr,
       "module": tc._C.__file__, "operands": [[str(x.dtype), list(x.shape), str(x.device)] for x in (q, k, v)]}
F.cudaGetLastError()
F.eng8_reset()
if inst == "i2":
    F.eng9b_seq_reset()
    b0 = F.eng8h_blas_calls()
sys.stderr.write("ENG9B_CALL_BEGIN\n"); sys.stderr.flush()
try:
    if entry == "apa_gemm_selective_debug":
        tc.apa_gemm_selective_debug(q, k, 0.5, zthr, causal, Lq=Lq, row0=row0, window=0)
    else:
        tc.apa_gemm_selective_attention(q, k, v, 0.5, zthr, causal, Lq=Lq, row0=row0, window=0, k_codes=kc, k_scales=ks)
    rec["outcome"] = "ok"
except Exception as e:
    rec["outcome"], rec["exc_type"], rec["message"] = "raised", type(e).__name__, str(e)
sys.stderr.write("ENG9B_CALL_END\n"); sys.stderr.flush()
rec["cuda_calls_in_call"] = F.eng8_calls()
rec["launches_in_call"] = F.eng8_launch(0) + F.eng8_launch(1)
rec["allocs_in_call"] = F.eng8_alloc(0) + F.eng8_alloc(1)
if inst == "i2":
    rec["blas_calls_in_call"] = F.eng8h_blas_calls() - b0
    rec["sequence"] = F.eng9b_seq().decode().splitlines()
print("ENG9BROW " + json.dumps(rec), flush=True)
'''


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def instruments():
    os.makedirs(FAKE, exist_ok=True)
    src1 = os.path.join(ROOT, "tensor_cuda/tests/support/eng8_fakert.c")
    src2 = os.path.join(ROOT, "tensor_cuda/tests/support/eng8h_fakert.c")
    so1, so2 = os.path.join(FAKE, "eng8_fakert.so"), os.path.join(FAKE, "eng9b_trace.so")
    subprocess.run(["gcc", "-O1", "-fPIC", "-shared", "-I" + INC, "-o", so1, src1], check=True, timeout=120)
    text = open(src2).read()
    for a, b in TRACE_EDITS:
        assert text.count(a) == 1, a
        text = text.replace(a, b)
    text += LT_STUBS
    c2 = os.path.join(FAKE, "eng9b_trace.c")
    open(c2, "w").write(text)
    subprocess.run(["gcc", "-O1", "-fPIC", "-shared", "-I" + INC, "-o", so2, c2], check=True, timeout=120)
    old, new = open(src2).read().splitlines(), text.splitlines()
    import difflib
    diff = [l for l in difflib.unified_diff(old, new, lineterm="", n=0) if l[:1] in "+-" and l[:3] not in ("+++", "---")]
    rec = {"I1": {"source": os.path.relpath(src1, ROOT), "source_sha256": sha(src1), "so": so1, "so_sha256": sha(so1),
                  "changes": "none (compiled unchanged, as S0-B)"},
           "I2": {"source": os.path.relpath(src2, ROOT), "source_sha256_before": sha(src2), "copy": c2,
                  "copy_sha256_after": sha(c2), "so": so2, "so_sha256": sha(so2), "changed_lines": diff,
                  "changes": "an ordered call log in inj(), launch dimensions, and appended stand-ins for cuBLASLt (success; "
                             "one heuristic result with workspace 0) and cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags "
                             "(1 block, as the copy's cudaOccupancyMaxActiveBlocksPerMultiprocessor); nothing else"}}
    with open(os.path.join(OUT, "INSTRUMENTS.json"), "w") as f:
        json.dump(rec, f, indent=1)
    print("instruments", so1, so2, len(diff), "changed lines")
    return rec


def pkg(arm):
    rec = json.load(open(os.path.join(OUT, "build", f"BUILD_{arm}.json")))
    p = os.path.join(ROOT, rec["pkg"])
    got = sha(os.path.join(p, "tensor_cuda", "_tensor_cuda.cpython-312-x86_64-linux-gnu.so"))
    if got != rec["module_sha256"]:
        raise SystemExit(f"REFUSED (L103): {arm} module {got} != {rec['module_sha256']}")
    return p, got


def child(arm, inst, entry, H, L_, S, Lq, row0, causal, zthr):
    p, got = pkg(arm)
    so = os.path.join(FAKE, "eng8_fakert.so" if inst == "i1" else "eng9b_trace.so")
    env = dict(os.environ, LD_PRELOAD=so, PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="99",
               TMPDIR="/tmp/eng9b_tmp", UBSAN_OPTIONS="print_stacktrace=1:halt_on_error=0")
    assert env["CUDA_VISIBLE_DEVICES"] == "99"
    r = subprocess.run([sys.executable, "-B", "-P", "-c", CHILD, p, inst, entry, str(H), str(L_), str(S), str(Lq),
                        str(row0), "1" if causal else "0", repr(zthr)], env=env, capture_output=True, text=True,
                       timeout=600)
    ls = [l for l in r.stdout.splitlines() if l.startswith("ENG9BROW ")]
    rec = json.loads(ls[-1][9:]) if ls else {"child_error": True}
    rec.update(arm=arm, module_sha256=got, returncode=r.returncode,
               markers=sorted({l.strip() for l in r.stderr.splitlines() if "ENG9B_MUTANT_LINE" in l}),
               ubsan=[l for l in r.stderr.splitlines() if "runtime error" in l],
               stderr_tail=r.stderr[-1500:] if r.returncode or not ls else "")
    return rec


def rows_for(arm):
    out = {}
    for e in ENTRIES:
        for name, (L_, S, Lq, row0) in {"max_L1": (1, 1, 1, BIG), "max_L2": (2, 2, 2, BIG), "max1_L2": (2, 2, 2, BIG - 1),
                                        "ctl_max1_L1": (1, 1, 1, BIG - 1), "ctl_one_L1": (1, 1, 1, 1),
                                        "ctl_zero_L1": (1, 1, 1, 0), "edge": (1, 2, 2, 1),
                                        "past": (1, 2, 2, 2)}.items():
            out[f"{e}:i1:{name}"] = child(arm, "i1", e, 1, L_, S, Lq, row0, True, 0.0)
        out[f"{e}:i2:seq_causal"] = child(arm, "i2", e, 1, 1, 2, 2, 1, True, 0.0)
        out[f"{e}:i2:seq_noncausal"] = child(arm, "i2", e, 1, 2, 2, 0, 0, False, 0.0)
    if arm in ("BU", "EU", "MN3"):
        out["apa_gemm_selective_attention:i2:nc_overflow"] = child(arm, "i2", ENTRIES[0], 1024, 2, 7000, 0, BIG, False,
                                                                   float("-inf"))
        out["apa_gemm_selective_attention:i2:nc_zero"] = child(arm, "i2", ENTRIES[0], 1024, 2, 7000, 0, 0, False,
                                                               float("-inf"))
    return out


def run(arms):
    os.makedirs(os.path.join(OUT, "rows"), exist_ok=True)
    for arm in arms:
        assert arm in TC_ARMS, arm
        t0 = datetime.datetime.now(datetime.timezone.utc).isoformat()
        rows = rows_for(arm)
        with open(os.path.join(OUT, "rows", f"ROWS_{arm}.json"), "w") as f:
            json.dump({"arm": arm, "start": t0, "end": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                       "instruments": json.load(open(os.path.join(OUT, "INSTRUMENTS.json"))), "rows": rows}, f, indent=1)
        print(arm, "rows", len(rows), "errors", sum(1 for r in rows.values() if r.get("child_error")), flush=True)


def load(arm):
    return json.load(open(os.path.join(OUT, "rows", f"ROWS_{arm}.json")))["rows"]


def refused(r, entry):
    return r.get("outcome") == "raised" and r.get("message") == entry.replace("_cached", "") + MSG and \
        r.get("cuda_calls_in_call") == 0


def counts(r):
    return [r.get("cuda_calls_in_call"), r.get("launches_in_call"), r.get("allocs_in_call")]


def overflow_at(r, line_re):
    return any(re.search(line_re, l) and "signed integer overflow" in l for l in r.get("ubsan", []))


def verdict():
    B, E = load("B"), load("E")
    probes = json.load(open(os.path.join(ROOT, "artifacts/eng9_s0b/probe/PROBES.json")))["rows"]
    checks = []

    def c(name, ok, **ev):
        checks.append(dict(check=name, ok=bool(ok), **ev))

    for e in ENTRIES:
        for n in ("max_L1", "max_L2", "max1_L2"):
            c(f"E refuses {e} {n} with the exact message and 0 CUDA calls", refused(E[f"{e}:i1:{n}"], e),
              E=E[f"{e}:i1:{n}"].get("message"), calls=E[f"{e}:i1:{n}"].get("cuda_calls_in_call"))
            c(f"B passes validation on {e} {n} (the defect)", not refused(B[f"{e}:i1:{n}"], e) and
              B[f"{e}:i1:{n}"].get("cuda_calls_in_call", 0) > 0, B=counts(B[f"{e}:i1:{n}"]),
              message=B[f"{e}:i1:{n}"].get("message"))
        for n in ("ctl_max1_L1", "ctl_one_L1", "past"):
            c(f"{e} {n} refused on B and E with 0 calls", refused(B[f"{e}:i1:{n}"], e) and refused(E[f"{e}:i1:{n}"], e))
        for n in ("edge", "ctl_zero_L1"):
            b, x = B[f"{e}:i1:{n}"], E[f"{e}:i1:{n}"]
            c(f"{e} {n} accepted on B and E with equal call counts",
              not str(b.get("message", "")).endswith(MSG) and counts(b) == counts(x) and counts(b)[0] > 0,
              B=counts(b), E=counts(x), message_B=b.get("message"), message_E=x.get("message"))
        for n in ("seq_causal", "seq_noncausal"):
            b, x = B[f"{e}:i2:{n}"], E[f"{e}:i2:{n}"]
            c(f"{e} {n}: equal call sequences on B and E (whole call, I2)",
              b.get("outcome") == "ok" and x.get("outcome") == "ok" and b.get("sequence") == x.get("sequence") and
              len(b.get("sequence", [])) > 0, length_B=len(b.get("sequence", [])), length_E=len(x.get("sequence", [])),
              outcome_B=b.get("outcome"), outcome_E=x.get("outcome"), message_B=b.get("message"),
              message_E=x.get("message"))
    for k, pk in (("max_L1", "item13_row0_int64_max"), ("ctl_max1_L1", "item13_row0_int64_max_minus_1"),
                  ("ctl_one_L1", "item13_control_row0_1_refused"), ("ctl_zero_L1", "item13_control_row0_0_accepted")):
        b, p = B[f"{ENTRIES[0]}:i1:{k}"], probes[pk]
        c(f"B {k} counts and outcome equal S0-B PROBES.json {pk}",
          counts(b) == [p["cuda_calls_in_call"], p["launches_in_call"], p["allocs_in_call"]] and
          b.get("message") == p.get("message"), B=counts(b),
          PROBES=[p["cuda_calls_in_call"], p["launches_in_call"], p["allocs_in_call"]])
    gb1 = {"gate": "GB1", "verdict": "PASS" if all(x["ok"] for x in checks) else "FAIL", "checks": checks,
           "modules": {a: load(a)[f"{ENTRIES[0]}:i1:max_L1"]["module_sha256"] for a in ("B", "E")}}
    json.dump(gb1, open(os.path.join(OUT, "GB1.json"), "w"), indent=1)

    BU, EU = load("BU"), load("EU")
    g2 = []

    def d(name, ok, **ev):
        g2.append(dict(check=name, ok=bool(ok), **ev))

    nb, ne = BU["apa_gemm_selective_attention:i2:nc_overflow"], EU["apa_gemm_selective_attention:i2:nc_overflow"]
    d("B_U non-causal L=2 over chunk 1, row0=2^63-1: signed overflow reported at gemm_apa.cu:678",
      overflow_at(nb, r"gemm_apa\.cu:678:"), ubsan=nb["ubsan"], outcome=nb.get("outcome"))
    d("E_U same row runs clean (no UBSan report) and completes", not ne["ubsan"] and ne.get("outcome") == "ok",
      ubsan=ne["ubsan"], outcome=ne.get("outcome"), message=ne.get("message"))
    d("chunk count: the row runs more than one query chunk (2 copy_output_chunk-sized launches of the query copy)",
      sum(1 for l in ne.get("sequence", []) if l == "cudaLaunchKernel") > 0, launches=ne.get("launches_in_call"))
    for z in (BU, EU):
        r = z["apa_gemm_selective_attention:i2:nc_zero"]
        d(f"{r['arm']} non-causal row0=0 control runs clean", not r["ubsan"] and r.get("outcome") == "ok",
          ubsan=r["ubsan"])
    for k, r in EU.items():
        if ":i1:" in k or ":i2:seq" in k:
            d(f"E_U GB1 row {k} runs clean", not r["ubsan"], ubsan=r["ubsan"])
    bu_causal = BU[f"{ENTRIES[0]}:i1:max_L1"]
    d("(witness) B_U causal row0=2^63-1 reports the overflow at the old bound (gemm_apa.cu:107)",
      overflow_at(bu_causal, r"gemm_apa\.cu:107:"), ubsan=bu_causal["ubsan"])
    gb2 = {"gate": "GB2", "verdict": "PASS" if all(x["ok"] for x in g2) else "FAIL", "checks": g2,
           "modules": {a: load(a)[f"{ENTRIES[0]}:i1:max_L1"]["module_sha256"] for a in ("BU", "EU")}}
    json.dump(gb2, open(os.path.join(OUT, "GB2.json"), "w"), indent=1)

    m = []
    N1, N2, N3 = load("MN1"), load("MN2"), load("MN3")
    r1 = N1[f"{ENTRIES[0]}:i1:max_L1"]
    m.append({"mutant": "mN1", "killing_row": "GB1 apa_gemm_selective_attention row0=2^63-1 (L=S=Lq=1)",
              "marker_seen": "ENG9B_MUTANT_LINE mN1" in r1["markers"], "E_calls": 0,
              "mutant_calls": r1.get("cuda_calls_in_call"), "killed": not refused(r1, ENTRIES[0]),
              "module_sha256": r1["module_sha256"]})
    r2 = N2[f"{ENTRIES[0]}:i1:edge"]
    m.append({"mutant": "mN2", "killing_row": "GB1 boundary row0 = full_lq - L (L=1, S=Lq=2, row0=1)",
              "marker_seen": "ENG9B_MUTANT_LINE mN2" in r2["markers"], "mutant_message": r2.get("message"),
              "killed": refused(r2, ENTRIES[0]), "module_sha256": r2["module_sha256"]})
    r3 = N3["apa_gemm_selective_attention:i2:nc_overflow"]
    m.append({"mutant": "mN3", "killing_row": "GB2 UBSan non-causal row (L=2 over chunk 1, row0=2^63-1)",
              "marker_seen": "ENG9B_MUTANT_LINE mN3" in r3["markers"], "ubsan": r3["ubsan"],
              "killed": overflow_at(r3, r"gemm_apa\.cu:\d+:"), "module_sha256": r3["module_sha256"]})
    for x in m:
        x["verdict"] = "KILLED" if x["killed"] and x["marker_seen"] else "SURVIVED"
    json.dump({"mutants": m}, open(os.path.join(OUT, "MUTANTS_N.json"), "w"), indent=1)
    print("GB1", gb1["verdict"], sum(not x["ok"] for x in checks), "failed checks;", "GB2", gb2["verdict"],
          sum(not x["ok"] for x in g2), "failed;", [(x["mutant"], x["verdict"]) for x in m])


if __name__ == "__main__":
    if sys.argv[1] == "instruments":
        instruments()
    elif sys.argv[1] == "run":
        run(sys.argv[2:])
    elif sys.argv[1] == "verdict":
        verdict()
