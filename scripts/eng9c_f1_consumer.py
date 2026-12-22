"""ENG9-A GA6 consumer arm: one consumer's gradient step on one TensorCUDA build, in its own process.

  python3 -B -P scripts/eng9a_consumer.py voice <tensor_cuda pkg parent> <tc_signal pkg parent> <out dir>
  python3 -B -P scripts/eng9a_consumer.py grapa <tensor_cuda pkg parent> - <out dir>
      [--no-save]   host proof: record definedness only, write no arrays

voice: Voice's wave_with_grad (274 eligible weight views + s_d, checkpoint=True) and loss_and_backward on HP1 line
  LJ001-0004 / af_jessica against her clip (human_target), exactly as Voice's KV-GH1 line_run calls them
  (engine/kokoro_tc/tests/test_grad.py line_run, load_model and line_case; Voice code imported read-only from its root).
  Saved: each view's gradient and s_d's. Frozen check: every cached model weight (model._w) that is a TensorCUDA
  tensor, counted by .grad defined.
grapa: GRAPA's production model GRAPA_MLA(MLAConfig200) built under np.random.seed(0), AdamW(model.parameters()),
  then one step of train.py's loop body (zero_grad, logits = model(x), nll_loss with weights, backward) on a 2 x 256
  batch whose input ids are distinct (a seeded permutation of the 8192 ids) and whose targets are seeded. Saved: each
  parameter's gradient. Frozen check: the loss weights, the int64 targets and the RoPE tables the forward used
  (tensor_cuda.functional._rope_cache), counted by .grad defined.
Prints one line "ENG9A_CONSUMER <json>": module paths and sha256, grad mode, per-array dtype, shape, nonzero and
distinct counts, sha256 of the bytes, and the frozen counts. Arrays go to <out dir>/<i>.npy with an index.json.

Prior art: the KV-GH1 gate wiring (Voice, this file's source of the call sequence) and GRAPA's train.py step (both
read-only). No other prior art known to me.
"""
import hashlib
import json
import os
import sys
import time

VOICE = "/mnt/ForgeRealm/Project-Voice"
GRAPA = "/mnt/ForgeRealm/GRAPA-Native-LLM"
VOICE_SITE = VOICE + "/research/.venv/lib/python3.12/site-packages"
STOCK = VOICE + "/OnscreenReader/voices/kokoro/kokoro-v1.0.onnx"
PACK = VOICE + "/OnscreenReader/voices/kokoro/voices-v1.0.bin"
KOKORO_SO = VOICE + "/artifacts/p1v1/build/shipped-dbe9d016c2dcc863/libkokoro_cuda.so"
CAPTURE_SO = VOICE + "/artifacts/p1v2/build/capture-dc5735fac3fc634f/libkvtc_capture.so"
VOICE_CASE = ("af_jessica", "LJ001-0004")
GRAPA_B, GRAPA_L, GRAPA_SEED = 2, 256, 20261221

import numpy as np  # noqa: E402

tc = None
SAVE = True
OUT = None


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def stats(a):
    a = np.ascontiguousarray(a)
    flat = a.reshape(-1)
    return {"dtype": a.dtype.str, "shape": list(a.shape), "nonzero": int(np.count_nonzero(flat)),
            "distinct": int(np.unique(flat).size) if flat.size <= 1 << 22 else int(np.unique(flat[:1 << 22]).size),
            "sha256": hashlib.sha256(a.tobytes()).hexdigest()}


def emit(rec, arrays):
    rec["arrays"] = {}
    if SAVE:
        os.makedirs(OUT, exist_ok=True)
    index = {}
    for i, (name, a) in enumerate(arrays):
        rec["arrays"][name] = stats(a)
        if SAVE:
            np.save(os.path.join(OUT, f"{i}.npy"), np.ascontiguousarray(a))
            index[name] = f"{i}.npy"
    if SAVE:
        with open(os.path.join(OUT, "index.json"), "w") as f:
            json.dump(index, f)
    rec["end"] = time.time()
    print("ENG9A_CONSUMER " + json.dumps(rec), flush=True)


def voice(rec):
    sys.path.insert(2, VOICE)
    sys.path.append(VOICE_SITE)
    import tc_signal as ts
    from engine.kokoro_tc import grad
    from engine.kokoro_tc.model import GraphWeights, KokoroTC
    rec["tc_signal_module"] = {"path": ts._C.__file__, "sha256": sha_file(ts._C.__file__)}
    rec["voice_grad_py_sha256"] = sha_file(grad.__file__)
    model = KokoroTC(weights=GraphWeights(path=STOCK, residency="fp32"), kokoro_so=KOKORO_SO, capture_so=CAPTURE_SO)
    rec["kokoro_so_sha256"] = model.kc.sha256
    voice_id, line_id = VOICE_CASE
    rows = {r["id"]: r for r in json.loads(open(VOICE + "/artifacts/hp1/lines.json").read())}
    tokens = rows[line_id]["token_ids"]
    with np.load(PACK, allow_pickle=False) as pack:
        vp = pack[voice_id]
    style = np.ascontiguousarray(vp[min(len(tokens), len(vp)) - 1], dtype=np.float32)
    k1 = np.load(f"{VOICE}/artifacts/hp1/renders/{voice_id}/{line_id}/B/K1_post.npy", allow_pickle=False)
    inp = grad.decoder_inputs(model, tokens, style, k1, seed_key=(line_id, voice_id))
    target = grad.human_target(line_id, voice_id)
    names = grad.eligible_names()
    rec["case"] = {"voice": voice_id, "line": line_id, "tokens": len(tokens), "trained_views": len(names)}
    wave = grad.wave_with_grad(model, inp, inp["s_d"], params=names, checkpoint=True)
    rec["loss"] = grad.loss_and_backward(wave, target["target"], target["pairs"])
    rec["run"] = grad.last_run(model)
    g = grad.collect_grads(model, names)
    frozen = [(k, w) for k, w in model._w.items() if isinstance(w, tc.Tensor)]
    rec["frozen"] = {"kind": "model._w cached weights", "count": len(frozen),
                     "grad_defined": sum(w.grad is not None for _, w in frozen),
                     "requires_grad": sum(bool(w.requires_grad) for _, w in frozen)}
    return [(k, g[k]) for k in sorted(g)]


def grapa(rec):
    sys.path.insert(1, GRAPA)
    from tensor_cuda import functional as F
    from tensor_cuda.optim import AdamW
    from grapa.model_mla import GRAPA_MLA, MLAConfig200
    from grapa.loss import nll_loss
    cfg = MLAConfig200()
    np.random.seed(0)
    model = GRAPA_MLA(cfg)
    opt = AdamW(model.parameters(), lr=1e-4)
    rng = np.random.default_rng(GRAPA_SEED)
    x = rng.permutation(cfg.vocab)[:GRAPA_B * GRAPA_L].reshape(GRAPA_B, GRAPA_L).astype(np.int64)
    y = rng.integers(0, cfg.vocab, (GRAPA_B, GRAPA_L)).astype(np.int64)
    w = (rng.random((GRAPA_B, GRAPA_L)) + 0.5).astype(np.float32)
    rec["case"] = {"geometry": "MLAConfig200", "batch": GRAPA_B, "window": GRAPA_L, "seed": GRAPA_SEED,
                   "distinct_input_ids": int(np.unique(x).size), "n_params_cfg": int(cfg.n_params())}
    opt.zero_grad()
    target = tc.tensor(y, dtype="int64")
    target_weights = tc.tensor(w, dtype="float32")
    logits = model(x, refine_percentile=1.0)
    loss = nll_loss(logits, target, weights=target_weights)
    loss.backward()
    rec["loss"] = float(np.asarray(loss.numpy(), np.float64)) if SAVE else None
    params = list(model.named_parameters()) if hasattr(model, "named_parameters") else \
        [(str(i), p) for i, p in enumerate(model.parameters())]
    missing = [n for n, p in params if p.grad is None]
    rec["params"] = {"count": len(params), "missing_grad": missing[:20], "missing_count": len(missing)}
    rope = [t for pair in F._rope_cache.values() for t in pair]
    frozen = [target_weights, target] + rope
    rec["frozen"] = {"kind": "loss weights, targets, RoPE tables", "count": len(frozen),
                     "grad_defined": sum(t.grad is not None for t in frozen),
                     "requires_grad": sum(bool(t.requires_grad) for t in frozen)}
    return [(n, p.grad.numpy()) for n, p in params if p.grad is not None] if SAVE else []


def main():
    global tc, SAVE, OUT
    kind, pkg, tcsig, OUT = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
    SAVE = "--no-save" not in sys.argv
    sys.path.insert(0, pkg)
    if tcsig != "-":
        sys.path.insert(1, tcsig)
    import tensor_cuda
    tc = tensor_cuda
    rec = {"kind": kind, "start": time.time(), "module": {"path": tc._C.__file__, "sha256": sha_file(tc._C.__file__)},
           "grad_enabled": tc.is_grad_enabled(), "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
           "NVIDIA_TF32_OVERRIDE": os.environ.get("NVIDIA_TF32_OVERRIDE"), "save": SAVE}
    arrays = voice(rec) if kind == "voice" else grapa(rec)
    emit(rec, arrays)


if __name__ == "__main__":
    main()
