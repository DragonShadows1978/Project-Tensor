"""Run the sealed worker preparations to their CUDA boundaries on exported P."""
import hashlib
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from apa_ds1def_common import ART, MODELS, R2_ART, ROOT, put, read, sha
from apa_ds1def_step import check_seal
from apa_ds1def_cpu import limit_address_space


class DeviceBoundary(Exception):
    def __init__(self, **fields):
        self.fields = fields


def lease_argument_check(argv, *, check):
    assert argv == ["forge-gpu-lease-check", "--require-held"] and check
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""


def prep():
    limit_address_space()
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    assert os.environ["DS1PORT_ARM"] == "P"
    import apa_ds1def_step as step
    import port_runtime as rt

    manifest = check_seal()
    with patch.object(rt, "subprocess", SimpleNamespace(run=lease_argument_check)):
        tc, torch, np, arms, common, _ = rt.boot()

    import legacy_identity
    import session_gpu

    native = Path(tc._C.__file__).resolve()
    assert native == ROOT / rt.build_record()["module"]
    assert sha(native) == rt.build_record()["module_sha256"]
    corpus = common.corpus_ids()
    rows = {}
    real_tensor = tc.tensor

    def tensor_boundary(array, *, dtype):
        host = real_tensor(array, dtype=dtype, device="cpu")
        raise DeviceBoundary(gpu_call="tensor_cuda.tensor", operand_shape=list(host.shape),
                             operand_dtype=host.dtype,
                             input_sha256=hashlib.sha256(array.tobytes()).hexdigest())

    def pooling_boundary(enabled):
        assert enabled is False
        raise DeviceBoundary(gpu_call="tensor_cuda.set_alloc_pooling(False)")

    def metrics_boundary(tensor):
        assert tuple(tensor.shape)[0] == manifest["quality"]["per_window"]
        raise DeviceBoundary(gpu_call="Torch Tensor.cuda", operand_shape=list(tensor.shape),
                             operand_dtype=str(tensor.dtype))

    def expect(label, call, target, name, *, flag=True, **fields):
        with patch.object(target, name[0], name[1]), patch.dict(os.environ, {}, clear=False):
            if flag:
                os.environ["TC_APA_SP"] = "1"
            else:
                os.environ.pop("TC_APA_SP", None)
            try:
                call()
            except DeviceBoundary as boundary:
                rows[label] = dict(boundary.fields, **fields)
            else:
                raise AssertionError((label, "GPU boundary not reached"))

    for key in ("01", "02", "03"):
        expect(f"identity-{key}", lambda: legacy_identity.capture(key),
               tc, ("tensor", tensor_boundary))

    for label, line in manifest["lines"].items():
        stage, key = line["step"], line["key"]
        if stage == "pitch" and "/" not in key:
            expect(label, lambda: session_gpu.prefix_fixture(key, "session"),
                   tc, ("tensor", tensor_boundary), flag=False)
        elif stage == "mutant" and key != "MD7":
            expect(label, lambda: session_gpu.prefix_fixture("distinct", "session"),
                   tc, ("tensor", tensor_boundary), flag=False)
        elif stage == "speed" and key.endswith("/01") or stage == "copy" or key == "MD7":
            model, start = (key.split("/")[:2] if key != "MD7" else ("q17", "2048"))
            start = int(start)
            stop = start + 104
            capacity = line.get("cache_capacity", stop)
            assert len(corpus[:stop + 1]) == stop + 1 and capacity >= stop
            config = read(Path(common.T.MODELS[MODELS[model]]) / "config.json")
            for role in sorted({role for _, role in line["runs"]}):
                ctx = arms.Ctx(MODELS[model], SimpleNamespace(**config), role, capacity, seed_at=start)
                assert ctx.cap == capacity and ctx.scale == 128 ** -0.5
                expect(label + "/" + role,
                       lambda: session_gpu.speed_or_copy(stage if key != "MD7" else "copy",
                                                        key if key != "MD7" else "q17/2048", role,
                                                        capacity=capacity),
                       tc, ("set_alloc_pooling", pooling_boundary),
                       model=model, role=role, start=start, capacity=ctx.cap,
                       tokens_sha256=hashlib.sha256(corpus[:stop + 1].tobytes()).hexdigest())
        elif stage in ("pitch", "quality") and "/" in key:
            model, value = key.split("/")
            if stage == "quality" or len(value) < 3:
                token_ids = common.window_ids(common.T.WIN8K, int(value))
            else:
                token_ids = corpus[:int(value) + 105]
            expect(label, lambda: session_gpu.model_logits(stage, key, "SESSION"),
                   tc, ("set_alloc_pooling", pooling_boundary),
                   model=model, token_count=len(token_ids),
                   tokens_sha256=hashlib.sha256(token_ids.tobytes()).hexdigest())

    with patch.dict(os.environ, {}, clear=False):
        os.environ.pop("TC_APA_SP", None)
        try:
            session_gpu.lifecycle()
        except RuntimeError as exc:
            assert str(exc).startswith("ApaDecodeSession: cudaGetDevice failed:"), str(exc)
            rows["contract-01"] = dict(gpu_call="cudaGetDevice", observed_error=str(exc))
        else:
            raise AssertionError("lifecycle crossed the device-only boundary")

    for model in ("q17", "q4"):
        receipt = R2_ART / "gpu" / f"quality-{model}-00"
        assert (receipt / "P-SESSION-logits.npz").is_file()
        with patch.object(rt, "OUT", receipt):
            expect(f"quality-{model}-00/metrics", step.quality_metrics, torch.Tensor,
                   ("cuda", metrics_boundary), operand_source=str(receipt.relative_to(ROOT)))

    catalogue = read(ART / "G0_CPU_CATALOGUE.json")["g7-suites"]["arms"]["P"]["ids"]
    for suffix, paths in manifest["contracts"].items():
        ids = [node for node in catalogue if node.split("::", 1)[0] in paths]
        assert {node.split("::", 1)[0] for node in ids} == set(paths)
        rows[f"contract-{suffix}"] = dict(collect_only=True, test_ids=ids)
    rows["suite"] = dict(collect_only=True, registered_gpu_shards=len(manifest["suite"]),
                         cpu_catalogue_ids=len(catalogue), prior_gpu_only_ids="A2 derivation")
    put(ART / "CPU_OPERAND_PREP.json", dict(rows=rows, module_sha256=sha(native), exit=0,
                                            gpu_visibility="", gpu_executed=False))
    print("CPU operand preparations", len(rows))


if __name__ == "__main__":
    prep()
