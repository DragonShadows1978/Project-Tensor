import hashlib
import inspect
import json
import os
from pathlib import Path
import resource
import sys


production_package_parent = Path("/mnt/ForgeRealm/Project-Tensor/tensor_cuda")
limit_bytes = 8_000_000_000
if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
    raise SystemExit("CUDA_VISIBLE_DEVICES must be empty")
memory_kib = next(
    int(line.split()[1])
    for line in Path("/proc/meminfo").read_text().splitlines()
    if line.startswith("MemAvailable:")
)
if memory_kib * 1024 < 12 * 1024**3:
    raise SystemExit("MemAvailable is below 12 GiB")
resource.setrlimit(resource.RLIMIT_AS, (limit_bytes, limit_bytes))
sys.path.insert(0, str(production_package_parent))
import tensor_cuda as tc


def signature(obj):
    if obj is None:
        return None
    try:
        return str(inspect.signature(obj))
    except (ValueError, TypeError):
        return (obj.__doc__ or "").splitlines()[0]


public = (
    "apa_selective_attention_sp", "quantize_sp2_keys", "apa_eb2b_quantize",
    "apa_eb2b", "apa_eb3", "apa_eb3_pitched", "apa_eb4", "apa_eb4_pitched",
    "apa_selective_attention", "apa_selective_attention_int4",
    "apa_int4_sdpa_noncausal", "apa_gemm_selective_attention",
    "apa_gemm_selective_quantize_k", "apa_selective_attention_sink",
    "apa_blend_softmax", "apa_blend_softmax_sink", "apa_quant_attention",
    "apa_selective_fwd_train", "apa_selective_train",
)
native = (
    "apa_selective_attention_sp", "apa_selective_attention_sp_epsilon",
    "apa_selective_attention_sp_d1", "apa_selective_attention_sp_d1_packed",
    "apa_quantize_gather",
)
spo2 = (
    "run", "packed_run", "packed_prefill", "packed_prepare_pitched",
    "packed_append_pitched", "eb2b_run", "eb3_run", "eb3_run_pitched",
    "eb4_run", "eb4_run_pitched",
)
paths = [Path(tc.__file__), Path(tc._C.__file__), Path(tc._spo2.__file__)]
if any(not path.resolve().is_relative_to(production_package_parent) for path in paths):
    raise SystemExit("Resolved a module outside production")
print(json.dumps({
    "visibility": os.environ["CUDA_VISIBLE_DEVICES"],
    "address_space_limit_bytes": resource.getrlimit(resource.RLIMIT_AS),
    "mem_available_kib": memory_kib,
    "modules_sha256": {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths},
    "public": {name: signature(getattr(tc, name, None)) for name in public},
    "packed_attention": signature(tc.apa_packed.packed_attention),
    "workspace_append": signature(tc.ApaSpq1Workspace.append),
    "workspace_append_pitched": signature(tc.ApaSpq1Workspace.append_pitched),
    "native": {name: signature(getattr(tc._C, name, None)) for name in native},
    "spo2": {name: signature(getattr(tc._spo2, name, None)) for name in spo2},
}, indent=2))
