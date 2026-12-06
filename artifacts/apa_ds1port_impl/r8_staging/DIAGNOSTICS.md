# Run the four A9.1 diagnostics first

From the r7 worktree root after its queue has finished, the lead can run the probes from the verified r8R scratch export and keep the active r7 seal in place. The following uses the same staged argv and the real lease wrapper, with live GPU output folders bound at the sealed relative path. Run this as the lead on the GPU host.

```bash
live="$PWD"
probe=/tmp/ds1port_a9.zQqoqU/export-R
stage="$live/artifacts/apa_ds1port_impl/r8_staging"
(cd "$probe" && sha256sum -c "$stage/R/APPLIED.sha256") || exit
env -u FORGE_GPU_DRY_RUN bwrap --bind / / --dev-bind /dev /dev \
  --ro-bind "$probe" "$probe" \
  --ro-bind "$live/tensor_cuda/build-ds1port" "$probe/tensor_cuda/build-ds1port" \
  --bind "$live/artifacts/apa_ds1port_impl/gpu" "$probe/artifacts/apa_ds1port_impl/gpu" \
  --chdir "$probe" -- python3 -B - <<'PY'
import json
from pathlib import Path
import subprocess

stage = Path("artifacts/apa_ds1port_impl")
manifest = json.loads((stage / "STAGED_MANIFEST.json").read_text())
for label in manifest["a9"]["first"]:
    job = manifest["lines"][label]
    subprocess.run(job["argv"], check=True)
    data = json.loads((Path(job["out"]) / "memory.json").read_text())
    if data["outcome"] not in {"prefill_complete", "allocation_failed"}:
        raise SystemExit(f"{label} returned {data['outcome']}: {data.get('error')}")
PY
```

The samples begin with the live `br.nbytes()` at prefill entry and carry device free/total, current and peak Torch counters and resident cache bytes. The index in `failure.sample` identifies the pre-allocation sample, before the engine's pressure retry. Use that row's free bytes and current Torch counters with `failure.requested_bytes` in the registered A9.2 inequality. A `diagnostic_error` is an incomplete receipt and leaves the fork undecided. The existing engine pool profiler synchronizes on every sample and can change free memory, so the probe records the passive pool fields as `not exposed`.

If every failed allocation meets A9.2, or all four prefill probes complete, apply C. If any failed allocation misses the inequality, apply R. The four identical probe jobs in either manifest use those same accepted r8 folders.
