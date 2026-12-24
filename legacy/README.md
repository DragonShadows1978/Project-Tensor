# Legacy files

These files date from Project-Tensor's first life as a CuPy autograd library (January to June 2026), before the native
C++/CUDA engine in [`tensor_cuda/`](../tensor_cuda/) replaced it. They moved here from the repository root in
December 2026 so that the root shows the current project. Their history is intact: `git log --follow legacy/<file>`
shows it.

| File | What it is |
|---|---|
| `tensor.py`, `tensor_gpu.py` | The first CPU and CuPy tensor modules, superseded by `tensor_gpu_v2/` and then by `tensor_cuda/` |
| `test_*.py`, `adversarial_test_tensor_gpu_v2_phase5.py`, `reproduce_bugs.py`, `validate_turboquant.py` | Tests and scripts for the CuPy implementation (phases 4 to 6, TurboQuant) |
| `phase5_final_report.md`, `test_results.md`, `implementation_plan.md`, `research_findings.md` | Reports and plans from the CuPy phases |
| `requirements.txt` | The CuPy implementation's requirements |
| `GEMMA4_ADAPTER_SUMMARY.md`, `BugsList` | Notes on an early Gemma-4 adapter (a copy of the summary is also in `external/kimi-swarm/`) |

None of these is part of any current test run. The tests were written against the CuPy implementation; to run them,
install CuPy and put the repository root on `PYTHONPATH`.

The CuPy package itself, `tensor_gpu_v2/`, and the `pyproject.toml` that packages it stay at the root: other code
imports `tensor_gpu_v2` from there, and the root `pyproject.toml` also anchors the test runner. See
[the legacy API notes](../docs/LEGACY_TENSOR_GPU_V2.md).
