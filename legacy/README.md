# Legacy files

Most of these files date from Project-Tensor's first life as a CuPy autograd library (January to June 2026), before the
native C++/CUDA engine in [`tensor_cuda/`](../tensor_cuda/) replaced it. Two are July 2026 notes on an early Gemma-4
adapter for that engine. They moved here from the repository root in
December 2026 so that the root shows the current project. Their history is intact: `git log --follow legacy/<file>`
shows it.

| File | What it is |
|---|---|
| `tensor.py`, `tensor_gpu.py` | The first CPU and CuPy tensor modules, superseded by `tensor_gpu_v2/` and then by `tensor_cuda/` |
| `test_*.py`, `adversarial_test_tensor_gpu_v2_phase5.py`, `reproduce_bugs.py`, `validate_turboquant.py` | Tests and scripts for the CuPy implementation (phases 4 to 6, TurboQuant) |
| `phase5_final_report.md`, `test_results.md`, `implementation_plan.md`, `research_findings.md` | Reports and plans from the CuPy phases |
| `requirements.txt` | The CuPy implementation's requirements |
| `GEMMA4_ADAPTER_SUMMARY.md`, `BugsList` | July 2026 notes on an early Gemma-4 adapter for `tensor_cuda` (a copy of the summary is also in `external/kimi-swarm/`) |

The engine's test suites (`tensor_cuda/tests`, `tc_signal/tests` and `tests/`) do not include these files. An unscoped
`pytest` from the repository root still collects the seven `test_*.py` files: the same 64 test IDs as before, now under
`legacy/`. The empty `__init__.py` keeps the repository root on the import path, so they import `tensor_gpu_v2` as they
did at the root. They need CuPy and a CUDA device; `test_autograd_regressions_phase6.py` and `test_new_features.py` also
need PyTorch.

The CuPy package itself, `tensor_gpu_v2/`, and the `pyproject.toml` that packages it stay at the root: other code
imports `tensor_gpu_v2` from there, and the root `pyproject.toml` also anchors the test runner. See
[the legacy API notes](../docs/LEGACY_TENSOR_GPU_V2.md).
