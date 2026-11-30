"""Historical pytest cases."""

from pathlib import Path
import runpy
import sys

_origin = Path(__file__).resolve().parents[2] / 'tensor_cuda/tests/test_apa_p1f2_cpu.py'
sys.path.insert(0, str(_origin.parent))
globals().update({name: value for name, value in runpy.run_path(str(_origin)).items()
                  if not name.startswith(("__", "test_"))})


def test_r6_compile_probe_fails_on_the_base_tree_and_compiles_after(tmp_path):
    assert NVCC.exists(), "nvcc 12.6 is the probe's compiler"
    assert (BASE_TREE / "tensor_cuda/include/tc/ops.h").exists(), f"stage the base tree at {BASE_TREE} (git archive)"
    (tmp_path / "base").mkdir()
    (tmp_path / "after").mkdir()
    base = r6_compile(BASE_TREE, tmp_path / "base")
    assert base.returncode != 0 and 'cannot deduce "auto" type' in base.stdout + base.stderr, \
        (base.returncode, (base.stdout + base.stderr)[-2000:])
    after = r6_compile(ROOT, tmp_path / "after")
    assert after.returncode == 0, (after.stdout + after.stderr)[-2000:]
