"""Check the training entry before CUDA dispatch."""
# ENG-DNPF1-F3 (2026), host shape witnesses. Local GDNC limits and frozen slots.
import pytest
import tensor_cuda as tc


def operands(B=1, L=2, H=2, J=1, K=8, V=4):
    return [(B,L,J,K)]*2 + [(B,L,H,V)] + [(B,L,H)]*2 + [(H,)]*2


def refuse(shapes, reason, half=None, active=None):
    xs = [tc.zeros(shape, device="cpu", dtype="float16" if half==i else "float32")
          for i, shape in enumerate(shapes)]
    if active is not None:
        xs[active].requires_grad = True
    with pytest.raises(RuntimeError, match="gated_delta_chunked: .*"+reason):
        tc.gated_delta_chunked(*xs)


@pytest.mark.parametrize("i", range(7))
def test_dtype_and_mismatch(i):
    shapes = operands()
    refuse(shapes, "fp32", half=i)
    shapes[i] = (1,3,2,4) if i==2 else (*shapes[i][:-1], shapes[i][-1]+1)
    refuse(shapes, "shape mismatch")


@pytest.mark.parametrize("i", range(5))
def test_rank(i):
    shapes = operands()
    shapes[i] = (*shapes[i],1)
    refuse(shapes, "ranks")


@pytest.mark.parametrize("change", [dict(L=0), dict(H=3,J=2), dict(K=257), dict(V=257),
                                     dict(B=65536), dict(H=65536), dict(J=0), dict(B=0),
                                     dict(H=0), dict(K=0), dict(V=0)])
def test_limits(change):
    refuse(operands(**change), "invalid extents")


@pytest.mark.parametrize("i", [5,6])
def test_frozen(i):
    refuse(operands(), "frozen", active=i)


def test_host():
    refuse(operands(), "host storage")
