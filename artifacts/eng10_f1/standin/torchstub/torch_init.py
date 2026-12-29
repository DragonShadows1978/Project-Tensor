import ctypes, types
class T:
    device = types.SimpleNamespace(index=0)
    def __init__(self, n, v=0.0): self.n, self.b = n, (ctypes.c_float*n)(*[v]*n)
    def data_ptr(self): return ctypes.addressof(self.b)
    def element_size(self): return 4
    def cpu(self): return self
    def tolist(self): return list(self.b)
    def _p(self):
        import tcs_producer as P
        return P.Producer(self, (self.n,))
    def __dlpack_device__(self): return (2, 0)
    def __dlpack__(self, **k): return self._p().__dlpack__(**k)
def ones(n, device=None): return T(n, 1.0)
def zeros(n, device=None): return T(n)
def empty_like(t): return T(t.n, t.b[0])
_L = ctypes.CDLL(None)
class cuda:
    synchronize = staticmethod(lambda: _L.cudaStreamSynchronize(None) and None)
    _sleep = staticmethod(lambda n: _L.fake_sleep(ctypes.c_long(int(n/50))))
