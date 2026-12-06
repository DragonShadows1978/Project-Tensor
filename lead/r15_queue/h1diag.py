import os, sys
import numpy as np
import tensor_cuda as tc
print("module", tc._C.__file__)
print("CVD", repr(os.environ.get("CUDA_VISIBLE_DEVICES")))
for name, fn in [("tensor_cuda", lambda: tc.tensor(np.zeros((2, 3), np.float32), device="cuda")),
                 ("zeros_cuda", lambda: tc.zeros([2, 3], device="cuda"))]:
    try:
        fn(); print(name, "accepted")
    except Exception as e:
        print(name, type(e).__name__, str(e).splitlines()[0])
