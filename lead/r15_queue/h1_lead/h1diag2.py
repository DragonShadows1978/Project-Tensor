import os, sys
import numpy as np
import tensor_cuda as tc
print("module", os.path.basename(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(tc._C.__file__))))))
for name, fn in [("zeros_cuda", lambda: tc.zeros([2, 3], device="cuda"))]:
    try:
        fn(); print(name, "accepted")
    except Exception as e:
        print(name, type(e).__name__, str(e).splitlines()[0])
