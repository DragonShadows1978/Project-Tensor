"""Import the exported non-packed build and exercise the R9 public stubs."""
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / 'artifacts/apa_ds1port_impl'


def main():
    assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
    import tensor_cuda as tc
    build = json.loads((ART / 'BUILD_P_nonpacked.json').read_text())
    module = Path(tc._C.__file__).resolve()
    assert module == ROOT / build['module']
    assert hashlib.sha256(module.read_bytes()).hexdigest() == build['module_sha256']
    assert tc._spo2 is None

    def allocated(*args, **kwargs):
        raise AssertionError('stub allocated')

    tc.zeros = allocated
    results = {}
    for name in ('apa_eb3_pitched', 'apa_eb4_pitched'):
        assert name not in tc.__all__
        try:
            getattr(tc, name)(None, S=1, valid_rows=1)
        except RuntimeError as error:
            actual = str(error)
        else:
            raise AssertionError(name)
        expected = f'tensor_cuda: {name} is packed APA API; this tensor_cuda module was built without TC_APA_PACKED'
        assert actual == expected
        results[name] = actual
    print(json.dumps(dict(module_sha256=build['module_sha256'], stubs=results), indent=2))


if __name__ == '__main__':
    main()
