"""Count prefix payload copied from the registered layer backing stores."""
from contextlib import contextmanager
import math


TORCH_COVERAGE = {
    "cat/stack": ("cat", "stack", "_stack", "column_stack", "hstack", "vstack", "dstack"),
    "repeat/repeat_interleave": ("repeat", "repeat_interleave", "index_select"),
    "expand followed by a copy": ("expand_copy", "clone", "copy", "copy_", "_to_copy"),
    "clone/contiguous": ("clone", "contiguous"),
    "dtype/device conversion": ("_to_copy", "to", "type_as"),
    "indexed/sliced copy": ("index", "_unsafe_index", "index_select", "gather", "take",
                            "take_along_dim", "masked_select", "slice_copy", "select_copy",
                            "narrow_copy", "as_strided_copy", "unfold_copy", "split_copy",
                            "split_with_sizes_copy", "unbind_copy", "index_copy", "index_copy_",
                            "index_put", "index_put_", "_index_put_impl_", "masked_scatter",
                            "masked_scatter_", "slice_scatter", "select_scatter", "as_strided_scatter"),
}
MANY = {"cat", "stack", "_stack", "column_stack", "hstack", "vstack", "dstack"}
MUTATING = {"copy_", "index_copy_", "index_put_", "_index_put_impl_", "masked_scatter_"}
SELECT = {"index", "_unsafe_index", "index_select", "gather", "take", "take_along_dim", "masked_select",
          "slice_copy", "select_copy", "narrow_copy", "as_strided_copy", "unfold_copy",
          "split_copy", "split_with_sizes_copy", "unbind_copy"}
SCATTER = {"index_copy", "index_copy_", "index_put", "index_put_", "_index_put_impl_",
           "masked_scatter", "masked_scatter_", "slice_scatter", "select_scatter", "as_strided_scatter"}


class PrefixCopies:
    def __init__(self, torch, layout):
        self.torch = torch
        self.rows = []
        self.caches = {cache["base"]: (f'{row["layer"]}/{cache["name"]}', cache)
                       for row in layout for cache in row["caches"]}
        self.operations = {op for entries in TORCH_COVERAGE.values() for op in entries}
        self.position = 0

    def begin(self, position):
        self.rows.clear()
        self.position = position

    def lookup(self, address):
        if address in self.caches:
            return self.caches[address]
        return next((entry for base, entry in self.caches.items()
                     if base < address < base + entry[1]["bytes"]), None)

    # PyTorch TorchDispatchMode (PyTorch, Paszke et al., 2019; API year
    # unverified) and NumPy strides (Harris et al., 2020). Reuse ATen dispatch
    # and strided metadata; this observer assigns prefix head IDs to source rows.
    def source_view(self, cache, address, shape, stride, item):
        b, kvh, capacity, *_ = cache["shape"]
        row_bytes = cache["bytes"] // (b * kvh * capacity)
        assert row_bytes % item == 0 and (address - cache["base"]) % item == 0
        torch = self.torch
        labels = torch.zeros((b * kvh, capacity, row_bytes // item), dtype=torch.int16, device="cpu")
        labels[:, :self.position] = torch.arange(1, b * kvh + 1, dtype=torch.int16)[:, None, None]
        return labels.as_strided(tuple(shape), tuple(stride), (address - cache["base"]) // item)

    def record(self, op, entry, parts, item):
        _, desc = entry
        counts = None
        for labels in parts:
            n = self.torch.bincount(labels.reshape(-1).long(), minlength=math.prod(desc["shape"][:2]) + 1)[1:]
            counts = n if counts is None else counts + n
        if counts is not None:
            self.record_bytes(op, entry, (counts * item).tolist())

    def record_bytes(self, op, entry, counts):
        cache, desc = entry
        if size := sum(counts):
            b, kvh, capacity, *_ = desc["shape"]
            row_bytes = desc["bytes"] // (b * kvh * capacity)
            self.rows.append(dict(kind=op, cache=cache, bytes=size, prefix_bytes_by_head=counts,
                                  covers_all_kv_heads=all(n >= row_bytes for n in counts)))

    @contextmanager
    def tensor_slices(self, tc, info):
        original = tc.Tensor.slice

        def sliced(tensor, dim, start, length):
            result = original(tensor, dim, start, length)
            src = info(tensor)
            entry = self.lookup(src["base"])
            if entry is not None and length > 0:
                shape = src["shape"]
                desc = entry[1]
                item = desc["bytes"] // math.prod(desc["shape"])
                if dim == 2 and src["addr"] == desc["base"] and shape == tuple(desc["shape"]):
                    rows = max(0, min(start + length, self.position) - start)
                    self.record_bytes("Tensor.slice", entry,
                                      [rows * math.prod(shape[3:]) * item] * (shape[0] * shape[1]))
                else:
                    stride = tuple(math.prod(shape[i + 1:]) for i in range(len(shape)))
                    labels = self.source_view(desc, src["addr"], shape, stride, item)
                    self.record("Tensor.slice", entry, (labels.narrow(dim, start, length),), item)
            return result

        tc.Tensor.slice = sliced
        try:
            yield
        finally:
            tc.Tensor.slice = original

    def native(self, events):
        for event in events:
            for entry in self.caches.values():
                _, desc = entry
                b, kvh, capacity, *_ = desc["shape"]
                row_bytes = desc["bytes"] // (b * kvh * capacity)
                pitch = row_bytes * capacity
                prefix = row_bytes * self.position
                src, width = event["src"], event["width"]
                last_end = src + (event["height"] - 1) * event["src_pitch"] + width
                base = desc["base"]
                if last_end <= base or src >= base + desc["bytes"]:
                    continue
                counts = [0] * (b * kvh)
                for row in range(event["height"]):
                    begin = src + row * event["src_pitch"]
                    for head in range(b * kvh):
                        start = base + head * pitch
                        counts[head] += max(0, min(begin + width, start + prefix) - max(begin, start))
                self.record_bytes("cuda_copy", entry, counts)

    def torch_mode(self):
        from torch.utils._python_dispatch import TorchDispatchMode
        observer = self
        torch = self.torch

        def storage(tensor):
            return tensor.untyped_storage().data_ptr()

        def cpu(value):
            if isinstance(value, torch.Tensor):
                return value.detach().cpu()
            if isinstance(value, (tuple, list)):
                return type(value)(map(cpu, value))
            return value

        class Mode(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                kwargs = kwargs or {}
                result = func(*args, **kwargs)
                op = func._schema.name.split("::")[-1]
                if op not in observer.operations or not args:
                    return result
                output = result if isinstance(result, (tuple, list)) else (result,)
                output = tuple(t for t in output if isinstance(t, torch.Tensor) and t.numel())
                if not output:
                    return result
                if op in MANY:
                    sources = args[0]
                elif op in SCATTER:
                    src = {"masked_scatter": 2, "masked_scatter_": 2, "index_copy": 3, "index_copy_": 3}.get(op, 2 if "index_put" in op else 1)
                    sources = (args[src],) if op in MUTATING else (args[0], args[src])
                else:
                    sources = (args[1] if op in {"copy", "copy_"} else args[0],)
                tracked = {}
                for source in sources:
                    if not isinstance(source, torch.Tensor) or not source.numel():
                        continue
                    entry = observer.lookup(storage(source))
                    if entry is None or (op not in MUTATING and all(
                            storage(t) == storage(source) for t in output)):
                        continue
                    labels = observer.source_view(entry[1], source.data_ptr(), source.shape,
                                                  source.stride(), source.element_size())
                    if op in SELECT:
                        selected = func(labels, *cpu(args[1:]), **{k: cpu(v) for k, v in kwargs.items()})
                        parts = selected if isinstance(selected, (tuple, list)) else (selected,)
                    elif op == "repeat":
                        parts = (labels.repeat(args[1]),)
                    elif op == "repeat_interleave":
                        parts = (torch.repeat_interleave(labels, *cpu(args[1:]), **kwargs),)
                    elif op in {"copy", "copy_", "expand_copy"}:
                        parts = (labels.expand(output[0].shape),)
                    else:
                        parts = (labels,)
                    tracked.setdefault(entry[0], (entry, []))[1].extend(parts)
                for entry, parts in tracked.values():
                    observer.record(str(func), entry, parts, output[0].element_size())
                return result

        return Mode()
