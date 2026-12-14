#pragma once

// Included by bindings.cpp in the packed EB3 build. Prior art: Project-Tensor
// DS1DEF (2026) cache ownership and TQ4 tables, pybind11 (Jakob, 2015).
// D256 keeps all mutable cache storage private to the native owner. No
// borrowed cache views or caller-supplied revisions cross the interface.
namespace {
class Session256 {
    int batch_, heads_, kv_, capacity_, visible_ = 0;
    py::object producer_;
    NDArray k_, v_, codes_, norms_, rotation_, book_, bounds_;

    static py::object current_thread() {
        return py::module_::import("threading").attr("current_thread")();
    }

    void check_owner() const {
        if (!producer_.is(current_thread()))
            throw std::runtime_error("ApaDecodeSession: requires the creating producer thread");
        apa_session_require_device(k_.device.index);
    }

    void check(const NDArray& a, int heads, int64_t rows) const {
        if (!a.device.is_cuda() || a.device.index != k_.device.index || a.dtype != DType::BFloat16 ||
            rows < 1 || a.shape != Shape{batch_, heads, rows, 256})
            throw std::invalid_argument("ApaDecodeSession: expected compact BF16 [B,H,L,256] on session device");
    }

public:
    Session256(int capacity, int batch, int heads, int kv, float scale, const std::string& device,
               int vc, int pc)
        : batch_(batch), heads_(heads), kv_(kv), capacity_(std::min({capacity,vc,pc})),
          producer_(current_thread()) {
        constexpr int limit = std::numeric_limits<int>::max();
        if (capacity_ < 1 || capacity_ > limit - 2047 || batch < 1 || kv < 1 ||
            heads < 1 || heads % kv || heads/kv < 2 || heads/kv > 8 ||
            batch > limit/4/heads || batch > limit/kv/capacity_ || scale != 0.0625f)
            throw std::invalid_argument("ApaDecodeSession: invalid D256 geometry, capacity or scale");
        auto index = py::module_::import("tensor_cuda.apa_decode_session")
                         .attr("_device_index")(device).cast<int>();
        apa_session_require_device(index);
        // Reuse quant.py's per-KV-head QR and Lloyd-Max codebook. Validate
        // even cached CPU tensors before taking private device copies.
        auto tables = py::module_::import("tensor_cuda.quant").attr("_tables")
                          (256, 4, kv, true, "cpu").cast<py::tuple>();
        auto upload = [&](int i, Shape shape) {
            const auto& src = tables[i].cast<const Tensor&>().data();
            if (src.device.is_cuda() || src.dtype != DType::Float32 || src.shape != shape)
                throw std::invalid_argument("ApaDecodeSession: invalid TQ4 table");
            return apa_session_upload_table(src, index);
        };
        rotation_ = upload(0, {kv,256,256});
        book_ = upload(1, {16});
        bounds_ = upload(2, {15});
        k_ = apa_session_allocate({batch,kv,capacity,256}, DType::BFloat16, index);
        v_ = apa_session_allocate({batch,kv,vc,256}, DType::BFloat16, index);
        codes_ = apa_session_allocate({batch,kv,pc,128}, DType::Uint8, index);
        norms_ = apa_session_allocate({batch,kv,pc}, DType::Float32, index);
    }

    int capacity() const { return capacity_; }
    int visible() const { return visible_; }

    void add(const Tensor& k, const Tensor& v, bool seed) {
        check_owner();
        if (seed != (visible_ == 0))
            throw std::invalid_argument("ApaDecodeSession: seed once before append");
        const auto& a = k.data();
        auto n = a.ndim() == 4 ? a.shape[2] : 0;
        check(a, kv_, n);
        check(v.data(), kv_, n);
        if (n > capacity_ - visible_)
            throw std::invalid_argument("ApaDecodeSession: append exceeds capacity");
        apa_session_append(k_, v_, codes_, norms_, rotation_, bounds_, visible_, a, v.data());
        visible_ += n;
    }

    py::object decode(const Tensor& q, bool detail) const {
        check_owner();
        if (!visible_) throw std::invalid_argument("ApaDecodeSession: empty cache");
        check(q.data(), heads_, 1);
        auto r = apa_session_decode(q.data(), k_, v_, codes_, norms_,
                                    rotation_, book_, visible_, detail);
        if (!detail) return py::cast(Tensor::make(r[0], false));
        py::tuple result(5);
        for (size_t i = 0; i < result.size(); ++i)
            result[i] = py::cast(Tensor::make(r[i], false));
        return result;
    }
};

void bind_session_width(py::module_& m) {
    using S = Session256;
    py::class_<S>(m, "_Session256")
        .def_property_readonly("visible_capacity", &S::capacity)
        .def_property_readonly("visible_rows", &S::visible)
        .def("seed_prefill", [](S& s, const Tensor& k, const Tensor& v){ s.add(k,v,true); })
        .def("append", [](S& s, const Tensor& k, const Tensor& v){ s.add(k,v,false); })
        .def("decode", [](S& s, const Tensor& q){ return s.decode(q,false); })
        .def("_decode", &S::decode, py::arg("q"), py::kw_only(), py::arg("diagnostics"));

    m.def("ApaDecodeSession", [](py::object capacity, py::kwargs kw) -> py::object {
        auto integer = [](py::handle x) {
            if (PyBool_Check(x.ptr()) || !PyIndex_Check(x.ptr()))
                throw std::invalid_argument("ApaDecodeSession: expected integral geometry");
            auto value = PyLong_AsLongLong(x.ptr());
            if (PyErr_Occurred()) throw py::error_already_set();
            if (value < 1 || value > std::numeric_limits<int>::max())
                throw std::invalid_argument("ApaDecodeSession: integer outside native range");
            return static_cast<int>(value);
        };
        int d = integer(kw.attr("pop")("head_dim",128));
        if (d == 128)
            return py::module_::import("tensor_cuda").attr("ApaDecodeSession")(capacity, **kw);
        if (d != 256) throw std::invalid_argument("ApaDecodeSession: head_dim must be 128 or 256");
        auto take = kw.attr("pop");
        int c = integer(capacity);
        int b = integer(take("batch"));
        int h = integer(take("heads"));
        int kv = integer(take("kv_heads"));
        float scale = take("scale").cast<float>();
        auto device = take("device","cuda").cast<std::string>();
        auto optional = [&](const char* name) {
            auto x = take(name,py::none());
            return x.is_none() ? c : integer(x);
        };
        int vc = optional("v_capacity");
        int pc = optional("packed_capacity");
        if (kw.size()) throw py::type_error("ApaDecodeSession: unexpected keyword argument");
        return py::cast(std::make_unique<S>(c,b,h,kv,scale,device,vc,pc));
    }, py::arg("capacity"));
}
} // anonymous namespace
