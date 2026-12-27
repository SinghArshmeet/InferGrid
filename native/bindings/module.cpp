#include "infergrid/preprocess.hpp"
#include "infergrid/vector_add.hpp"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace py = pybind11;

namespace {

using FloatArray = py::array_t<float, py::array::c_style>;

void validate_pair(const py::array& a_raw, const py::array& b_raw) {
    if (a_raw.ndim() != 1 || b_raw.ndim() != 1) {
        throw py::value_error("Expected 1D arrays for vector_add");
    }
    if (!a_raw.dtype().is(py::dtype::of<float>()) ||
        !b_raw.dtype().is(py::dtype::of<float>())) {
        throw py::type_error("Expected float32 arrays for vector_add");
    }
    if (a_raw.size() != b_raw.size()) {
        throw py::value_error(
            "Input vector length mismatch: " + std::to_string(a_raw.size()) + " != " +
            std::to_string(b_raw.size())
        );
    }
    if (!(a_raw.flags() & py::array::c_style) || !(b_raw.flags() & py::array::c_style)) {
        throw py::value_error("Input arrays must be C-contiguous float32");
    }
}

py::dict timings_to_dict(const infergrid::VectorAddTimings& t) {
    py::dict d;
    d["n"] = t.n;
    d["block_size"] = t.block_size;
    d["grid_size"] = t.grid_size;
    d["alloc_ms"] = t.alloc_ms;
    d["h2d_ms"] = t.h2d_ms;
    d["kernel_ms"] = t.kernel_ms;
    d["d2h_ms"] = t.d2h_ms;
    d["free_ms"] = t.free_ms;
    d["total_ms"] = t.total_ms;
    return d;
}

py::dict prep_timings_to_dict(const infergrid::PreprocessTimings& t) {
    py::dict d;
    d["batch"] = t.batch;
    d["height"] = t.height;
    d["width"] = t.width;
    d["block_size"] = t.block_size;
    d["grid_size"] = t.grid_size;
    d["alloc_ms"] = t.alloc_ms;
    d["stage_ms"] = t.stage_ms;
    d["h2d_ms"] = t.h2d_ms;
    d["kernel_ms"] = t.kernel_ms;
    d["d2h_ms"] = t.d2h_ms;
    d["free_ms"] = t.free_ms;
    d["total_ms"] = t.total_ms;
    d["output_generation"] = t.output_generation;
    return d;
}

void validate_nhwc_u8(const py::array& arr) {
    if (arr.ndim() != 4 || arr.shape(3) != 3) {
        throw py::value_error("Expected 4D NHWC RGB array with shape [B, H, W, 3]");
    }
    if (!arr.dtype().is(py::dtype::of<std::uint8_t>())) {
        throw py::type_error("Expected uint8 NHWC array");
    }
    if (!(arr.flags() & py::array::c_style)) {
        throw py::value_error("Input uint8 NHWC array must be C-contiguous");
    }
}

void validate_nchw_f32(const py::array& arr) {
    if (arr.ndim() != 4 || arr.shape(1) != 3) {
        throw py::value_error("Expected 4D NCHW RGB array with shape [B, 3, H, W]");
    }
    if (!arr.dtype().is(py::dtype::of<float>())) {
        throw py::type_error("Expected float32 NCHW array");
    }
    if (!(arr.flags() & py::array::c_style)) {
        throw py::value_error("Input float32 NCHW array must be C-contiguous");
    }
}

infergrid::PreprocessParams make_params(
    const std::array<float, 3>& mean, const std::array<float, 3>& std_vals
) {
    infergrid::PreprocessParams p;
    for (std::size_t i = 0; i < 3; ++i) {
        p.mean[i] = mean[i];
        p.std[i] = std_vals[i];
    }
    return p;
}

}  // namespace

PYBIND11_MODULE(_infergrid_cuda, m) {
    m.doc() = "InferGrid optional native C++17/CUDA extension (Phase 11.1 vector_add)";

    m.def("build_info", []() {
        py::dict d;
        d["module"] = "_infergrid_cuda";
        d["cuda_architectures"] = INFERGRID_CUDA_ARCH_STR;
        d["cuda_toolkit_version"] = INFERGRID_CUDA_VERSION_STR;
        d["cpp_standard"] = __cplusplus;
        return d;
    });

    m.def(
        "get_device_info",
        [](int device_index) {
            infergrid::CudaDeviceInfo info;
            {
                py::gil_scoped_release release;
                info = infergrid::get_cuda_device_info(device_index);
            }
            py::dict d;
            d["device_index"] = info.device_index;
            d["name"] = info.name;
            d["compute_capability"] =
                std::to_string(info.compute_major) + "." + std::to_string(info.compute_minor);
            d["total_global_mem_bytes"] = info.total_global_mem_bytes;
            d["multiprocessor_count"] = info.multiprocessor_count;
            d["warp_size"] = info.warp_size;
            d["max_threads_per_block"] = info.max_threads_per_block;
            d["runtime_version"] = info.runtime_version;
            d["driver_version"] = info.driver_version;
            return d;
        },
        py::arg("device_index") = 0
    );

    m.def(
        "vector_add_cpu",
        [](const py::array& a_raw, const py::array& b_raw) {
            validate_pair(a_raw, b_raw);
            const auto n = static_cast<std::size_t>(a_raw.size());
            FloatArray out(static_cast<py::ssize_t>(n));
            const auto* a_ptr = static_cast<const float*>(a_raw.data());
            const auto* b_ptr = static_cast<const float*>(b_raw.data());
            auto* c_ptr = static_cast<float*>(out.mutable_data());
            double elapsed_ms = 0.0;
            {
                py::gil_scoped_release release;
                elapsed_ms = infergrid::vector_add_cpu(a_ptr, b_ptr, c_ptr, n);
            }
            return py::make_tuple(out, elapsed_ms);
        },
        py::arg("a"),
        py::arg("b")
    );

    m.def(
        "vector_add_cuda",
        [](const py::array& a_raw, const py::array& b_raw, int block_size, int device_index) {
            validate_pair(a_raw, b_raw);
            const auto n = static_cast<std::size_t>(a_raw.size());
            FloatArray out(static_cast<py::ssize_t>(n));
            const auto* a_ptr = static_cast<const float*>(a_raw.data());
            const auto* b_ptr = static_cast<const float*>(b_raw.data());
            auto* c_ptr = static_cast<float*>(out.mutable_data());
            infergrid::VectorAddTimings timings;
            {
                py::gil_scoped_release release;
                timings = infergrid::vector_add_cuda(
                    a_ptr, b_ptr, c_ptr, n, block_size, device_index
                );
            }
            return py::make_tuple(out, timings_to_dict(timings));
        },
        py::arg("a"),
        py::arg("b"),
        py::arg("block_size") = 256,
        py::arg("device_index") = 0
    );

    py::class_<infergrid::VectorAddWorkspace>(m, "VectorAddWorkspace")
        .def(
            py::init<std::size_t, int>(),
            py::arg("max_elements"),
            py::arg("device_index") = 0
        )
        .def_property_readonly("capacity", &infergrid::VectorAddWorkspace::capacity)
        .def_property_readonly("device_index", &infergrid::VectorAddWorkspace::device_index)
        .def(
            "run_from_host",
            [](infergrid::VectorAddWorkspace& ws,
               const py::array& a_raw,
               const py::array& b_raw,
               int block_size) {
                validate_pair(a_raw, b_raw);
                const auto n = static_cast<std::size_t>(a_raw.size());
                FloatArray out(static_cast<py::ssize_t>(n));
                const auto* a_ptr = static_cast<const float*>(a_raw.data());
                const auto* b_ptr = static_cast<const float*>(b_raw.data());
                auto* c_ptr = static_cast<float*>(out.mutable_data());
                infergrid::VectorAddTimings timings;
                {
                    py::gil_scoped_release release;
                    timings = ws.run_from_host(a_ptr, b_ptr, c_ptr, n, block_size);
                }
                return py::make_tuple(out, timings_to_dict(timings));
            },
            py::arg("a"),
            py::arg("b"),
            py::arg("block_size") = 256
        )
        .def(
            "upload_inputs",
            [](infergrid::VectorAddWorkspace& ws,
               const py::array& a_raw,
               const py::array& b_raw) {
                validate_pair(a_raw, b_raw);
                const auto n = static_cast<std::size_t>(a_raw.size());
                const auto* a_ptr = static_cast<const float*>(a_raw.data());
                const auto* b_ptr = static_cast<const float*>(b_raw.data());
                py::gil_scoped_release release;
                ws.upload_inputs(a_ptr, b_ptr, n);
            },
            py::arg("a"),
            py::arg("b")
        )
        .def(
            "run_kernel_only",
            [](infergrid::VectorAddWorkspace& ws, std::size_t n, int block_size) {
                infergrid::VectorAddTimings timings;
                {
                    py::gil_scoped_release release;
                    timings = ws.run_kernel_only(n, block_size);
                }
                return timings_to_dict(timings);
            },
            py::arg("n"),
            py::arg("block_size") = 256
        )
        .def(
            "download_output",
            [](infergrid::VectorAddWorkspace& ws, std::size_t n) {
                FloatArray out(static_cast<py::ssize_t>(n));
                auto* c_ptr = static_cast<float*>(out.mutable_data());
                {
                    py::gil_scoped_release release;
                    ws.download_output(c_ptr, n);
                }
                return out;
            },
            py::arg("n")
        );

    // --- Phase 11.2: RGB UINT8 NHWC -> FP32 NCHW preprocessing ---
    m.def(
        "preprocess_cpu_ref",
        [](const py::array& in_raw,
           std::array<float, 3> mean,
           std::array<float, 3> std_vals) {
            validate_nhwc_u8(in_raw);
            const auto b = static_cast<std::size_t>(in_raw.shape(0));
            const auto h = static_cast<std::size_t>(in_raw.shape(1));
            const auto w = static_cast<std::size_t>(in_raw.shape(2));
            py::array_t<float, py::array::c_style> out(
                {static_cast<py::ssize_t>(b), py::ssize_t{3},
                 static_cast<py::ssize_t>(h), static_cast<py::ssize_t>(w)}
            );
            const auto params = make_params(mean, std_vals);
            const auto* in_ptr = static_cast<const std::uint8_t*>(in_raw.data());
            auto* out_ptr = static_cast<float*>(out.mutable_data());
            double ms = 0.0;
            {
                py::gil_scoped_release release;
                ms = infergrid::preprocess_cpu_ref(in_ptr, out_ptr, b, h, w, params);
            }
            return py::make_tuple(out, ms);
        },
        py::arg("images"),
        py::arg("mean"),
        py::arg("std")
    );

    m.def(
        "uint8_to_fp32_cuda",
        [](const py::array& in_raw, int block_size, int device_index) {
            if (!in_raw.dtype().is(py::dtype::of<std::uint8_t>())) {
                throw py::type_error("Expected uint8 array");
            }
            if (!(in_raw.flags() & py::array::c_style)) {
                throw py::value_error("Input uint8 array must be C-contiguous");
            }
            std::vector<py::ssize_t> shape(in_raw.ndim());
            for (py::ssize_t i = 0; i < in_raw.ndim(); ++i) {
                shape[static_cast<std::size_t>(i)] = in_raw.shape(i);
            }
            py::array_t<float, py::array::c_style> out(shape);
            const auto count = static_cast<std::size_t>(in_raw.size());
            const auto* in_ptr = static_cast<const std::uint8_t*>(in_raw.data());
            auto* out_ptr = static_cast<float*>(out.mutable_data());
            infergrid::PreprocessTimings t;
            {
                py::gil_scoped_release release;
                t = infergrid::uint8_to_fp32_cuda(in_ptr, out_ptr, count, block_size, device_index);
            }
            return py::make_tuple(out, prep_timings_to_dict(t));
        },
        py::arg("data"),
        py::arg("block_size") = 256,
        py::arg("device_index") = 0
    );

    m.def(
        "hwc_to_chw_cuda",
        [](const py::array& in_raw, int block_size, int device_index) {
            if (in_raw.ndim() != 4 || in_raw.shape(3) != 3) {
                throw py::value_error("Expected 4D NHWC float32 array [B, H, W, 3]");
            }
            if (!in_raw.dtype().is(py::dtype::of<float>())) {
                throw py::type_error("Expected float32 NHWC array");
            }
            if (!(in_raw.flags() & py::array::c_style)) {
                throw py::value_error("Input array must be C-contiguous");
            }
            const auto b = static_cast<std::size_t>(in_raw.shape(0));
            const auto h = static_cast<std::size_t>(in_raw.shape(1));
            const auto w = static_cast<std::size_t>(in_raw.shape(2));
            py::array_t<float, py::array::c_style> out(
                {static_cast<py::ssize_t>(b), py::ssize_t{3},
                 static_cast<py::ssize_t>(h), static_cast<py::ssize_t>(w)}
            );
            infergrid::PreprocessTimings t;
            {
                py::gil_scoped_release release;
                t = infergrid::hwc_to_chw_cuda(
                    static_cast<const float*>(in_raw.data()),
                    static_cast<float*>(out.mutable_data()),
                    b, h, w, block_size, device_index
                );
            }
            return py::make_tuple(out, prep_timings_to_dict(t));
        },
        py::arg("images"),
        py::arg("block_size") = 256,
        py::arg("device_index") = 0
    );

    m.def(
        "normalize_nchw_cuda",
        [](const py::array& in_raw,
           std::array<float, 3> mean,
           std::array<float, 3> std_vals,
           int block_size,
           int device_index) {
            validate_nchw_f32(in_raw);
            const auto b = static_cast<std::size_t>(in_raw.shape(0));
            const auto h = static_cast<std::size_t>(in_raw.shape(2));
            const auto w = static_cast<std::size_t>(in_raw.shape(3));
            py::array_t<float, py::array::c_style> out(
                {static_cast<py::ssize_t>(b), py::ssize_t{3},
                 static_cast<py::ssize_t>(h), static_cast<py::ssize_t>(w)}
            );
            const auto params = make_params(mean, std_vals);
            infergrid::PreprocessTimings t;
            {
                py::gil_scoped_release release;
                t = infergrid::normalize_nchw_cuda(
                    static_cast<const float*>(in_raw.data()),
                    static_cast<float*>(out.mutable_data()),
                    b, h, w, params, block_size, device_index
                );
            }
            return py::make_tuple(out, prep_timings_to_dict(t));
        },
        py::arg("images"),
        py::arg("mean"),
        py::arg("std"),
        py::arg("block_size") = 256,
        py::arg("device_index") = 0
    );

    m.def(
        "preprocess_separate_cuda",
        [](const py::array& in_raw,
           std::array<float, 3> mean,
           std::array<float, 3> std_vals,
           int block_size,
           int device_index) {
            validate_nhwc_u8(in_raw);
            const auto b = static_cast<std::size_t>(in_raw.shape(0));
            const auto h = static_cast<std::size_t>(in_raw.shape(1));
            const auto w = static_cast<std::size_t>(in_raw.shape(2));
            py::array_t<float, py::array::c_style> out(
                {static_cast<py::ssize_t>(b), py::ssize_t{3},
                 static_cast<py::ssize_t>(h), static_cast<py::ssize_t>(w)}
            );
            const auto params = make_params(mean, std_vals);
            infergrid::PreprocessTimings t;
            {
                py::gil_scoped_release release;
                t = infergrid::preprocess_separate_cuda(
                    static_cast<const std::uint8_t*>(in_raw.data()),
                    static_cast<float*>(out.mutable_data()),
                    b, h, w, params, block_size, device_index
                );
            }
            return py::make_tuple(out, prep_timings_to_dict(t));
        },
        py::arg("images"),
        py::arg("mean"),
        py::arg("std"),
        py::arg("block_size") = 256,
        py::arg("device_index") = 0
    );

    m.def(
        "preprocess_fused_cuda",
        [](const py::array& in_raw,
           std::array<float, 3> mean,
           std::array<float, 3> std_vals,
           int block_size,
           int device_index) {
            validate_nhwc_u8(in_raw);
            const auto b = static_cast<std::size_t>(in_raw.shape(0));
            const auto h = static_cast<std::size_t>(in_raw.shape(1));
            const auto w = static_cast<std::size_t>(in_raw.shape(2));
            py::array_t<float, py::array::c_style> out(
                {static_cast<py::ssize_t>(b), py::ssize_t{3},
                 static_cast<py::ssize_t>(h), static_cast<py::ssize_t>(w)}
            );
            const auto params = make_params(mean, std_vals);
            infergrid::PreprocessTimings t;
            {
                py::gil_scoped_release release;
                t = infergrid::preprocess_fused_cuda(
                    static_cast<const std::uint8_t*>(in_raw.data()),
                    static_cast<float*>(out.mutable_data()),
                    b, h, w, params, block_size, device_index
                );
            }
            return py::make_tuple(out, prep_timings_to_dict(t));
        },
        py::arg("images"),
        py::arg("mean"),
        py::arg("std"),
        py::arg("block_size") = 256,
        py::arg("device_index") = 0
    );

    py::class_<infergrid::PreprocessWorkspace>(m, "PreprocessWorkspace")
        .def(
            py::init<std::size_t, int, bool>(),
            py::arg("max_elements"),
            py::arg("device_index") = 0,
            py::arg("allocate_pinned_host") = true
        )
        .def_property_readonly("capacity_elements", &infergrid::PreprocessWorkspace::capacity_elements)
        .def_property_readonly("device_index", &infergrid::PreprocessWorkspace::device_index)
        .def_property_readonly("has_pinned_host", &infergrid::PreprocessWorkspace::has_pinned_host)
        .def_property_readonly("output_generation", &infergrid::PreprocessWorkspace::output_generation)
        .def(
            "run_separate",
            [](infergrid::PreprocessWorkspace& ws,
               const py::array& in_raw,
               std::array<float, 3> mean,
               std::array<float, 3> std_vals,
               int block_size,
               bool use_pinned_staging,
               bool sync_transfers,
               bool copy_to_host) {
                validate_nhwc_u8(in_raw);
                const auto b = static_cast<std::size_t>(in_raw.shape(0));
                const auto h = static_cast<std::size_t>(in_raw.shape(1));
                const auto w = static_cast<std::size_t>(in_raw.shape(2));
                py::array_t<float, py::array::c_style> out(
                    {static_cast<py::ssize_t>(copy_to_host ? b : 0), py::ssize_t{3},
                     static_cast<py::ssize_t>(h), static_cast<py::ssize_t>(w)}
                );
                const auto params = make_params(mean, std_vals);
                infergrid::PreprocessTimings t;
                {
                    py::gil_scoped_release release;
                    t = ws.run_separate(
                        static_cast<const std::uint8_t*>(in_raw.data()),
                        copy_to_host ? static_cast<float*>(out.mutable_data()) : nullptr,
                        b, h, w, params, block_size,
                        use_pinned_staging, sync_transfers, copy_to_host
                    );
                }
                return py::make_tuple(out, prep_timings_to_dict(t));
            },
            py::arg("images"),
            py::arg("mean"),
            py::arg("std"),
            py::arg("block_size") = 256,
            py::arg("use_pinned_staging") = false,
            py::arg("sync_transfers") = false,
            py::arg("copy_to_host") = true
        )
        .def(
            "run_fused",
            [](infergrid::PreprocessWorkspace& ws,
               const py::array& in_raw,
               std::array<float, 3> mean,
               std::array<float, 3> std_vals,
               int block_size,
               bool use_pinned_staging,
               bool sync_transfers,
               bool copy_to_host) {
                validate_nhwc_u8(in_raw);
                const auto b = static_cast<std::size_t>(in_raw.shape(0));
                const auto h = static_cast<std::size_t>(in_raw.shape(1));
                const auto w = static_cast<std::size_t>(in_raw.shape(2));
                py::array_t<float, py::array::c_style> out(
                    {static_cast<py::ssize_t>(copy_to_host ? b : 0), py::ssize_t{3},
                     static_cast<py::ssize_t>(h), static_cast<py::ssize_t>(w)}
                );
                const auto params = make_params(mean, std_vals);
                infergrid::PreprocessTimings t;
                {
                    py::gil_scoped_release release;
                    t = ws.run_fused(
                        static_cast<const std::uint8_t*>(in_raw.data()),
                        copy_to_host ? static_cast<float*>(out.mutable_data()) : nullptr,
                        b, h, w, params, block_size,
                        use_pinned_staging, sync_transfers, copy_to_host
                    );
                }
                return py::make_tuple(out, prep_timings_to_dict(t));
            },
            py::arg("images"),
            py::arg("mean"),
            py::arg("std"),
            py::arg("block_size") = 256,
            py::arg("use_pinned_staging") = false,
            py::arg("sync_transfers") = false,
            py::arg("copy_to_host") = true
        )
        .def(
            "upload_uint8",
            [](infergrid::PreprocessWorkspace& ws, const py::array& in_raw) {
                validate_nhwc_u8(in_raw);
                const auto count = static_cast<std::size_t>(in_raw.size());
                py::gil_scoped_release release;
                ws.upload_uint8(static_cast<const std::uint8_t*>(in_raw.data()), count);
            },
            py::arg("images")
        )
        .def(
            "run_separate_resident",
            [](infergrid::PreprocessWorkspace& ws,
               std::size_t batch,
               std::size_t height,
               std::size_t width,
               std::array<float, 3> mean,
               std::array<float, 3> std_vals,
               int block_size) {
                const auto params = make_params(mean, std_vals);
                infergrid::PreprocessTimings t;
                {
                    py::gil_scoped_release release;
                    t = ws.run_separate_resident(batch, height, width, params, block_size);
                }
                return prep_timings_to_dict(t);
            },
            py::arg("batch"),
            py::arg("height"),
            py::arg("width"),
            py::arg("mean"),
            py::arg("std"),
            py::arg("block_size") = 256
        )
        .def(
            "run_fused_resident",
            [](infergrid::PreprocessWorkspace& ws,
               std::size_t batch,
               std::size_t height,
               std::size_t width,
               std::array<float, 3> mean,
               std::array<float, 3> std_vals,
               int block_size) {
                const auto params = make_params(mean, std_vals);
                infergrid::PreprocessTimings t;
                {
                    py::gil_scoped_release release;
                    t = ws.run_fused_resident(batch, height, width, params, block_size);
                }
                return prep_timings_to_dict(t);
            },
            py::arg("batch"),
            py::arg("height"),
            py::arg("width"),
            py::arg("mean"),
            py::arg("std"),
            py::arg("block_size") = 256
        )
        .def(
            "download_output",
            [](infergrid::PreprocessWorkspace& ws,
               std::size_t batch,
               std::size_t height,
               std::size_t width,
               std::uint64_t expected_generation) {
                const std::size_t hw_check = height > 0 && width > (std::numeric_limits<std::size_t>::max() / height)
                    ? throw std::overflow_error("H*W overflow in download_output"), 0
                    : height * width;
                const std::size_t bhw_check = batch > 0 && hw_check > (std::numeric_limits<std::size_t>::max() / batch)
                    ? throw std::overflow_error("B*H*W overflow in download_output"), 0
                    : batch * hw_check;
                if (bhw_check > (std::numeric_limits<std::size_t>::max() / 3U)) {
                    throw std::overflow_error("B*3*H*W overflow in download_output");
                }
                const std::size_t count = bhw_check * 3U;
                py::array_t<float, py::array::c_style> out(
                    {static_cast<py::ssize_t>(batch), py::ssize_t{3},
                     static_cast<py::ssize_t>(height), static_cast<py::ssize_t>(width)}
                );
                {
                    py::gil_scoped_release release;
                    ws.download_output(
                        static_cast<float*>(out.mutable_data()),
                        count,
                        expected_generation
                    );
                }
                return out;
            },
            py::arg("batch"),
            py::arg("height"),
            py::arg("width"),
            py::arg("expected_generation") = 0
        )
        .def(
            "copy_output_to_device_ptr",
            [](infergrid::PreprocessWorkspace& ws,
               std::uintptr_t dst_device_ptr,
               std::size_t count,
               std::uint64_t expected_generation) {
                py::gil_scoped_release release;
                ws.copy_output_to_device_ptr(dst_device_ptr, count, expected_generation);
            },
            py::arg("dst_device_ptr"),
            py::arg("count"),
            py::arg("expected_generation") = 0
        );
}
