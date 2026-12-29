#include "infergrid/gemm.hpp"
#include "infergrid/postprocess.hpp"
#include "infergrid/preprocess.hpp"
#include "infergrid/reduce.hpp"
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
            "_copy_output_to_device_ptr",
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

    // --- Phase 11.3: Parallel Reduction, GEMM/cuBLAS, Softmax, Top-K & Fused Postprocessing ---
    auto reduce_dict = [](const infergrid::ReduceTimings& t) {
        py::dict d;
        d["n"] = t.n;
        d["block_size"] = t.block_size;
        d["grid_size"] = t.grid_size;
        d["h2d_ms"] = t.h2d_ms;
        d["kernel_ms"] = t.kernel_ms;
        d["d2h_ms"] = t.d2h_ms;
        d["total_ms"] = t.total_ms;
        d["value"] = t.value;
        d["variant"] = t.variant;
        return d;
    };
    auto parse_reduce_var = [](const std::string& name) {
        if (name == "naive") return infergrid::ReduceVariant::Naive;
        if (name == "shared_tree") return infergrid::ReduceVariant::SharedTree;
        if (name == "warp_shuffle") return infergrid::ReduceVariant::WarpShuffle;
        if (name == "hierarchical") return infergrid::ReduceVariant::Hierarchical;
        throw py::value_error("Unknown reduce variant: " + name);
    };
    m.def(
        "reduce_sum_cpu_f64",
        [](const py::array& x_raw) {
            if (x_raw.ndim() != 1 || !x_raw.dtype().is(py::dtype::of<float>()) || !(x_raw.flags() & py::array::c_style)) {
                throw py::value_error("Expected contiguous 1D float32 array");
            }
            const auto n = static_cast<std::size_t>(x_raw.size());
            const auto* ptr = static_cast<const float*>(x_raw.data());
            py::gil_scoped_release release;
            return infergrid::reduce_sum_cpu_f64(ptr, n);
        },
        py::arg("x")
    );
    m.def(
        "reduce_max_cpu_f64",
        [](const py::array& x_raw) {
            if (x_raw.ndim() != 1 || !x_raw.dtype().is(py::dtype::of<float>()) || !(x_raw.flags() & py::array::c_style)) {
                throw py::value_error("Expected contiguous 1D float32 array");
            }
            const auto n = static_cast<std::size_t>(x_raw.size());
            const auto* ptr = static_cast<const float*>(x_raw.data());
            py::gil_scoped_release release;
            return infergrid::reduce_max_cpu_f64(ptr, n);
        },
        py::arg("x")
    );
    m.def(
        "reduce_cuda",
        [reduce_dict, parse_reduce_var](
            const py::array& x_raw, bool is_max, const std::string& variant, int block_size, int device_index
        ) {
            if (x_raw.ndim() != 1 || !x_raw.dtype().is(py::dtype::of<float>()) || !(x_raw.flags() & py::array::c_style)) {
                throw py::value_error("Expected contiguous 1D float32 array");
            }
            const auto v = parse_reduce_var(variant);
            const auto n = static_cast<std::size_t>(x_raw.size());
            const auto* ptr = n > 0 ? static_cast<const float*>(x_raw.data()) : nullptr;
            infergrid::ReduceTimings t;
            {
                py::gil_scoped_release release;
                t = is_max ? infergrid::reduce_max_cuda(ptr, n, v, block_size, device_index)
                           : infergrid::reduce_sum_cuda(ptr, n, v, block_size, device_index);
            }
            return reduce_dict(t);
        },
        py::arg("x"),
        py::arg("is_max") = false,
        py::arg("variant") = "hierarchical",
        py::arg("block_size") = 256,
        py::arg("device_index") = 0
    );
    m.def(
        "reduce_benchmark_resident",
        [reduce_dict, parse_reduce_var](
            const py::array& x_raw, bool is_max, const std::string& variant,
            int block_size, int warmup, int repeats, int device_index
        ) {
            if (x_raw.ndim() != 1 || !x_raw.dtype().is(py::dtype::of<float>()) || !(x_raw.flags() & py::array::c_style)) {
                throw py::value_error("Expected contiguous 1D float32 array");
            }
            const auto v = parse_reduce_var(variant);
            const auto n = static_cast<std::size_t>(x_raw.size());
            const auto* ptr = n > 0 ? static_cast<const float*>(x_raw.data()) : nullptr;
            infergrid::ReduceTimings t;
            {
                py::gil_scoped_release release;
                t = infergrid::reduce_benchmark_resident(ptr, n, is_max, v, block_size, warmup, repeats, device_index);
            }
            return reduce_dict(t);
        },
        py::arg("x"),
        py::arg("is_max") = false,
        py::arg("variant") = "hierarchical",
        py::arg("block_size") = 256,
        py::arg("warmup") = 10,
        py::arg("repeats") = 30,
        py::arg("device_index") = 0
    );

    auto gemm_dict = [](const infergrid::GemmTimings& t) {
        py::dict d;
        d["m"] = t.m;
        d["n"] = t.n;
        d["k"] = t.k;
        d["tile_size"] = t.tile_size;
        d["h2d_ms"] = t.h2d_ms;
        d["kernel_ms"] = t.kernel_ms;
        d["d2h_ms"] = t.d2h_ms;
        d["total_ms"] = t.total_ms;
        d["gflops"] = t.gflops;
        d["variant"] = t.variant;
        d["math_mode"] = t.math_mode;
        return d;
    };
    auto parse_gemm_var = [](const std::string& name) {
        if (name == "naive") return infergrid::GemmVariant::Naive;
        if (name == "shared_tiled") return infergrid::GemmVariant::SharedTiled;
        if (name == "register_blocked") return infergrid::GemmVariant::RegisterBlocked;
        if (name == "cublas_pedantic_fp32") return infergrid::GemmVariant::CublasPedantic;
        throw py::value_error("Unknown GEMM variant: " + name);
    };
    m.def(
        "gemm_f32_cuda",
        [gemm_dict, parse_gemm_var](
            const py::array& a_raw, const py::array& b_raw,
            const std::string& variant, int tile_size, int device_index
        ) {
            if (a_raw.ndim() != 2 || b_raw.ndim() != 2 ||
                !a_raw.dtype().is(py::dtype::of<float>()) || !b_raw.dtype().is(py::dtype::of<float>()) ||
                !(a_raw.flags() & py::array::c_style) || !(b_raw.flags() & py::array::c_style)) {
                throw py::value_error("Expected contiguous 2D float32 matrices");
            }
            if (a_raw.shape(1) != b_raw.shape(0)) {
                throw py::value_error("GEMM inner dimension mismatch");
            }
            const auto v = parse_gemm_var(variant);
            const auto m_dim = static_cast<std::size_t>(a_raw.shape(0));
            const auto k_dim = static_cast<std::size_t>(a_raw.shape(1));
            const auto n_dim = static_cast<std::size_t>(b_raw.shape(1));
            py::array_t<float, py::array::c_style> c_out(
                {static_cast<py::ssize_t>(m_dim), static_cast<py::ssize_t>(n_dim)}
            );
            infergrid::GemmTimings t;
            {
                py::gil_scoped_release release;
                t = infergrid::gemm_f32_cuda(
                    static_cast<const float*>(a_raw.data()),
                    static_cast<const float*>(b_raw.data()),
                    static_cast<float*>(c_out.mutable_data()),
                    m_dim, n_dim, k_dim, v, tile_size, device_index
                );
            }
            return py::make_tuple(c_out, gemm_dict(t));
        },
        py::arg("a"),
        py::arg("b"),
        py::arg("variant") = "register_blocked",
        py::arg("tile_size") = 16,
        py::arg("device_index") = 0
    );
    m.def(
        "gemm_f32_benchmark_resident",
        [gemm_dict, parse_gemm_var](
            const py::array& a_raw, const py::array& b_raw,
            const std::string& variant, int tile_size, int warmup, int repeats,
            bool return_output, int device_index
        ) {
            if (a_raw.ndim() != 2 || b_raw.ndim() != 2 ||
                !a_raw.dtype().is(py::dtype::of<float>()) || !b_raw.dtype().is(py::dtype::of<float>()) ||
                !(a_raw.flags() & py::array::c_style) || !(b_raw.flags() & py::array::c_style)) {
                throw py::value_error("Expected contiguous 2D float32 matrices");
            }
            if (a_raw.shape(1) != b_raw.shape(0)) {
                throw py::value_error("GEMM inner dimension mismatch");
            }
            const auto v = parse_gemm_var(variant);
            const auto m_dim = static_cast<std::size_t>(a_raw.shape(0));
            const auto k_dim = static_cast<std::size_t>(a_raw.shape(1));
            const auto n_dim = static_cast<std::size_t>(b_raw.shape(1));
            py::array_t<float, py::array::c_style> c_out(
                {static_cast<py::ssize_t>(return_output ? m_dim : 0),
                 static_cast<py::ssize_t>(n_dim)}
            );
            infergrid::GemmTimings t;
            {
                py::gil_scoped_release release;
                t = infergrid::gemm_f32_benchmark_resident(
                    static_cast<const float*>(a_raw.data()),
                    static_cast<const float*>(b_raw.data()),
                    return_output ? static_cast<float*>(c_out.mutable_data()) : nullptr,
                    m_dim, n_dim, k_dim, v, tile_size, warmup, repeats, device_index
                );
            }
            return py::make_tuple(c_out, gemm_dict(t));
        },
        py::arg("a"),
        py::arg("b"),
        py::arg("variant") = "register_blocked",
        py::arg("tile_size") = 16,
        py::arg("warmup") = 5,
        py::arg("repeats") = 10,
        py::arg("return_output") = false,
        py::arg("device_index") = 0
    );

    auto post_dict = [](const infergrid::PostprocessTimings& t) {
        py::dict d;
        d["batch"] = t.batch;
        d["classes"] = t.classes;
        d["k"] = t.k;
        d["block_size"] = t.block_size;
        d["h2d_ms"] = t.h2d_ms;
        d["kernel_ms"] = t.kernel_ms;
        d["d2h_ms"] = t.d2h_ms;
        d["total_ms"] = t.total_ms;
        d["host_output_bytes"] = t.host_output_bytes;
        d["intermediate_bytes"] = t.intermediate_bytes;
        d["kernel_launches"] = t.kernel_launches;
        d["output_generation"] = t.output_generation;
        d["variant"] = t.variant;
        return d;
    };
    auto parse_sm_var = [](const std::string& name) {
        if (name == "multi_stage") return infergrid::SoftmaxVariant::MultiStage;
        if (name == "shared_mem") return infergrid::SoftmaxVariant::SharedMem;
        if (name == "warp_shuffle") return infergrid::SoftmaxVariant::WarpShuffle;
        if (name == "fused_online") return infergrid::SoftmaxVariant::FusedOnline;
        throw py::value_error("Unknown softmax variant: " + name);
    };
    m.def(
        "softmax_cpu_f64",
        [](const py::array& x_raw) {
            if (x_raw.ndim() != 2 || !x_raw.dtype().is(py::dtype::of<float>()) || !(x_raw.flags() & py::array::c_style)) {
                throw py::value_error("Expected contiguous 2D float32 array");
            }
            const auto b = static_cast<std::size_t>(x_raw.shape(0));
            const auto c = static_cast<std::size_t>(x_raw.shape(1));
            py::array_t<float, py::array::c_style> out({static_cast<py::ssize_t>(b), static_cast<py::ssize_t>(c)});
            {
                py::gil_scoped_release release;
                infergrid::softmax_cpu_f64(static_cast<const float*>(x_raw.data()), static_cast<float*>(out.mutable_data()), b, c);
            }
            return out;
        },
        py::arg("x")
    );
    m.def(
        "softmax_cuda",
        [post_dict, parse_sm_var](const py::array& x_raw, const std::string& variant, int block_size, int device_index) {
            if (x_raw.ndim() != 2 || !x_raw.dtype().is(py::dtype::of<float>()) || !(x_raw.flags() & py::array::c_style)) {
                throw py::value_error("Expected contiguous 2D float32 array");
            }
            const auto v = parse_sm_var(variant);
            const auto b = static_cast<std::size_t>(x_raw.shape(0));
            const auto c = static_cast<std::size_t>(x_raw.shape(1));
            py::array_t<float, py::array::c_style> out({static_cast<py::ssize_t>(b), static_cast<py::ssize_t>(c)});
            infergrid::PostprocessTimings t;
            {
                py::gil_scoped_release release;
                t = infergrid::softmax_cuda(static_cast<const float*>(x_raw.data()), static_cast<float*>(out.mutable_data()), b, c, v, block_size, device_index);
            }
            return py::make_tuple(out, post_dict(t));
        },
        py::arg("x"),
        py::arg("variant") = "fused_online",
        py::arg("block_size") = 256,
        py::arg("device_index") = 0
    );
    m.def(
        "softmax_benchmark_resident",
        [post_dict, parse_sm_var](
            const py::array& x_raw, const std::string& variant, int block_size, int warmup, int repeats, int device_index
        ) {
            if (x_raw.ndim() != 2 || !x_raw.dtype().is(py::dtype::of<float>()) || !(x_raw.flags() & py::array::c_style)) {
                throw py::value_error("Expected contiguous 2D float32 array");
            }
            const auto v = parse_sm_var(variant);
            const auto b = static_cast<std::size_t>(x_raw.shape(0));
            const auto c = static_cast<std::size_t>(x_raw.shape(1));
            infergrid::PostprocessTimings t;
            {
                py::gil_scoped_release release;
                t = infergrid::softmax_benchmark_resident(static_cast<const float*>(x_raw.data()), nullptr, b, c, v, block_size, warmup, repeats, device_index);
            }
            return post_dict(t);
        },
        py::arg("x"),
        py::arg("variant") = "fused_online",
        py::arg("block_size") = 256,
        py::arg("warmup") = 10,
        py::arg("repeats") = 30,
        py::arg("device_index") = 0
    );
    m.def(
        "topk_cpu_ref",
        [](const py::array& x_raw, int k) {
            if (x_raw.ndim() != 2 || !x_raw.dtype().is(py::dtype::of<float>()) || !(x_raw.flags() & py::array::c_style)) {
                throw py::value_error("Expected contiguous 2D float32 array");
            }
            const auto b = static_cast<std::size_t>(x_raw.shape(0));
            const auto c = static_cast<std::size_t>(x_raw.shape(1));
            py::array_t<float, py::array::c_style> vals({static_cast<py::ssize_t>(b), static_cast<py::ssize_t>(k)});
            py::array_t<std::int64_t, py::array::c_style> idx({static_cast<py::ssize_t>(b), static_cast<py::ssize_t>(k)});
            {
                py::gil_scoped_release release;
                infergrid::topk_cpu_ref(static_cast<const float*>(x_raw.data()), static_cast<float*>(vals.mutable_data()), static_cast<std::int64_t*>(idx.mutable_data()), b, c, k);
            }
            return py::make_tuple(vals, idx);
        },
        py::arg("x"),
        py::arg("k")
    );
    m.def(
        "topk_cuda",
        [post_dict](const py::array& x_raw, int k, int block_size, int device_index) {
            if (x_raw.ndim() != 2 || !x_raw.dtype().is(py::dtype::of<float>()) || !(x_raw.flags() & py::array::c_style)) {
                throw py::value_error("Expected contiguous 2D float32 array");
            }
            const auto b = static_cast<std::size_t>(x_raw.shape(0));
            const auto c = static_cast<std::size_t>(x_raw.shape(1));
            py::array_t<float, py::array::c_style> vals({static_cast<py::ssize_t>(b), static_cast<py::ssize_t>(k)});
            py::array_t<std::int64_t, py::array::c_style> idx({static_cast<py::ssize_t>(b), static_cast<py::ssize_t>(k)});
            infergrid::PostprocessTimings t;
            {
                py::gil_scoped_release release;
                t = infergrid::topk_cuda(static_cast<const float*>(x_raw.data()), static_cast<float*>(vals.mutable_data()), static_cast<std::int64_t*>(idx.mutable_data()), b, c, k, block_size, device_index);
            }
            return py::make_tuple(vals, idx, post_dict(t));
        },
        py::arg("x"),
        py::arg("k"),
        py::arg("block_size") = 256,
        py::arg("device_index") = 0
    );
    m.def(
        "softmax_topk_separate_cuda",
        [post_dict](const py::array& x_raw, int k, int block_size, int device_index) {
            if (x_raw.ndim() != 2 || !x_raw.dtype().is(py::dtype::of<float>()) || !(x_raw.flags() & py::array::c_style)) {
                throw py::value_error("Expected contiguous 2D float32 array");
            }
            const auto b = static_cast<std::size_t>(x_raw.shape(0));
            const auto c = static_cast<std::size_t>(x_raw.shape(1));
            py::array_t<float, py::array::c_style> vals({static_cast<py::ssize_t>(b), static_cast<py::ssize_t>(k)});
            py::array_t<std::int64_t, py::array::c_style> idx({static_cast<py::ssize_t>(b), static_cast<py::ssize_t>(k)});
            infergrid::PostprocessTimings t;
            {
                py::gil_scoped_release release;
                t = infergrid::softmax_topk_separate_cuda(static_cast<const float*>(x_raw.data()), static_cast<float*>(vals.mutable_data()), static_cast<std::int64_t*>(idx.mutable_data()), b, c, k, block_size, device_index);
            }
            return py::make_tuple(vals, idx, post_dict(t));
        },
        py::arg("x"),
        py::arg("k"),
        py::arg("block_size") = 256,
        py::arg("device_index") = 0
    );
    m.def(
        "softmax_topk_fused_cuda",
        [post_dict](const py::array& x_raw, int k, int block_size, int device_index) {
            if (x_raw.ndim() != 2 || !x_raw.dtype().is(py::dtype::of<float>()) || !(x_raw.flags() & py::array::c_style)) {
                throw py::value_error("Expected contiguous 2D float32 array");
            }
            const auto b = static_cast<std::size_t>(x_raw.shape(0));
            const auto c = static_cast<std::size_t>(x_raw.shape(1));
            py::array_t<float, py::array::c_style> vals({static_cast<py::ssize_t>(b), static_cast<py::ssize_t>(k)});
            py::array_t<std::int64_t, py::array::c_style> idx({static_cast<py::ssize_t>(b), static_cast<py::ssize_t>(k)});
            infergrid::PostprocessTimings t;
            {
                py::gil_scoped_release release;
                t = infergrid::softmax_topk_fused_cuda(static_cast<const float*>(x_raw.data()), static_cast<float*>(vals.mutable_data()), static_cast<std::int64_t*>(idx.mutable_data()), b, c, k, block_size, device_index);
            }
            return py::make_tuple(vals, idx, post_dict(t));
        },
        py::arg("x"),
        py::arg("k"),
        py::arg("block_size") = 256,
        py::arg("device_index") = 0
    );

    py::class_<infergrid::PostprocessWorkspace>(m, "PostprocessWorkspace")
        .def(
            py::init<std::size_t, std::size_t, int, int>(),
            py::arg("max_batch"),
            py::arg("max_classes"),
            py::arg("max_k") = infergrid::kMaxTopK,
            py::arg("device_index") = 0
        )
        .def_property_readonly("max_batch", &infergrid::PostprocessWorkspace::max_batch)
        .def_property_readonly("max_classes", &infergrid::PostprocessWorkspace::max_classes)
        .def_property_readonly("max_k", &infergrid::PostprocessWorkspace::max_k)
        .def_property_readonly("device_index", &infergrid::PostprocessWorkspace::device_index)
        .def_property_readonly("output_generation", &infergrid::PostprocessWorkspace::output_generation)
        .def(
            "upload_logits",
            [](infergrid::PostprocessWorkspace& ws, const py::array& x_raw) {
                if (x_raw.ndim() != 2 || !x_raw.dtype().is(py::dtype::of<float>()) || !(x_raw.flags() & py::array::c_style)) {
                    throw py::value_error("Expected contiguous 2D float32 array");
                }
                const auto b = static_cast<std::size_t>(x_raw.shape(0));
                const auto c = static_cast<std::size_t>(x_raw.shape(1));
                py::gil_scoped_release release;
                ws.upload_logits(static_cast<const float*>(x_raw.data()), b, c);
            },
            py::arg("logits")
        )
        .def(
            "copy_logits_from_device_ptr",
            [](infergrid::PostprocessWorkspace& ws, std::uintptr_t ptr, std::size_t b, std::size_t c) {
                py::gil_scoped_release release;
                ws.copy_logits_from_device_ptr(ptr, b, c);
            },
            py::arg("src_device_ptr"),
            py::arg("batch"),
            py::arg("classes")
        )
        .def(
            "run_fused_resident",
            [post_dict](infergrid::PostprocessWorkspace& ws, std::size_t b, std::size_t c, int k, bool compute_probs, int block_size) {
                infergrid::PostprocessTimings t;
                {
                    py::gil_scoped_release release;
                    t = ws.run_fused_resident(b, c, k, compute_probs, block_size);
                }
                return post_dict(t);
            },
            py::arg("batch"),
            py::arg("classes"),
            py::arg("k"),
            py::arg("compute_probs") = true,
            py::arg("block_size") = 256
        )
        .def(
            "run_separate_resident",
            [post_dict](infergrid::PostprocessWorkspace& ws, std::size_t b, std::size_t c, int k, int block_size) {
                infergrid::PostprocessTimings t;
                {
                    py::gil_scoped_release release;
                    t = ws.run_separate_resident(b, c, k, block_size);
                }
                return post_dict(t);
            },
            py::arg("batch"),
            py::arg("classes"),
            py::arg("k"),
            py::arg("block_size") = 256
        )
        .def(
            "download_topk",
            [](infergrid::PostprocessWorkspace& ws, std::size_t b, int k, std::uint64_t expected_generation) {
                py::array_t<float, py::array::c_style> vals({static_cast<py::ssize_t>(b), static_cast<py::ssize_t>(k)});
                py::array_t<std::int64_t, py::array::c_style> idx({static_cast<py::ssize_t>(b), static_cast<py::ssize_t>(k)});
                {
                    py::gil_scoped_release release;
                    ws.download_topk(
                        static_cast<float*>(vals.mutable_data()),
                        static_cast<std::int64_t*>(idx.mutable_data()),
                        b, k, expected_generation
                    );
                }
                return py::make_tuple(vals, idx);
            },
            py::arg("batch"),
            py::arg("k"),
            py::arg("expected_generation") = 0
        );
}
