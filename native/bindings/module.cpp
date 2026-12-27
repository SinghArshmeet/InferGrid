#include "infergrid/vector_add.hpp"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <cstddef>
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
}
