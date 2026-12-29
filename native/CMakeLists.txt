cmake_minimum_required(VERSION 3.24)

project(infergrid_native LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)

# Explicit Ada Lovelace sm_89 target for RTX 4060 Laptop GPU (overridable at configure time).
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 89)
endif()

option(INFERGRID_BUILD_PYTHON_BINDINGS "Build optional Pybind11 Python extension" ON)
option(INFERGRID_BUILD_CPP_TESTS "Build standalone C++/CUDA sanitizer test binary" ON)

find_package(CUDAToolkit REQUIRED)

add_library(infergrid_cuda_core STATIC
    src/vector_add_cpu.cpp
    cuda/vector_add.cu
    cuda/preprocess.cu
    cuda/reduce.cu
    cuda/gemm.cu
    cuda/postprocess.cu
)
set_target_properties(infergrid_cuda_core PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    CUDA_SEPARABLE_COMPILATION OFF
)
target_include_directories(infergrid_cuda_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_compile_options(infergrid_cuda_core PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra -Wpedantic>
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr -Xcompiler=-Wall,-Wextra>
)
target_link_libraries(infergrid_cuda_core PUBLIC CUDA::cudart CUDA::cublas)

if(INFERGRID_BUILD_CPP_TESTS)
    add_executable(test_vector_add_cpp tests/test_vector_add_cpp.cpp)
    target_link_libraries(test_vector_add_cpp PRIVATE infergrid_cuda_core)
    target_compile_options(test_vector_add_cpp PRIVATE -O2 -Wall -Wextra -Wpedantic)
    # RPATH points at build-time CUDA toolkit lib64 strictly for the standalone C++ binary.
    set_target_properties(test_vector_add_cpp PROPERTIES
        BUILD_RPATH "${CUDAToolkit_LIBRARY_DIR}"
    )

    add_executable(test_preprocess_cpp tests/test_preprocess_cpp.cpp)
    target_link_libraries(test_preprocess_cpp PRIVATE infergrid_cuda_core)
    target_compile_options(test_preprocess_cpp PRIVATE -O2 -Wall -Wextra -Wpedantic)
    set_target_properties(test_preprocess_cpp PROPERTIES
        BUILD_RPATH "${CUDAToolkit_LIBRARY_DIR}"
    )

    add_executable(test_phase113_cpp tests/test_phase113_cpp.cpp)
    target_link_libraries(test_phase113_cpp PRIVATE infergrid_cuda_core)
    target_compile_options(test_phase113_cpp PRIVATE -O2 -Wall -Wextra -Wpedantic)
    set_target_properties(test_phase113_cpp PROPERTIES
        BUILD_RPATH "${CUDAToolkit_LIBRARY_DIR}"
    )
endif()

if(INFERGRID_BUILD_PYTHON_BINDINGS)
    find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
    find_package(pybind11 CONFIG REQUIRED)

    pybind11_add_module(_infergrid_cuda bindings/module.cpp)
    target_link_libraries(_infergrid_cuda PRIVATE infergrid_cuda_core)
    target_compile_definitions(_infergrid_cuda PRIVATE
        INFERGRID_CUDA_ARCH_STR="${CMAKE_CUDA_ARCHITECTURES}"
        INFERGRID_CUDA_VERSION_STR="${CUDAToolkit_VERSION}"
    )
    target_compile_options(_infergrid_cuda PRIVATE -O3 -Wall -Wextra)
    # Do NOT inject global LD_LIBRARY_PATH; link against CUDA runtime SONAME resolved
    # cleanly alongside existing .venv nvidia-cuda-runtime wheels or toolkit lib64.
    set_target_properties(_infergrid_cuda PROPERTIES
        BUILD_RPATH "$ORIGIN;${CUDAToolkit_LIBRARY_DIR}"
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/python"
    )
endif()
