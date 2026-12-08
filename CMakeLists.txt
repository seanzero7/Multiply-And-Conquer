# ECE 4122/6122 Final Project: Multiply and Conquer: Five Backends, One Network
# Builds one program, mlp, with all five backends (serial CPU, OpenMP CPU,
# naive CUDA, tiled CUDA, cuBLAS). On PACE-ICE: module load gcc/12.3.0 cuda/12.6.1
cmake_minimum_required(VERSION 3.18)
project(final_project LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()
#  from lab 4 CMakeLists.txt: GPU architectures, override with -DCMAKE_CUDA_ARCHITECTURES=90
if(NOT CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 70 80 90)
endif()

find_package(OpenMP REQUIRED)
find_package(CUDAToolkit REQUIRED)

add_executable(mlp
    src/main.cpp
    src/Matrix.cpp
    src/MnistData.cpp
    src/DenseLayer.cpp
    src/MLP.cpp
    src/CpuBackend.cpp
    src/CudaBackend.cu)
target_include_directories(mlp PRIVATE include)
target_compile_options(mlp PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra>)
target_link_libraries(mlp PRIVATE OpenMP::OpenMP_CXX CUDA::cudart CUDA::cublas)
