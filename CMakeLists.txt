cmake_minimum_required(VERSION 3.26)
project(MightyBatticeLoltzmann VERSION 0.1 LANGUAGES CXX)

# default to release build type
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
    set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS Debug Release RelWithDebInfo MinSizeRel)
endif()

# build options
option(MBL_ENABLE_CUDA "Build the CUDA solvers" ON)
option(MBL_ENABLE_MPI "Build the CUDA-aware MPI solver" OFF)
option(MBL_BUILD_LEGACY "Build earlier solvers and coursework examples" OFF)
option(MBL_FETCH_DEPS "Download pinned dependencies if they are missing" OFF)
set(MBL_PRECISION FP32 CACHE STRING "Simulation precision (FP32 or FP64)")
set_property(CACHE MBL_PRECISION PROPERTY STRINGS FP32 FP64)

if(NOT MBL_PRECISION MATCHES "^(FP32|FP64)$")
    message(FATAL_ERROR "MBL_PRECISION must be FP32 or FP64")
endif()
if(MBL_ENABLE_MPI AND NOT MBL_ENABLE_CUDA)
    message(FATAL_ERROR "MBL_ENABLE_MPI requires MBL_ENABLE_CUDA")
endif()

# toolchains
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(MBL_ENABLE_CUDA)
    # use configured CUDA targets first, then CUDAARCHS, then the project defaults
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND DEFINED ENV{CUDAARCHS})
        set(CMAKE_CUDA_ARCHITECTURES "$ENV{CUDAARCHS}" CACHE STRING "CUDA architectures")
    elseif(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES "75;80;90;100;120"
            CACHE STRING "CUDA architectures")
    endif()
    if(NOT CMAKE_CUDA_ARCHITECTURES)
        message(FATAL_ERROR "Set CMAKE_CUDA_ARCHITECTURES to at least one GPU target")
    endif()

    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD "${CMAKE_CXX_STANDARD}")
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    set(CMAKE_CUDA_EXTENSIONS OFF)

    # the CUDA targets link CUDA::cudart explicitly
    set(CMAKE_CUDA_RUNTIME_LIBRARY None)
    find_package(CUDAToolkit 12.8 REQUIRED)
endif()

if(MBL_ENABLE_MPI)
    find_package(MPI REQUIRED COMPONENTS CXX)
endif()

# dependencies and targets
include(CTest)
include(cmake/Dependencies.cmake)

add_subdirectory(implementations)
if(BUILD_TESTING)
    add_subdirectory(tests)
endif()
