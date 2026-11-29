add_library(mbl_cuda_mpi_support STATIC tools/data_export.cpp)
target_link_libraries(mbl_cuda_mpi_support PUBLIC mbl_cuda_options MPI::MPI_CXX)

function(mbl_add_cuda_mpi version)
    set(target cuda_mpi_${version})
    add_executable(${target}
        ${version}/src/main.cpp
        ${version}/src/initialization.cu
        ${version}/src/simulation.cu
    )
    target_link_libraries(${target} PRIVATE mbl_cuda_mpi_support)
endfunction()

mbl_add_cuda_mpi(04)

include(CheckCXXSymbolExists)
include(CMakePushCheckState)
cmake_push_check_state(RESET)
set(CMAKE_REQUIRED_LIBRARIES MPI::MPI_CXX)
check_cxx_symbol_exists(MPIX_Query_cuda_support "mpi.h;mpi-ext.h" MBL_HAVE_MPIX_QUERY_CUDA_SUPPORT)
cmake_pop_check_state()
if(MBL_HAVE_MPIX_QUERY_CUDA_SUPPORT)
    target_compile_definitions(cuda_mpi_04 PRIVATE MBL_HAVE_MPIX_QUERY_CUDA_SUPPORT)
endif()
if(MBL_BUILD_LEGACY)
    # Versions 05 and 07 are source references.
    foreach(version IN ITEMS 01 02 03 06)
        mbl_add_cuda_mpi(${version})
    endforeach()
endif()
