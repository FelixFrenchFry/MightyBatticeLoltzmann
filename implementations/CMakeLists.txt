add_library(mbl_options INTERFACE)
target_compile_definitions(mbl_options INTERFACE "USE_${MBL_PRECISION}")

add_executable(cpu_01
    cpu/01/src/main.cpp
    cpu/01/src/collision.cpp
    cpu/01/src/conditions.cpp
    cpu/01/src/density.cpp
    cpu/01/src/streaming.cpp
    cpu/01/src/velocity.cpp
    cpu/01/tools/export.cpp
)
target_link_libraries(cpu_01 PRIVATE mbl_options spdlog::spdlog)

if(MBL_ENABLE_CUDA)
    add_library(mbl_cuda_options INTERFACE)
    target_compile_options(mbl_cuda_options INTERFACE
        $<$<COMPILE_LANGUAGE:CUDA>:--maxrregcount=240>
    )
    target_link_libraries(mbl_cuda_options INTERFACE mbl_options CUDA::cudart spdlog::spdlog)
    add_subdirectory(cuda_basic)

    if(MBL_ENABLE_MPI)
        add_subdirectory(cuda_mpi)
    endif()
    if(MBL_BUILD_LEGACY)
        add_executable(milestone_02 milestones/02/src/main.cpp milestones/02/src/streaming.cu)
        target_link_libraries(milestone_02 PRIVATE mbl_cuda_options)

        add_executable(milestone_03 milestones/03/src/main.cpp milestones/03/src/collision.cu)
        target_link_libraries(milestone_03 PRIVATE mbl_cuda_options)

        set_target_properties(milestone_02 milestone_03 PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/milestones"
        )

        if(MBL_ENABLE_MPI)
            add_executable(playground_01 playground/01/src/main.cpp playground/01/src/minimal.cu)
            target_link_libraries(playground_01 PRIVATE mbl_cuda_options MPI::MPI_CXX)
            set_target_properties(playground_01 PROPERTIES
                RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/playground"
            )
        endif()
    endif()
endif()
