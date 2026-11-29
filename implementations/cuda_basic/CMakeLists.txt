add_library(mbl_cuda_basic_support STATIC tools/data_export.cpp tools/data_processing.cu)
target_link_libraries(mbl_cuda_basic_support PUBLIC mbl_cuda_options)

function(mbl_add_cuda_basic version)
    set(target cuda_basic_${version})
    add_executable(${target} ${version}/src/main.cpp)
    foreach(source IN LISTS ARGN)
        target_sources(${target} PRIVATE ${version}/src/${source}.cu)
    endforeach()
    target_link_libraries(${target} PRIVATE mbl_cuda_basic_support)
endfunction()

mbl_add_cuda_basic(18 initialization simulation)

if(MBL_BUILD_LEGACY)
    mbl_add_cuda_basic(01 simulation)
    foreach(version IN ITEMS 02 03)
        mbl_add_cuda_basic(${version} collision density initialization streaming velocity)
    endforeach()
    mbl_add_cuda_basic(04 collision_streaming density_velocity initialization)

    # Versions 06 and 09 are unfinished.
    foreach(version IN ITEMS 05 07 08 10 11 12 13 14 15 16 17 19)
        mbl_add_cuda_basic(${version} initialization simulation)
    endforeach()
endif()
