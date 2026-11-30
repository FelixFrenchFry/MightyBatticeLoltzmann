include(FetchContent)

function(mbl_find_dependency package target content source_variable url sha256)
    if(NOT ${source_variable})
        find_package(${package} CONFIG QUIET)
    endif()
    if(TARGET ${target})
        return()
    endif()

    if(NOT MBL_FETCH_DEPS AND NOT ${source_variable})
        message(FATAL_ERROR
            "Could not find ${package}. Install its development package, point "
            "${source_variable} to its source directory, or configure with MBL_FETCH_DEPS=ON.")
    endif()
    FetchContent_Declare(${content} URL "${url}" URL_HASH "SHA256=${sha256}")
    FetchContent_MakeAvailable(${content})
endfunction()

# vendored copy, see third_party/README.md
add_subdirectory("${PROJECT_SOURCE_DIR}/third_party/spdlog" EXCLUDE_FROM_ALL SYSTEM)

if(BUILD_TESTING)
    mbl_find_dependency(GTest GTest::gtest googletest FETCHCONTENT_SOURCE_DIR_GOOGLETEST
        https://github.com/google/googletest/archive/refs/tags/v1.15.2.tar.gz
        7b42b4d6ed48810c5362c265a17faebe90dc2373c885e5216439d37927f02926)
endif()
