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

mbl_find_dependency(spdlog spdlog::spdlog spdlog FETCHCONTENT_SOURCE_DIR_SPDLOG
    https://github.com/gabime/spdlog/archive/refs/tags/v1.15.2.tar.gz
    7a80896357f3e8e920e85e92633b14ba0f229c506e6f978578bdc35ba09e9a5d)

if(BUILD_TESTING)
    mbl_find_dependency(GTest GTest::gtest googletest FETCHCONTENT_SOURCE_DIR_GOOGLETEST
        https://github.com/google/googletest/archive/refs/tags/v1.15.2.tar.gz
        7b42b4d6ed48810c5362c265a17faebe90dc2373c885e5216439d37927f02926)
endif()
