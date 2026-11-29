add_executable(tests test_hello_world.cpp test_test.cpp)
target_link_libraries(tests PRIVATE GTest::gtest)

if(MBL_ENABLE_MPI)
    target_sources(tests PRIVATE gtest_mpi_main.cpp)
    target_include_directories(tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
    target_link_libraries(tests PRIVATE MPI::MPI_CXX)
    add_test(NAME unit
        COMMAND "${MPIEXEC_EXECUTABLE}" ${MPIEXEC_NUMPROC_FLAG} 1 ${MPIEXEC_PREFLAGS}
            $<TARGET_FILE:tests> ${MPIEXEC_POSTFLAGS}
    )
else()
    target_sources(tests PRIVATE gtest_main.cpp)
    add_test(NAME unit COMMAND tests)
endif()
