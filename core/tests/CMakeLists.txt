# Unit tests for the C++20 core library using GoogleTest.
add_executable(kernelite_core_tests
    block_manager_test.cpp
    smoke_test.cpp
)

# Link against kernelite::core, GoogleTest's default main(), and our strict warning flags.
target_link_libraries(kernelite_core_tests
    PRIVATE
        kernelite::core
        GTest::gtest_main
        kernelite_options
)

# Automatically register each TEST / TEST_F case with CTest so ctest reports
# individual test names rather than a single monolithic executable entry.
include(GoogleTest)
gtest_discover_tests(kernelite_core_tests)
