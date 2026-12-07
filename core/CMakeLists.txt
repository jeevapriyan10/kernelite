# Core C++20 library (Block Manager, Scheduler, and shared engine core).
# Layering rule: core/ must never depend on CUDA or PyTorch.
add_library(kernelite_core STATIC
    src/block_manager.cpp
    src/version.cpp
)

# Provide a namespaced alias so internal tests and future bindings link to kernelite::core.
add_library(kernelite::core ALIAS kernelite_core)

# Expose core/include publicly so consumers use #include "kernelite/...".
target_include_directories(kernelite_core
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)

# Propagate the C++20 requirement to any target that links against kernelite::core.
target_compile_features(kernelite_core PUBLIC cxx_std_20)

# Apply strict warning flags (-Wall -Wextra -Wpedantic -Werror) only to our own target.
target_link_libraries(kernelite_core PRIVATE kernelite_options)

# Pass the project version string from CMake into version.cpp as a preprocessor macro.
target_compile_definitions(kernelite_core PRIVATE KERNELITE_VERSION="${PROJECT_VERSION}")

# When KERNELITE_CLANG_TIDY is ON, attach clang-tidy ONLY to kernelite_core so static
# analysis checks our core sources without running on test files or fetched GoogleTest.
if(KERNELITE_CLANG_TIDY)
    find_program(CLANG_TIDY_EXECUTABLE NAMES clang-tidy REQUIRED)
    set_target_properties(kernelite_core PROPERTIES CXX_CLANG_TIDY "${CLANG_TIDY_EXECUTABLE}")
endif()
