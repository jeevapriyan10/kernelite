cmake_minimum_required(VERSION 3.22)

project(
    kernelite
    VERSION 0.0.1
    LANGUAGES CXX
)

# Require standard C++20 everywhere and disable compiler-specific GNU extensions
# so the codebase stays portable across GCC and Clang.
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Generate build/<preset>/compile_commands.json so clang-tidy and IDE language
# servers know the exact compiler flags and include paths for every file.
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# For single-configuration generators (like Ninja or Unix Makefiles), default to
# RelWithDebInfo when the user does not pass -DCMAKE_BUILD_TYPE=... explicitly.
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE
        RelWithDebInfo
        CACHE STRING "Choose the build type (Debug, Release, RelWithDebInfo, MinSizeRel)." FORCE
    )
endif()

# User-configurable build options.
option(KERNELITE_BUILD_TESTS "Build Kernelite C++ unit tests" ON)
option(KERNELITE_SANITIZE "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
option(KERNELITE_CLANG_TIDY "Run clang-tidy static analysis on core targets" OFF)

# Sanitizers must be applied globally BEFORE fetching or adding any dependencies
# (such as GoogleTest). Every object file linked into a sanitized binary should
# share the same sanitizer instrumentation so ASan/UBSan do not miss bugs or hit
# false-positive allocator/ODR mismatches across library boundaries.
if(KERNELITE_SANITIZE)
    add_compile_options(
        -fsanitize=address,undefined
        -fno-omit-frame-pointer
        -fno-sanitize-recover=all
    )
    add_link_options(
        -fsanitize=address,undefined
        -fno-omit-frame-pointer
        -fno-sanitize-recover=all
    )
endif()

# Define warning flags on an INTERFACE target rather than calling
# add_compile_options() globally. That way strict -Werror applies to Kernelite's
# own code, never to fetched third-party dependencies like GoogleTest.
add_library(kernelite_options INTERFACE)
target_compile_options(kernelite_options INTERFACE -Wall -Wextra -Wpedantic -Werror)

# Build the C++20 core library.
add_subdirectory(core)

# Fetch GoogleTest and build unit tests when testing is enabled.
if(KERNELITE_BUILD_TESTS)
    enable_testing()
    include(FetchContent)

    # Fetch GoogleTest v1.15.2 with a shallow clone (single commit, faster download).
    FetchContent_Declare(
        googletest
        GIT_REPOSITORY https://github.com/google/googletest.git
        GIT_TAG v1.15.2
        GIT_SHALLOW TRUE
    )

    # Prevent GoogleTest from adding install rules or overriding Windows CRT settings.
    set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
    set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)

    FetchContent_MakeAvailable(googletest)

    add_subdirectory(core/tests)
endif()
