#pragma once

#include <string_view>

namespace kernelite {

/// Returns the Kernelite library version string (e.g. "0.0.1") injected by CMake.
/// Returns a std::string_view over a static string literal so calling this
/// performs no heap allocation and never throws.
std::string_view version() noexcept;

} // namespace kernelite
