#include "kernelite/version.h"

#include <string_view>

#ifndef KERNELITE_VERSION
#error "KERNELITE_VERSION must be defined by the build system."
#endif

namespace kernelite {

std::string_view version() noexcept {
    // KERNELITE_VERSION expands to a string literal injected via CMake
    // (for example, "0.0.1"), so returning a string_view is zero-cost.
    return KERNELITE_VERSION;
}

} // namespace kernelite
