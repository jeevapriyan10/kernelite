#include "kernelite/version.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <gtest/gtest.h>
#include <numeric>
#include <span>
#include <string_view>

namespace kernelite {
namespace {

// Helper to verify whether a string_view matches MAJOR.MINOR.PATCH (digits and two dots).
bool is_semver_triplet(std::string_view text) {
    int dot_count = 0;
    std::size_t segment_length = 0;

    for (const char ch : text) {
        if (ch == '.') {
            if (segment_length == 0) {
                return false;
            }
            ++dot_count;
            segment_length = 0;
        } else if (std::isdigit(static_cast<unsigned char>(ch)) != 0) {
            ++segment_length;
        } else {
            return false;
        }
    }

    return dot_count == 2 && segment_length > 0;
}

// Compute the sum of an integer span at runtime to verify C++20 <span> support.
int sum_values(std::span<const int> values) {
    return std::accumulate(values.begin(), values.end(), 0);
}

// (a) Verify version() returns a non-empty string.
TEST(SmokeTest, VersionIsNonEmpty) { EXPECT_FALSE(version().empty()); }

// (b) Verify version() follows the MAJOR.MINOR.PATCH format (digits and two dots).
TEST(SmokeTest, VersionHasMajorMinorPatchFormat) {
    const std::string_view ver = version();
    EXPECT_TRUE(is_semver_triplet(ver)) << "Unexpected version string: " << ver;
}

// (c) Verify C++20 standard compilation (__cplusplus) and runtime std::span usage.
TEST(SmokeTest, Cpp20StandardAndSpanWork) {
    // Compile-time check proving the compiler targets C++20 (202002L) or newer.
    static_assert(__cplusplus >= 202002L, "Kernelite requires C++20 or later.");

    const std::array<int, 4> numbers{2, 4, 6, 8};
    const std::span<const int> view{numbers};

    EXPECT_EQ(view.size(), 4U);
    EXPECT_EQ(sum_values(view), 20);
}

// Tiny test fixture demonstrating SetUp() and the Arrange / Act / Assert pattern.
class VersionFixture : public ::testing::Test {
  protected:
    void SetUp() override {
        // Arrange shared baseline state before each test case runs.
        expected_prefix_ = "0.";
    }

    std::string_view expected_prefix_;
};

// (d) Fixture-based test using TEST_F with Arrange / Act / Assert structure.
TEST_F(VersionFixture, VersionStartsWithExpectedPrefix) {
    // Arrange: expected_prefix_ is initialized by SetUp() above.
    const std::string_view prefix = expected_prefix_;

    // Act: query the library version string.
    const std::string_view actual = version();

    // Assert: verify the returned version begins with the expected prefix.
    ASSERT_GE(actual.size(), prefix.size());
    EXPECT_TRUE(std::equal(prefix.begin(), prefix.end(), actual.begin()));
}

} // namespace
} // namespace kernelite
