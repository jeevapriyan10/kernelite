#!/usr/bin/env bash
# Kernelite environment verification script (Module M0).
# Checks required toolchain binaries, WSL filesystem placement, Git settings,
# and whether g++ can compile and run a tiny C++20 program with strict warnings.

# -u: treat unset variables as an error so typos fail loudly.
# -o pipefail: make a pipeline fail if any command in it fails.
# We intentionally do NOT use `set -e` because a failed check must not abort the
# script early; we want to run all checks, count failures, and print a full summary.
set -uo pipefail

# Track check outcomes so we can print a summary and exit 0 only when zero checks fail.
PASS_COUNT=0
FAIL_COUNT=0
WARN_COUNT=0

# Track our temporary directory globally so the EXIT trap can always clean it up.
TMP_DIR=""

# Cleanup function registered with `trap`; runs automatically when the script exits.
cleanup() {
    if [[ -n "$TMP_DIR" && -d "$TMP_DIR" ]]; then
        rm -rf "$TMP_DIR"
    fi
}
trap cleanup EXIT

# Helper functions for consistent, readable output formatting.
pass() {
    PASS_COUNT=$((PASS_COUNT + 1))
    printf '[PASS] %s\n' "$1"
}

fail() {
    FAIL_COUNT=$((FAIL_COUNT + 1))
    printf '[FAIL] %s\n' "$1"
}

warn() {
    WARN_COUNT=$((WARN_COUNT + 1))
    printf '[WARN] %s\n' "$1"
}

info() {
    printf '[INFO] %s\n' "$1"
}

# Extract a concise version line from multi-line `--version` output without using pipes
# (avoiding SIGPIPE under `set -o pipefail` when `head` closes early).
first_version_line() {
    local text="$1"
    local line
    while IFS= read -r line; do
        if [[ "$line" == *[Vv]ersion* ]]; then
            printf '%s' "$line"
            return 0
        fi
    done <<< "$text"
    while IFS= read -r line; do
        if [[ -n "$line" ]]; then
            printf '%s' "$line"
            return 0
        fi
    done <<< "$text"
}

# Compare two dot-separated version strings (major.minor) numerically.
# Returns 0 if actual >= required, or 1 if actual < required.
version_ge() {
    local actual="$1"
    local required="$2"

    # Extract major and minor components and strip any trailing non-digit suffixes.
    local act_maj="${actual%%.*}"
    act_maj="${act_maj%%[!0-9]*}"
    local act_min="0"
    if [[ "$actual" == *.* ]]; then
        act_min="${actual#*.}"
        act_min="${act_min%%.*}"
        act_min="${act_min%%[!0-9]*}"
    fi

    local req_maj="${required%%.*}"
    req_maj="${req_maj%%[!0-9]*}"
    local req_min="0"
    if [[ "$required" == *.* ]]; then
        req_min="${required#*.}"
        req_min="${req_min%%.*}"
        req_min="${req_min%%[!0-9]*}"
    fi

    # Default empty segments to 0 so arithmetic comparison never fails under `set -u`.
    act_maj="${act_maj:-0}"
    act_min="${act_min:-0}"
    req_maj="${req_maj:-0}"
    req_min="${req_min:-0}"

    # Force base-10 (10#) so numbers like 08 or 09 are never interpreted as invalid octal.
    if (( 10#$act_maj > 10#$req_maj )); then
        return 0
    elif (( 10#$act_maj == 10#$req_maj && 10#$act_min >= 10#$req_min )); then
        return 0
    fi
    return 1
}

# Generic check for a required tool that just needs to exist and report a version.
check_required_tool() {
    local name="$1"
    local ver_flag="${2:---version}"
    if ! command -v "$name" >/dev/null 2>&1; then
        fail "$name: not found in PATH"
        return 1
    fi
    # Capture output with `|| true` in case a tool exits non-zero on version flags.
    local raw_ver
    raw_ver="$("$name" "$ver_flag" 2>&1 || true)"
    local ver_line
    ver_line="$(first_version_line "$raw_ver")"
    pass "$name: ${ver_line:-installed}"
}

printf '=== Kernelite Environment Check ===\n\n'

# --- 1. Required tools with minimum versions ---

# g++ (>= 11): `-dumpfullversion -dumpversion` prints a clean numeric version like 11.4.0.
if command -v g++ >/dev/null 2>&1; then
    gxx_num="$(g++ -dumpfullversion -dumpversion 2>/dev/null || g++ -dumpversion 2>/dev/null || true)"
    gxx_raw="$(g++ --version 2>&1 || true)"
    gxx_line="$(first_version_line "$gxx_raw")"
    if [[ -n "$gxx_num" ]] && version_ge "$gxx_num" "11.0"; then
        pass "g++ (>= 11): $gxx_num ($gxx_line)"
    else
        fail "g++ (>= 11 required): found '${gxx_num:-unknown}' ($gxx_line)"
    fi
else
    fail "g++ (>= 11 required): not found in PATH"
fi

# cmake (>= 3.22): parse the numeric version out of `cmake --version`.
if command -v cmake >/dev/null 2>&1; then
    cmake_raw="$(cmake --version 2>&1 || true)"
    cmake_line="$(first_version_line "$cmake_raw")"
    # Extract the first X.Y or X.Y.Z token via bash regex matching.
    cmake_num=""
    if [[ "$cmake_line" =~ ([0-9]+\.[0-9]+(\.[0-9]+)?) ]]; then
        cmake_num="${BASH_REMATCH[1]}"
    fi
    if [[ -n "$cmake_num" ]] && version_ge "$cmake_num" "3.22"; then
        pass "cmake (>= 3.22): $cmake_num ($cmake_line)"
    else
        fail "cmake (>= 3.22 required): found '${cmake_num:-unknown}' ($cmake_line)"
    fi
else
    fail "cmake (>= 3.22 required): not found in PATH"
fi

# ninja, git
check_required_tool "ninja" "--version"
check_required_tool "git" "--version"

# python3 (>= 3.10) and venv module importability
if command -v python3 >/dev/null 2>&1; then
    py_raw="$(python3 --version 2>&1 || true)"
    py_line="$(first_version_line "$py_raw")"
    py_num=""
    if [[ "$py_line" =~ ([0-9]+\.[0-9]+(\.[0-9]+)?) ]]; then
        py_num="${BASH_REMATCH[1]}"
    fi
    if [[ -n "$py_num" ]] && version_ge "$py_num" "3.10"; then
        pass "python3 (>= 3.10): $py_num ($py_line)"
    else
        fail "python3 (>= 3.10 required): found '${py_num:-unknown}' ($py_line)"
    fi

    # Verify that the standard-library `venv` module is installed and importable
    # (on Ubuntu/Debian, python3 may exist without the `python3-venv` package).
    if python3 -c "import venv" >/dev/null 2>&1; then
        pass "python3 venv module: importable"
    else
        fail "python3 venv module: cannot import venv (install python3-venv)"
    fi
else
    fail "python3 (>= 3.10 required): not found in PATH"
    fail "python3 venv module: skipped because python3 is missing"
fi

# Remaining required C++ / debugging / download tools
check_required_tool "clang-format" "--version"
check_required_tool "clang-tidy" "--version"
check_required_tool "gdb" "--version"
check_required_tool "curl" "--version"

# --- 2. Optional CUDA compiler (nvcc) ---
# Missing nvcc is INFO, not FAIL, because CPU development does not require CUDA yet.
if command -v nvcc >/dev/null 2>&1; then
    nvcc_raw="$(nvcc --version 2>&1 || true)"
    nvcc_line="$(first_version_line "$nvcc_raw")"
    info "nvcc (optional): $nvcc_line"
else
    info "nvcc (optional): not found (a missing CUDA toolkit is expected at this stage)"
fi

# --- 3. WSL and filesystem placement checks ---
# /proc/version includes "microsoft" on WSL1/WSL2 kernels.
if [[ -r /proc/version ]] && grep -qi "microsoft" /proc/version; then
    pass "WSL check: running under WSL (/proc/version mentions microsoft)"
else
    warn "WSL check: not running under WSL (/proc/version does not mention microsoft)"
fi

# Resolve physical path (`pwd -P`) so symlinks pointing into /mnt/ are also caught.
# Files stored under /mnt/c/... cross the Windows/Linux boundary and have slow I/O.
REAL_PWD="$(pwd -P)"
if [[ "$REAL_PWD" == /mnt || "$REAL_PWD" == /mnt/* ]]; then
    fail "Filesystem check: current directory ($REAL_PWD) is under /mnt/ (move repo to Linux filesystem)"
else
    pass "Filesystem check: current directory ($REAL_PWD) is not under /mnt/"
fi

# --- 4. Git configuration and remote check ---
if command -v git >/dev/null 2>&1; then
    git_name="$(git config --get user.name 2>/dev/null || true)"
    if [[ -n "$git_name" ]]; then
        pass "git user.name: $git_name"
    else
        fail "git user.name: not set"
    fi

    git_email="$(git config --get user.email 2>/dev/null || true)"
    if [[ -n "$git_email" ]]; then
        pass "git user.email: $git_email"
    else
        fail "git user.email: not set"
    fi

    origin_url="$(git remote get-url origin 2>/dev/null || true)"
    if [[ -n "$origin_url" ]]; then
        info "git remote 'origin': $origin_url"
    else
        info "git remote 'origin': (not configured)"
    fi
else
    fail "git config checks: skipped because git is missing"
fi

# --- 5. Tiny C++20 compile-and-run test ---
if command -v g++ >/dev/null 2>&1; then
    # Create an isolated temp directory; the EXIT trap removes it automatically.
    TMP_DIR="$(mktemp -d)"
    CPP_SRC="$TMP_DIR/check_cpp20.cpp"
    CPP_BIN="$TMP_DIR/check_cpp20"

    # Use std::array, std::span, and std::integral (C++20 features supported in g++ >= 11).
    cat <<'EOF' > "$CPP_SRC"
#include <array>
#include <concepts>
#include <iostream>
#include <span>

template <std::integral T>
constexpr T sum_span(std::span<const T> values) {
    T total = 0;
    for (T v : values) {
        total += v;
    }
    return total;
}

int main() {
    constexpr std::array<int, 4> nums{1, 2, 3, 4};
    std::cout << sum_span(std::span<const int>{nums}) << '\n';
    return 0;
}
EOF

    if g++ -std=c++20 -Wall -Wextra -Wpedantic -Werror "$CPP_SRC" -o "$CPP_BIN"; then
        if cpp_out="$("$CPP_BIN")" && [[ "$cpp_out" == "10" ]]; then
            pass "C++20 compile & run (-std=c++20 -Wall -Wextra -Wpedantic -Werror): output=$cpp_out"
        else
            fail "C++20 compile & run: compiled, but execution failed or gave unexpected output"
        fi
    else
        fail "C++20 compile & run: compilation failed with -std=c++20 -Wall -Wextra -Wpedantic -Werror"
    fi
else
    fail "C++20 compile & run: skipped because g++ is missing"
fi

# --- Summary ---
printf '\nSummary: %d passed, %d failed, %d warning(s)\n' "$PASS_COUNT" "$FAIL_COUNT" "$WARN_COUNT"

if [[ "$FAIL_COUNT" -eq 0 ]]; then
    exit 0
else
    exit 1
fi
