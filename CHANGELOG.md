# Changelog

All notable changes to this project will be documented in this file.

This changelog follows the [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) format, and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html). New changes are listed under `[Unreleased]` until they are tagged as a release.

## [Unreleased]

### Added
- Root `CMakeLists.txt` and `CMakePresets.json` (`debug`, `release`, `sanitize`, and `tidy` presets) using Ninja and C++20.
- `kernelite_core` static library with `kernelite::version()` (`core/include/kernelite/version.h`, `core/src/version.cpp`).
- GoogleTest unit-test harness (`core/tests/CMakeLists.txt`, `core/tests/smoke_test.cpp`) fetched via `FetchContent` (`v1.15.2`).
- Formatting, static analysis, and git hook configuration (`.clang-format`, `.clang-tidy`, `.pre-commit-config.yaml`).
- GitHub Actions CI workflow (`.github/workflows/ci.yml`) covering `g++`/`clang++` release builds, ASan/UBSan sanitizers, `clang-format`, and `clang-tidy`.
- Updated `README.md`, `CONTRIBUTING.md`, and `AGENTS.md` with preset commands, naming conventions, and sanitizer policy.
- `BlockManager` paged KV-cache allocator (`core/include/kernelite/block_manager.h`, `core/src/block_manager.cpp`) with invariants `I1`–`I5`, admission watermark, and strong exception safety.
- Unit tests for `BlockManager` (`core/tests/block_manager_test.cpp`) including fragmentation, determinism, and `BlockManagerTestPeer` corruption checks.
- Design documentation (`docs/design.md`) covering Block Manager internals, invariants, complexity, and address translation.
