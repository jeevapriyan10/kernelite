# Kernelite

[![CI](https://github.com/jeevapriyan10/kernelite/actions/workflows/ci.yml/badge.svg)](https://github.com/jeevapriyan10/kernelite/actions/workflows/ci.yml)

Kernelite is an open-source, hardware-agnostic inference engine for decoder-only transformer large language models (LLMs). It combines a C++20 paged KV-cache allocator (which splits attention cache memory into fixed-size blocks mapped by per-request block tables to limit memory waste), a custom CUDA decode-attention kernel developed in measured optimization stages, and a continuous-batching scheduler that updates the active batch at every token step. It also provides a plain C++ CPU reference backend implementing the same algorithm so the entire engine can be built, tested, and demonstrated on a laptop without an NVIDIA GPU. Around these core components sit a model runner for open-weight models, a CLI, an OpenAI-compatible REST server, and an ablation-based benchmark harness.

## Status

> **Under construction:** Kernelite is currently at Module M1 (CMake build system, GoogleTest harness, formatting/linting, and CI skeleton). No inference engine code, kernels, or performance results exist yet.

## Build and test

Kernelite uses `CMakePresets.json` with Ninja so every developer and CI job runs the exact same configurations:

- **Debug** (unoptimized, full debug symbols for `gdb`):
  ```bash
  cmake --preset debug && cmake --build --preset debug && ctest --preset debug
  ```
- **Release** (optimized `-O3` build, also used in CI):
  ```bash
  cmake --preset release && cmake --build --preset release && ctest --preset release
  ```
- **Sanitizers** (Debug build with AddressSanitizer and UndefinedBehaviorSanitizer enabled globally):
  ```bash
  cmake --preset sanitize && cmake --build --preset sanitize && ctest --preset sanitize
  ```
- **Static analysis** (Debug build running `clang-tidy` on `core/` sources):
  ```bash
  cmake --preset tidy && cmake --build --preset tidy
  ```

## Repository Layout

The repository is organized by layer so that memory management and scheduling stay independent of GPU-specific code:

- `core/` — C++20 engine core (paged KV-cache block manager, continuous-batching scheduler, and unit tests). Contains no CUDA and no PyTorch.
- `backends/` — Attention and KV-cache backend implementations behind a shared interface:
  - `backends/cpu/` — Plain C++20 reference backend (correctness oracle and CPU demo).
  - `backends/cuda/` — Custom CUDA C++ kernels with a raw-pointer interface.
- `bindings/` — `pybind11` C++/Python bindings (`kernelite._C`).
- `python/kernelite/` — Python orchestration, model adapters (`models/`), OpenAI-compatible REST API (`server/`), and benchmark harness (`bench/`).
- `tests/` — Python `pytest` test suite (CPU and GPU markers).
- `benchmarks/` — Committed benchmark result JSON files (`results/`) and GPU-session logs (`sessions/`).
- `scripts/` — Environment check, GPU session, and reporting helper scripts.
- `docs/` — Build plan, architecture documentation, and tutorials (`tutorials/`).
- `docker/` — Container definitions for CPU and CUDA environments.
- `.github/workflows/` — Continuous integration and release automation workflows.

## License

Licensed under the [Apache-2.0](LICENSE) license.
