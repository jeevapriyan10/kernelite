# AGENTS.md — Instructions for AI Coding Agents

This file defines the technical rules and working agreements for AI coding agents working in the **Kernelite** repository.

## Project Summary

Kernelite is a hardware-agnostic LLM inference engine built around a C++20 paged KV-cache allocator, a continuous-batching scheduler, a CPU reference backend (the correctness oracle), staged CUDA decode-attention kernels, and a Python model runner, CLI, REST server, and benchmark harness.

## Layering Rule

- **`core/` contains NO CUDA and NO PyTorch.** The Block Manager and Scheduler in `core/` must be pure, deterministic C++20 (no hidden randomness or wall-clock reads inside scheduling/allocation decisions).
- **`backends/cpu/`** is plain C++20 (correctness oracle; no CUDA, no PyTorch).
- **`backends/cuda/`** uses a raw-pointer ABI (device pointers, shapes, dtype, CUDA stream) and must not include PyTorch headers.

## Coding Standards (from `docs/build-plan.md`, Section 14)

### C++ / CUDA
- Use **C++20**, compiled with `-Wall -Wextra -Wpedantic -Werror`.
- Enforce **`clang-format`** and **`clang-tidy`** (`clang-tidy` runs on `core/` sources via `KERNELITE_CLANG_TIDY`, never on tests or fetched dependencies).
- **Naming convention** (all C++ code lives in `namespace kernelite`, enforced in `.clang-tidy`):
  - Files: `snake_case`
  - Types (classes, structs, enums, aliases, template parameters): `PascalCase`
  - Functions, variables, namespaces: `snake_case`
  - Constants: `kPascalCase`
  - Private and protected data members: `snake_case_` (trailing underscore)
  - Macros: `KERNELITE_UPPER_SNAKE`
- **Sanitizer policy:** When `KERNELITE_SANITIZE=ON` (preset `sanitize`), apply `-fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all` as global compile and link options *before* fetching dependencies so GoogleTest and other dependencies are instrumented consistently alongside Kernelite.
- Use **RAII** for every resource (device memory, streams, events). No raw `new`/`delete` or unowned `cudaMalloc` outside the pool wrapper.
- Wrap every CUDA runtime call in `CUDA_CHECK(...)` and check for errors after every kernel launch.
- Give every CUDA kernel a header comment describing: purpose, grid/block layout, memory access pattern, assumptions (alignment, `head_dim`), and the bytes-moved formula used for bandwidth calculations.

### Build, Test, and Lint Commands
- `cmake --preset debug && cmake --build --preset debug && ctest --preset debug`
- `cmake --preset release && cmake --build --preset release && ctest --preset release`
- `cmake --preset sanitize && cmake --build --preset sanitize && ctest --preset sanitize`
- `cmake --preset tidy && cmake --build --preset tidy`
- `clang-format --dry-run --Werror <c/cpp files>`

### Python
- Target **Python 3.10+** with **type hints** throughout.
- Format and lint with **`ruff`**, type-check the package with **`mypy`**, and test with **`pytest`**.
- Validate tensor devices, dtypes, shapes, contiguity, and alignment in Python before passing raw pointers to C++; bad inputs must raise clear exceptions, never crash.

## Behavior Rules

1. **Stay inside the requested module:** Do not create files, features, or refactors belonging to later or unrelated modules.
2. **Keep diffs small:** Make focused, minimal changes (one topic at a time).
3. **Comment for a learner:** Write short, clear comments and prose explaining non-obvious *why* decisions and systems concepts for someone learning C++/CUDA/LLM serving.
4. **Never invent measurements:** Never fabricate benchmark numbers, speedups, or test results. Every published number must trace to a real file in `benchmarks/results/`.
5. **Never commit secrets:** Never commit `.env` files, API keys, tokens, credentials, or large model weights.
6. **Ask when unsure:** If requirements or design choices are ambiguous, ask the user before guessing.
7. **Report verification honestly:** State clearly in your final summary what was verified (commands run and observed results) and what was NOT verified.
