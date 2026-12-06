# Contributing to Kernelite

Thank you for contributing! This guide explains the basic workflow used in this repository so every change stays small, traceable, and easy to review.

## Branch Naming

Create a separate branch for each module using the `module/NN-name` format (where `NN` is the two-digit module number):

- `module/00-foundation`
- `module/01-block-manager`
- `module/02-cpu-backend`

## Commit Messages

Use [Conventional Commits](https://www.conventionalcommits.org/) (`type(scope): short summary` or `type: short summary`) so changes are clear and easy to scan in history.

Examples:

- `chore(repo): initialize module M0 directory skeleton and tooling checks`
- `feat(core): implement paged KV block manager allocator`
- `test(core): add property-based tests for block manager invariants`
- `docs(readme): link ablation tables to benchmark result files`

## Pull Requests and Merging

- **One pull request per module:** Keep each PR focused on a single module so diffs remain small and reviewable.
- **Squash merge:** Merge pull requests using **squash merge** so `main` has one clean commit per module.

## Local Setup, Presets, and Formatting

Install the pre-commit hooks once after cloning so formatting and file hygiene are checked automatically before every commit:

```bash
pre-commit install
```

Build and test locally with CMake presets (`CMakePresets.json`):

- `cmake --preset debug && cmake --build --preset debug && ctest --preset debug` — Debug build + GoogleTest suite.
- `cmake --preset release && cmake --build --preset release && ctest --preset release` — Release build + GoogleTest suite.
- `cmake --preset sanitize && cmake --build --preset sanitize && ctest --preset sanitize` — Debug build with AddressSanitizer and UndefinedBehaviorSanitizer.
- `cmake --preset tidy && cmake --build --preset tidy` — Runs `clang-tidy` on `core/` sources.
- `clang-format --dry-run --Werror <files>` — Checks C/C++/CUDA formatting without modifying files.

## C++ Naming Convention

All C++ code lives inside `namespace kernelite` and follows these naming rules (enforced by `.clang-tidy`):

- **Files:** `snake_case` (e.g., `version.h`, `smoke_test.cpp`)
- **Types (classes, structs, enums, aliases, template parameters):** `PascalCase`
- **Functions, variables, namespaces:** `snake_case`
- **Constants (`const`/`constexpr`/enum values):** `kPascalCase`
- **Private and protected data members:** `snake_case_` (trailing underscore)
- **Macros:** `KERNELITE_UPPER_SNAKE`

## Benchmark & Performance Claims

Never type, guess, or invent performance numbers in documentation, commit messages, or pull requests. Every published measurement must come directly from a committed JSON result file in `benchmarks/results/` (paired with its hardware and environment metadata).
