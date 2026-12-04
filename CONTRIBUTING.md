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

## Benchmark & Performance Claims

Never type, guess, or invent performance numbers in documentation, commit messages, or pull requests. Every published measurement must come directly from a committed JSON result file in `benchmarks/results/` (paired with its hardware and environment metadata).
