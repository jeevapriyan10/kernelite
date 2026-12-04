# Kernelite: Complete Build Plan

**A Hardware-Agnostic LLM Inference Engine: Paged KV-Cache, Custom CUDA Decode Attention, and Continuous Batching**

> *Tagline:* Fit more requests in the same memory. Keep the GPU busy every token.
>
> *One-line pitch:* Kernelite is an open-source inference engine for decoder-only transformer models. It stores the attention KV cache in fixed-size pages instead of one big block per request, decodes attention with a hand-written CUDA kernel, and schedules requests at every token step (continuous batching). It also ships a CPU reference backend, so the whole system can be developed, tested and demonstrated on a laptop with no NVIDIA GPU.

**Document status:** v1.0 draft, 3 November 2026. A living document. Update it as you build.
**Owner:** solo builder. **Budget:** about 8 weeks at 5 hours/week (about 40 hours) before 1 January 2027, with stretch work after.
**Reference format:** structured after the AeroCore build plan, adapted to GPU systems and ML infrastructure.

---

## Table of Contents

1. Executive Summary
2. Corrections to the Original Idea
3. Goals, Non-Goals & Engineering Principles
4. The Problem
5. Audience, Use Cases & Honest Positioning
6. The Solution on One Page
7. System Architecture
8. Supported Models ("Any Transformer": What That Honestly Means)
9. Complete Feature List by Tier
10. Detailed Design (Allocator, Kernels, Scheduler, Model Runner)
11. Interfaces & Data Formats (Python API, CLI, REST, Config)
12. Requirements & Traceability
13. Correctness Analysis & Honest Limits
14. Coding Standard
15. Testing Strategy
16. Benchmarking Plan (Methodology, Baselines, Roofline)
17. Developer Manual (CLI, Config, Repo Layout)
18. Environment Setup (No-GPU Laptop, WSL2, Colab, Kaggle, Friend's Laptop)
19. Deployment, CI, Packaging & Open-Source Release
20. Roadmap: Versions, Weeks & Learning Plan
21. Risk Analysis
22. Decision Log & Open Items
23. Resume & Interview Kit
24. Technical Report Plan
25. Learning Resources
26. Glossary

---

## 1. Executive Summary

A large language model (LLM) writes text one token at a time. Each new token needs an "attention" computation over every earlier token. To avoid recomputing the past, the GPU stores each earlier token's **Key** and **Value** vectors in the **KV cache**. For a serving system, this cache is the main memory consumer and the main speed bottleneck.

Naive systems reserve one contiguous chunk of GPU memory per request, sized for the longest possible output. Most of that memory sits unused, and the leftover gaps are too fragmented to reuse. Fewer requests fit, so the GPU does less work per second.

**Kernelite** builds the three ideas that fix this and proves they work:

- A **paged KV-cache allocator** (C++20). Cache memory is divided into small fixed-size blocks. A per-request **block table** maps logical token positions to physical blocks, like an operating system's page table. Waste is limited to the last partly filled block of each request.
- A **custom CUDA decode-attention kernel** that reads the cache through the block table, built up in measured stages (naive, coalesced, vectorized, warp-shuffle reductions, split-KV, grouped-query aware) so each optimization has a number attached.
- A **continuous-batching scheduler**. Requests join and leave the running batch at every token step, so a short request finishing never leaves the GPU idle waiting for a long one.

Around those three pieces sit a model runner that loads real open models, a CPU reference backend for testing and for demonstrating the system without a GPU, a CLI, an OpenAI-compatible REST server, a benchmark harness with rigorous methodology, and a pip-installable Python package.

**What makes it different from a typical student project:**

1. **It runs on a laptop with no GPU.** The CPU reference backend implements the identical algorithm, so allocator, scheduler and correctness are developed and shown locally; the CUDA backend plugs in behind the same interface.
2. **Every optimization is an ablation.** Kernel versions, block sizes, paging on/off and continuous vs. static batching are each measured separately.
3. **Honest benchmarks.** Bandwidth is reported against a measured achievable peak, workloads and hardware are recorded, and baselines (HuggingFace, naive concatenation, vLLM where it runs) use the same model and hardware.
4. **Config-driven model support.** Models are described by a `ModelSpec` read from the model's own configuration, not hard-coded.
5. **Engineering process.** Differential testing against PyTorch/HuggingFace, property-based allocator tests, sanitizers, CI, and a written technical report.

---

## 2. Corrections to the Original Idea

The original one-page idea had several statements that would not survive an interview. They are corrected here and the rest of the plan uses the corrected versions.

| Original statement | Problem | Corrected approach |
|---|---|---|
| Name: "Low-Latency Key-Value Cache" | Sounds like a Redis-style general cache | The cache here is the **attention KV cache** of transformers. The tagline and README say so explicitly. |
| Diagram: "Tiled Shared Memory GEMM" for decode | Decode with one query token per request is a **matrix-vector** product, which is memory-bound, so tiling for data reuse helps little | Decode kernel: coalesced vectorized loads, warp-shuffle reductions, online softmax. A tiled shared-memory kernel *is* appropriate for **prefill** attention (many query tokens, compute-bound, GEMM-like), so the diagram's GEMM goes there. |
| "Nsight Systems" for compute occupancy and roofline | Nsight Systems shows timelines (kernel launches, copies, gaps). Kernel-level bandwidth and occupancy counters come from **Nsight Compute** | Use Nsight Systems for timeline and transfer analysis, Nsight Compute for kernel counters, and CUDA events plus a measured bandwidth baseline where counters are unavailable (see 16.5). |
| "Eradicated internal fragmentation" | Paging removes external fragmentation and bounds internal waste, but does not eliminate it | Claim: internal waste is at most `block_size - 1` token slots per request per layer-group, average about half a block. Measured, not asserted. |
| "2.4x throughput over naive concatenation" and ">70% roofline" written as results | They are targets, not measurements. Claiming them without data would be false | Treated as **targets to verify**. Resume bullets are filled only from stored benchmark files (Section 23). |
| CUTLASS and Triton both in the stack | Hand-written CUDA does not need CUTLASS, and decode is not a GEMM | Core is hand-written CUDA C++. cuBLAS (through PyTorch) does the large matrix multiplies. Triton is an optional comparison kernel in Tier 3. CUTLASS is out of v1.0. |
| "Zero-copy pinned host memory" in the diagram | Zero-copy (device reads host memory over PCIe) is far too slow for KV data | Pinned host memory is used for **swapping** preempted requests' blocks (Tier 3), measured with Nsight Systems. |
| Not stated: how a full model runs around the kernel | A kernel alone shows nothing | A model runner (embeddings, projections, MLP, norms, sampling) is part of the plan (Section 10.5). |

---

## 3. Goals, Non-Goals & Engineering Principles

### 3.1 Goals

| ID | Goal |
|---|---|
| G1 | Build a working paged-KV, continuous-batching inference engine that generates correct text from real open models. |
| G2 | Make correctness provable: output matches HuggingFace/PyTorch within documented tolerances. |
| G3 | Make performance claims measured: kernel bandwidth, throughput, latency percentiles, memory efficiency, each with ablations. |
| G4 | Run end to end on a machine with no NVIDIA GPU (CPU backend), and on CUDA GPUs through the same interfaces. |
| G5 | Ship as a real package: `pip install`, CLI, REST server, Docker image, documentation, Apache-2.0 license. |
| G6 | Learn GPU programming, memory systems, scheduling and benchmarking properly, with correctness before speed. |
| G7 | Produce a technical report with reproducible benchmark results. |

### 3.2 Non-Goals (written down so scope stays under control)

- Not a competitor to vLLM, TensorRT-LLM or SGLang in speed or features. Those projects have large teams.
- Not multi-GPU, not tensor/pipeline parallel (documented future work).
- Not training or fine-tuning.
- Not encoder-decoder, vision, mixture-of-experts, state-space or multi-head-latent-attention models in v1.0.
- No AMD/ROCm or Apple Metal backend in v1.0 (the backend interface leaves room for them).
- No GUI. The terminal demo and the REST API are the user surfaces.
- No claim of use inside commercial hosted assistants (see 5.3).

### 3.3 Engineering Principles

1. **Correct first, then fast.** A fast kernel with a wrong result is worth nothing. Every GPU kernel is checked against the CPU reference.
2. **Measure, never guess.** Every number in the README, report or resume comes from a stored benchmark file with its environment.
3. **One idea per ablation.** Change one thing at a time so each result is explainable.
4. **No hidden allocation in the hot path.** The KV pool is allocated once at startup. The decode loop does not call `cudaMalloc`.
5. **The backend interface is the seam.** Scheduler and allocator know nothing about CUDA. CUDA knows nothing about scheduling.
6. **Fail loudly.** Out-of-memory, bad configs and unsupported models give clear errors, never silent wrong output.
7. **Simple beats clever.** When two designs work, pick the one you can explain on a whiteboard.

---

## 4. The Problem

**Memory problem.** Per generated token, the cache stores K and V for every layer. Example (verify from each model's config): TinyLlama-1.1B has 22 layers, 4 KV heads and head dimension 64, so FP16 costs `2 (K and V) x 22 x 4 x 64 x 2 bytes = 22,528 bytes`, about 22 KB per token. A 2,048-token request is about 46 MB. A system reserving the maximum length for every request wastes most of it when most outputs are short.

**Fragmentation problem.** Contiguous per-request allocation leaves unusable gaps as requests of different sizes come and go (external fragmentation) and reserved-but-unused tails (internal fragmentation).

**Utilization problem.** Static batching waits for every request in a batch to finish. If one request produces 500 tokens and the others 20, the finished slots idle for 480 steps.

**Kernel problem.** The decode step is memory-bound. Its speed depends on how well the kernel streams the cache from GPU memory, not on arithmetic.

**Learning gap.** Most student LLM projects call `model.generate()` and stop. They never touch the memory manager, the scheduler or the kernels, which is where inference performance is actually decided.

---

## 5. Audience, Use Cases & Honest Positioning

### 5.1 Audiences

| Audience | What they get |
|---|---|
| **You (learner, portfolio)** | A complete systems project with measurements and a written report. |
| **Students and educators** | A readable reference implementation of PagedAttention-style serving, with a CPU backend that runs on any laptop and a terminal visualizer of the block pool. |
| **Researchers** | A small, hackable engine for experimenting with block sizes, eviction/preemption policies, scheduling policies and cache quantization, with trustworthy benchmarking tooling. |
| **Small teams and companies self-hosting open-weight models** | An OpenAI-compatible server and Python library for supported model families, as a lightweight alternative or learning companion to larger engines. |
| **Contributors to larger projects** | Ideas, measurements and tests that can be upstreamed (see 5.3). |

### 5.2 Use Cases

1. Generate text from a supported open model with a Python call or one CLI command.
2. Serve a model locally behind an OpenAI-compatible HTTP API, with token streaming.
3. Compare memory efficiency of paged vs. contiguous caching on your own workload with `kernelite bench`.
4. Teach or learn how a KV cache and block table work using `kernelite demo` (live block map in the terminal, no GPU needed).
5. Test scheduling or allocation policies without a GPU using the CPU backend and the allocator simulator.
6. Use the kernel microbenchmarks to study how decode attention behaves on a particular GPU.

### 5.3 Honest Positioning

- **vLLM, TensorRT-LLM and SGLang already exist** and are much faster and more complete. Kernelite does not replace them. Its value is a clean, well-measured, hardware-agnostic implementation that people can read, run without a GPU, extend and use for small deployments.
- **About large hosted assistants (ChatGPT, Claude and similar):** those companies run their own proprietary serving stacks. Kernelite will not be used inside them, and the plan makes no such claim. What *is* realistic: companies running open-weight models on their own servers, and engineers evaluating ideas. Wider adoption would come only from real benchmark results, documentation and community use over time.
- **What can honestly be called novel:** the combination of a hardware-agnostic CPU/CUDA backend design, rigorous ablation-based benchmarking, and educational tooling in one small codebase. Individual algorithms (PagedAttention, continuous batching, flash-decoding) come from published work and will be credited in the README and report.
- **Optimistic outcomes, not promises:** PyPI package, a technical report, upstream contributions or discussion in open-source LLM serving communities, and a strong portfolio piece.

---

## 6. The Solution on One Page

```
Clients (CLI / Python API / REST, OpenAI-style, streaming)
        │  requests: prompt, sampling params, max_tokens
        ▼
 Engine core (C++20, backend-independent)
   ├─ Scheduler  (continuous batching, iteration-level)
   │     waiting queue → running set → finished
   │     admit when blocks are free, preempt when they run out
   └─ Block Manager  (paged KV allocator)
         free list · per-request block tables · refcounts
        │  per step: token ids, positions, block tables, slot mapping
        ▼
 Model Runner (Python + PyTorch tensors)
   embeddings → [norm → QKV → RoPE → write KV → attention → out-proj → MLP] x N → logits → sampling
        │
        ▼
 Backend interface (the seam)
   ├─ CPU reference backend  : plain C++ paged attention (correctness oracle, laptop demo)
   └─ CUDA backend           : reshape_and_cache, decode attention, prefill attention kernels
        │
        ▼
 Observability: metrics, benchmark harness, profiler hooks (Nsight)
```

1. **Accept** requests into a waiting queue.
2. **Schedule** each step: choose which requests run, reserve KV blocks, preempt if memory is exhausted.
3. **Run** one forward pass for the batch (prefill for new requests, decode for running ones).
4. **Write** new K/V into pages through the slot mapping.
5. **Attend** by reading K/V through each request's block table.
6. **Sample** next tokens, stream them out, release the blocks of finished requests.

---

## 7. System Architecture

### 7.1 Layers and Responsibilities

| Layer | Language | Responsibility | Knows about GPU? |
|---|---|---|---|
| API layer | Python (FastAPI) | HTTP, auth, streaming, validation | No |
| CLI | Python | `generate`, `serve`, `bench`, `demo`, `doctor`, `inspect-model` | No |
| Engine | Python orchestration plus C++ core | Request lifecycle, step loop | No |
| Scheduler | C++20 | Continuous batching, admission, preemption | No |
| Block Manager | C++20 | Paged KV allocation, refcounts, block tables | No |
| Model Runner | Python + PyTorch | Model forward pass using weights and `ModelSpec` | Through tensors |
| Backend ops | C++ (CPU) and CUDA C++ | Attention, KV writes, custom kernels | CUDA only |
| Benchmark harness | Python | Workloads, metrics, result files | No |

### 7.2 Why This Split

- With about 40 hours, writing a full tensor library and model loader in C++ is not feasible and would add no learning value on the topics that matter (memory, kernels, scheduling). PyTorch supplies tensors, weight loading and cuBLAS matrix multiplication. Kernelite supplies everything that differentiates an inference engine.
- The scheduler and block manager are C++ with Python bindings (pybind11), so they are fast, testable on their own with GoogleTest, and independent of PyTorch.
- Custom kernels use a raw-pointer interface: Python passes tensor memory addresses and the CUDA stream to the compiled module, so the extension does not link against PyTorch (rationale in Section 19.1).
- Python overhead per step is measurable and is reported honestly. CUDA Graphs are a Tier 3 optimization.

### 7.3 The Backend Interface

Every backend implements the same small set of operations:

| Operation | Purpose |
|---|---|
| `reshape_and_cache(key, value, key_cache, value_cache, slot_mapping)` | Write this step's new K/V vectors into the right page slots. |
| `paged_attention_decode(out, query, key_cache, value_cache, block_tables, context_lens, scale, ...)` | One query token per request attends over its cached context through the block table. |
| `attention_prefill(out, q, k, v, seq_lens, ...)` | Causal attention over new prompt tokens (tiled, compute-bound). |
| `copy_blocks(src_to_dst)` | Copy-on-write for shared blocks (Tier 3). |
| `swap_blocks(src, dst, direction)` | Move blocks GPU to pinned host memory and back (Tier 3). |

The CPU backend is the **oracle**: simple, obviously correct, slow. The CUDA kernels must match it within tolerance on randomized tests. A future ROCm/HIP or Metal backend only needs to implement this list.

### 7.4 KV Cache Memory Layout (v1 decision)

Per layer, two tensors (K and V), each shaped:

```
[num_blocks, block_size, num_kv_heads, head_dim]     dtype: FP16 (INT8 in Tier 3)
```

- `block_size` default 16 tokens; configurable (sweep 8/16/32/64 in the benchmarks).
- Physical block id `b` and offset `o` give slot `b * block_size + o`.
- The simple layout is chosen on purpose: easier to reason about and test. Production engines use specialized layouts to enable wider vector loads; trying such a layout is a Tier 3 experiment, benchmarked against the simple one.
- Block-pool size is computed at startup from free GPU memory: `num_blocks = floor((free_memory x utilization - activation_reserve) / bytes_per_block)`, where `bytes_per_block = 2 x num_layers x block_size x num_kv_heads x head_dim x dtype_bytes`.

### 7.5 Data Flow for One Engine Step

1. Scheduler returns a **step plan**: the list of requests to run, which are prefill and which are decode, and their block tables.
2. Python builds step tensors: token ids, positions, `slot_mapping`, `block_tables` (padded int32), `context_lens`.
3. Model runner executes layers. In each layer: norm, QKV projection (cuBLAS), RoPE, `reshape_and_cache`, attention (prefill or decode kernel), output projection, MLP.
4. Final norm, logits (last token per request), sampling.
5. Engine appends tokens, checks stop conditions (EOS, max tokens, stop strings), tells the Block Manager to free finished requests.

---

## 8. Supported Models ("Any Transformer": What That Honestly Means)

### 8.1 Your Question Answered

Kernelite is **not built for one model**. It is built for a *family of architectures* that are described by numbers in a configuration file: number of layers, heads, head size and so on. Any model that fits the family runs without engine changes. The model you test with (for example GPT-2 or TinyLlama) is only an example used for testing and benchmarking.

**"Any transformer at any parameters" cannot be literally true for any software.** Transformer architectures differ structurally, and each structural feature needs code. The honest claim is: **any decoder-only transformer whose structure is covered by `ModelSpec`, at any size, head count, head dimension (from a supported list), layer count and precision.** Unsupported structures are rejected with a clear error message listing what is missing. Adding a new family means writing a small adapter (target: about 100 lines).

### 8.2 `ModelSpec` (derived from the model's own config)

| Field | Meaning | Notes |
|---|---|---|
| `num_layers` | Transformer blocks | any |
| `hidden_size` | Model width | any |
| `num_heads` | Query heads | any |
| `num_kv_heads` | Key/value heads | equals `num_heads` for standard multi-head attention; smaller for grouped-query (GQA); 1 for multi-query |
| `head_dim` | Per-head size | kernels specialized for 64, 80, 96, 128; others use a slower generic path (Tier 2) |
| `intermediate_size` | MLP width | any |
| `vocab_size` | Vocabulary | any |
| `norm_type` | LayerNorm or RMSNorm | both |
| `activation` | GELU, SiLU-gated (SwiGLU) | both |
| `position_type` | learned absolute, or RoPE | both |
| `rope_theta`, `rope_scaling` | RoPE parameters | base RoPE in Tier 2; Llama-3-style scaling in Tier 2; others rejected |
| `qkv_bias` | Bias on attention projections | supported |
| `tie_embeddings` | Share input/output embedding | supported |
| `max_position` | Context limit | enforced by the engine |

### 8.3 Support Matrix

| Family | Examples to test (verify the exact config of each) | Tier |
|---|---|---|
| GPT-2 style (learned positions, LayerNorm, GELU, multi-head) | `gpt2`, `gpt2-medium` | Tier 1 (first end-to-end model, simplest) |
| Llama style (RoPE, RMSNorm, SwiGLU, GQA) | TinyLlama-1.1B, SmolLM-family, Llama-3.2-1B (gated: needs an account and license acceptance) | Tier 2 |
| Qwen2 style (Llama-like with QKV bias, tied embeddings) | Qwen2.5-0.5B and 1.5B | Tier 2 |
| Mistral style (Llama-like, sliding window) | Mistral-7B (needs more memory than a laptop-class GPU) | Tier 3 (sliding window needs kernel changes) |
| Out of scope in v1.0 | Encoder-decoder (T5), mixture-of-experts (Mixtral), multi-head latent attention (DeepSeek), state-space (Mamba), multimodal | Rejected with a clear error |

Prefer ungated models for development (GPT-2, TinyLlama, Qwen, SmolLM) so no accounts or tokens are required to reproduce your results.

### 8.4 Model Size and Hardware Reality

Weight memory is roughly `parameters x bytes per parameter` (FP16 = 2 bytes). A 1.1B model needs about 2.2 GB, a 7B model about 14 GB. On a 6 GB GPU, 1B-class models fit with room for cache. 7B-class models need a larger GPU or quantized weights (weight quantization is out of v1.0). The engine itself is size-independent. What changes with hardware is which models you can *demonstrate*. A free cloud GPU with about 15-16 GB can demonstrate 7B FP16 only in a tight fit and is not a plan-critical goal.

---

## 9. Complete Feature List by Tier

Build order: Tier 1 must finish first. Tier 2 follows. Tier 3 is stretch (some parts fall after 1 January 2027). The scope is deliberately larger than what 40 hours can finish. The cut list in Section 20.4 says what drops first.

### Tier 1: Core (must ship)

| ID | Feature | Done when |
|---|---|---|
| T1-01 | Block Manager in C++20: free list, per-request block tables, allocate/free/can-allocate, append-slot | Property-based tests pass, sanitizers clean |
| T1-02 | CPU reference paged attention (decode) | Matches a naive PyTorch attention on random data within tolerance |
| T1-03 | `reshape_and_cache` op (CPU and CUDA) | Round-trip test: written K/V read back correctly through the block table |
| T1-04 | CUDA decode attention kernel v1 (correct, simple) then optimized versions v2 to v4 | Each version matches the CPU oracle; microbenchmark table recorded |
| T1-05 | CUDA prefill attention (tiled shared-memory causal kernel) | Matches the CPU oracle |
| T1-06 | Model runner for GPT-2-style models, greedy decoding | Output tokens identical to HuggingFace greedy on test prompts (FP32), documented tolerance in FP16 |
| T1-07 | Continuous-batching scheduler with admission and stop conditions | Step-level tests with scripted arrivals; no request starves in test scenarios |
| T1-08 | Preemption by recomputation when blocks run out | Test with a deliberately tiny pool completes all requests with correct output |
| T1-09 | Terminal block-map demo (`kernelite demo`) | Shows live allocate/free/fragmentation on CPU, no GPU needed |
| T1-10 | Benchmark harness v1: throughput, latency percentiles, memory use, with environment capture | One result JSON per run, reproducible command |
| T1-11 | Baselines v1: HuggingFace generate (concatenating cache), contiguous-preallocation mode inside Kernelite (paging off) | Comparison table produced |
| T1-12 | CI on CPU: build, unit tests, sanitizers, Python tests | Green on every push |

### Tier 2: Real-World Usable

| ID | Feature |
|---|---|
| T2-01 | Llama-family and Qwen2-family adapters (RoPE, RMSNorm, SwiGLU, GQA, QKV bias, tied embeddings) |
| T2-02 | GQA-aware decode kernel (a block of threads serves all query heads sharing one KV head, loading each K/V once) |
| T2-03 | Split-KV ("flash-decoding" style) kernel for long contexts, with online-softmax merge |
| T2-04 | Sampling: temperature, top-k, top-p, repetition penalty, seeds, stop strings, `n` samples |
| T2-05 | Python API (`Engine`, `SamplingParams`, `generate`, async streaming) |
| T2-06 | CLI: `generate`, `serve`, `bench`, `demo`, `doctor`, `inspect-model` |
| T2-07 | OpenAI-compatible REST server (`/v1/completions`, `/v1/chat/completions`, `/v1/models`, `/health`, SSE streaming) |
| T2-08 | Metrics endpoint (Prometheus text format): queue depth, running requests, block usage, tokens/s, latency histograms |
| T2-09 | Baseline: vLLM on the same model and hardware, where it can run |
| T2-10 | Ablation suite: paging on/off, continuous vs. static batching, block size sweep, kernel versions |
| T2-11 | Packaging: `pip install kernelite` (CPU wheel), source build for CUDA, Docker image |
| T2-12 | Documentation site (Markdown in repo), README with honest results and limits |
| T2-13 | Technical report draft v1 |

### Tier 3: Stretch / Post-v1.0

| ID | Feature |
|---|---|
| T3-01 | Prefix caching: share blocks for common prompt prefixes (hash-based, with refcounts and copy-on-write) |
| T3-02 | INT8 KV cache (per-block or per-head scales), accuracy and speed measured |
| T3-03 | Chunked prefill (split long prompts across steps so decode requests are not stalled) |
| T3-04 | Swap-based preemption through pinned host memory, with transfer profiling in Nsight Systems |
| T3-05 | Triton decode-attention kernel as a comparison against hand-written CUDA |
| T3-06 | CUDA Graphs for the decode step to cut launch overhead |
| T3-07 | Scheduling policy comparison (FCFS vs. shortest-first vs. priority) with fairness metrics |
| T3-08 | Alternative KV layouts for wider vector loads |
| T3-09 | Sliding-window attention (Mistral family) |
| T3-10 | Prebuilt CUDA wheels for selected PyTorch/CUDA combinations |
| T3-11 | API hardening: API keys, rate limits, request-size limits, request cancellation |
| T3-12 | Backend experiment (HIP/ROCm or similar) behind the backend interface |
| T3-13 | Technical report final version, optional arXiv-style submission |

---

## 10. Detailed Design

### 10.1 Block Manager (Paged KV Allocator)

**State**
- `total_blocks`, `block_size`.
- Free list: a stack of free block ids (O(1) allocate and free).
- `refcount[block_id]` (array, needed for sharing in Tier 3, used as 0/1 in Tier 1).
- Per request: a block table, `vector<int32>`, plus `num_tokens`.

**Operations**
| Operation | Behavior |
|---|---|
| `can_allocate(num_tokens)` | True if `ceil(num_tokens / block_size)` blocks are free after reserving a small **watermark** (to avoid thrashing right at the limit). |
| `allocate(request, num_tokens)` | Take blocks from the free list, fill the block table. |
| `can_append_slot(request)` | True if the last block has room, or a free block exists. |
| `append_slot(request)` | Grow by one token. If the last block is full, take a new block. Returns the slot index `block_id * block_size + offset` used by `reshape_and_cache`. |
| `free(request)` | Decrement refcounts, return blocks to the free list at zero. |
| `fork(parent, child)` (Tier 3) | Share all blocks, increment refcounts. Writes to a shared block trigger copy-on-write. |
| `stats()` | Used blocks, free blocks, internal waste (token slots reserved but unused). |

**Invariants (each has a test)**
- I1: every block is either on the free list or allocated, never both, never neither.
- I2: free blocks have refcount 0, allocated blocks at least 1.
- I3: refcounts equal the number of block-table references across all requests.
- I4: block table length equals `ceil(num_tokens / block_size)` for every request.
- I5: `free + used = total` at all times.

**Fragmentation arithmetic**
- Internal waste per request is the unused tail of its last block: between 0 and `block_size - 1` token slots, averaging about `block_size / 2`.
- Contiguous pre-allocation waste per request is `max_len - actual_len` slots. That difference is the number the benchmark measures.
- External fragmentation is zero by construction, because any free block can serve any request.
- Trade-off of block size: small blocks waste less per request but make block tables longer and kernel reads more scattered. Large blocks do the reverse. The block-size sweep (Section 16.6) measures where this crosses on your hardware.

### 10.2 CPU Reference Backend

- Plain C++20, single-threaded first (optional multi-threading later), FP32 internally.
- `paged_attention_decode` implemented as the textbook loop: for each request and head, gather K via block table, compute scores, stable softmax (subtract max), weighted sum of V.
- Its job is to be **obviously correct**. Optimization is not a goal.
- It makes the engine runnable on the Ryzen laptop (slow but real), so scheduler, allocator, demo and tests never need a GPU.

### 10.3 CUDA Decode Attention Kernel: Staged Plan

Notation: one decode step, one query token per request. `ctx` is the cached length. Scores use FP32 accumulation, FP32 softmax, FP16 storage. Scale is `1 / sqrt(head_dim)`.

| Version | Idea | What you learn | Expected effect |
|---|---|---|---|
| **v1 Naive** | One thread block per (request, query head). Thread `i` handles token `i`, looping over `head_dim`. Two passes: scores, then softmax and V sum. | Grid/block/thread model, block-table lookup, correctness | Correct but slow: neighboring threads read rows far apart (uncoalesced). |
| **v2 Coalesced** | A group of threads cooperates on one token so neighbors read neighboring addresses. Partial dot products combined with **warp shuffles** (`__shfl_xor_sync`). | Memory coalescing, warp-level reductions | Large jump in bandwidth. |
| **v3 Vectorized** | Each thread loads 16 bytes (8 FP16 values) per instruction. Query vector cached in registers or shared memory. | Vector loads, alignment, register pressure | Better bandwidth, fewer instructions. |
| **v4 Online softmax** | Single pass over the cache with running max and running sum (no stored score array). Warps merge partial results through shared memory. | Numerically stable streaming softmax; removes the context-length limit imposed by storing scores | Supports long context; fewer passes over data. |
| **v5 Split-KV** (Tier 2) | Split long contexts across several thread blocks, each producing a partial result with its max and sum, then a small merge kernel combines them. | Parallelism for few-request, long-context cases | Fixes under-utilization when batch size is small. |
| **v6 GQA-grouped** (Tier 2) | One block serves all query heads sharing a KV head, loading each K/V element once. | Cache reuse, grouped-query attention | Reduces DRAM traffic by up to the group size. |

**Role of shared memory.** In decode with one query token, K and V rows are read once and not reused, so the classic matrix-tiling payoff is small. Shared memory is used for: staging the query vector, merging partial softmax results across warps, and (in v6) sharing loaded K/V among the query heads of a group. The honest write-up says exactly this.

**Prefill attention (tiled).** Many query tokens attend to many key tokens, which is GEMM-like and compute-bound, so a tiled shared-memory kernel *is* the right tool: load a tile of Q and a tile of K into shared memory, compute partial scores with register tiling, apply the causal mask, accumulate softmax online, multiply by V tiles. v1.0 uses a straightforward tiled kernel, not a full FlashAttention reimplementation. If it becomes a bottleneck, PyTorch's built-in attention can serve as the prefill path and a fallback, and the report states which was used.

**Other kernels needed** (small ones, partly delegated to PyTorch ops in Tier 1): `reshape_and_cache`, RMSNorm/LayerNorm, RoPE, SiLU-multiply, embedding gather, sampling helpers. Custom versions are optional optimizations; PyTorch's operators are the default.

**Template parameters:** `head_dim` in {64, 80, 96, 128} and dtype (FP16 first; BF16 where hardware supports it). Unsupported head sizes raise a clear error or use a generic slower path (Tier 2).

**Correctness checks for every kernel version**
- Random tests across context lengths (1, 2, block_size-1, block_size, block_size+1, large), batch sizes, head counts, GQA ratios, and non-contiguous shuffled block tables.
- Compare to the CPU oracle with tolerances recorded per dtype.
- `compute-sanitizer` (memcheck and racecheck) on a GPU session before each release.

### 10.4 Scheduler (Continuous Batching)

**State:** `waiting` queue (arrival order), `running` list, `finished` list. Limits: `max_num_seqs`, `max_num_batched_tokens`, `max_model_len`.

**Per-step algorithm (Tier 1)**
```
step():
  # A. Make room for the decode step of running requests
  for req in running (oldest first):
      while not blocks.can_append_slot(req):
          victim = newest running request
          preempt(victim)            # free its blocks, push to FRONT of waiting
          if victim is req: break
  # B. Admit new requests while memory and limits allow
  while waiting and fits(waiting.front):      # blocks.can_allocate(prompt_len) and limits
      admit(waiting.pop_front())              # allocate blocks, mark as prefill
  # C. Plan
  if any admitted this step: plan = prefill step for the admitted requests
  else:                      plan = decode step for all running requests
  return plan
```
- **Iteration-level** means this runs before every forward pass, so batch membership changes every token.
- **Preemption by recomputation:** a preempted request frees all its blocks. When readmitted, its prompt is the original prompt plus tokens generated so far, so greedy output is unchanged. Swapping blocks to host memory is Tier 3.
- **Fairness note:** newest-first preemption protects older requests from starvation. A starvation test is part of the suite.
- **Prefill and decode are separate steps in Tier 1** (simple and correct). Chunked prefill, which mixes them, is Tier 3.
- **Stop conditions:** EOS token, `max_tokens`, `max_model_len`, stop strings.

**Static batching baseline.** Kernelite includes a static-batching mode (fixed batch, runs until all finish) so the continuous-vs-static comparison happens inside the same engine with everything else equal.

### 10.5 Model Runner

- Own small PyTorch implementations per family (GPT-2 style, Llama style, Qwen2 style), each around 100-150 lines, so the KV write and attention call are under Kernelite's control.
- Weights loaded from `safetensors` files (no pickle loading), tokenizer and config via HuggingFace libraries. The HuggingFace model class is used **only as the correctness reference**, never inside the engine.
- Layer step: norm, QKV projection, (RoPE), `reshape_and_cache`, attention op, output projection, residual, norm, MLP, residual.
- Known detail: GPT-2 stores some weights in a transposed convention compared to standard linear layers. A weight-mapping test per family catches this.
- Batch input is **packed**: all tokens of all requests concatenated, with sequence boundaries as metadata, so prefill and decode share one code path.
- Precision: FP16 weights and cache by default; FP32 mode for correctness tests; BF16 optional where the GPU supports it.

### 10.6 Sampling

Greedy, temperature, top-k, top-p, repetition penalty, per-request seeds, `n` samples per prompt. Seeds make runs reproducible on the same hardware. Reproducibility across different GPUs or batch compositions is **not** guaranteed (Section 13).

### 10.7 Observability

Counters and histograms: queue length, running requests, block pool usage, internal waste, tokens/s, time-to-first-token, inter-token latency, preemptions. Exposed as Prometheus text and written into benchmark result files. NVTX ranges mark step phases (schedule, prefill, decode, sample) so Nsight Systems timelines are readable.

---

## 11. Interfaces & Data Formats

### 11.1 Python API (Tier 2)

```python
from kernelite import Engine, SamplingParams

engine = Engine(model="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
                device="cuda",            # or "cpu"
                dtype="float16",
                block_size=16,
                gpu_memory_utilization=0.85)

outs = engine.generate(["Explain paging in one sentence."],
                       SamplingParams(temperature=0.7, top_p=0.9, max_tokens=64))
print(outs[0].text)

# async streaming
async for chunk in engine.stream("Hello", SamplingParams(max_tokens=32)):
    print(chunk.text, end="")
```

### 11.2 CLI

| Command | Purpose |
|---|---|
| `kernelite doctor` | Checks Python, PyTorch, CUDA availability, GPU model and memory, compiler, extension build status. First thing to run in any environment. |
| `kernelite inspect-model <name>` | Reads the config, prints the `ModelSpec`, per-token KV bytes, weight memory, and whether the architecture is supported. |
| `kernelite generate --model M --prompt "..."` | One-shot generation. |
| `kernelite serve --model M --port 8000` | OpenAI-compatible server. |
| `kernelite bench --suite NAME --out results/` | Runs a benchmark suite and writes result JSON with environment metadata. |
| `kernelite demo` | Live terminal block map: requests arrive, grow, finish, and get preempted. Works on CPU, no model required (uses a synthetic workload). |
| `kernelite sim-alloc` | Allocator simulator: replays a workload against contiguous vs. paged allocation and prints waste and fragmentation numbers. |

### 11.3 REST API (Tier 2)

OpenAI-compatible subset: `POST /v1/completions`, `POST /v1/chat/completions` (with `stream: true` using server-sent events), `GET /v1/models`, `GET /health`, `GET /metrics`. Unsupported parameters return clear errors instead of being silently ignored. Defaults: bind to `127.0.0.1`; API key optional via flag (Tier 3 hardening).

### 11.4 Config

`EngineConfig` is a dataclass. Values come from CLI flags, environment variables or an optional TOML file (read with the standard library). Key fields: `model`, `device`, `dtype`, `block_size`, `gpu_memory_utilization`, `max_num_seqs`, `max_num_batched_tokens`, `max_model_len`, `scheduling_mode` (`continuous` or `static`), `paging` (`on` or `off`), `kernel_version` (for ablations).

### 11.5 Benchmark Result File (JSON)

Every result file contains: git commit, timestamp, model, dtype, config, workload description and seed, hardware (GPU name, memory, driver, CUDA version, PyTorch version, CPU), metrics (throughput, latency percentiles, memory stats), and per-request raw latencies. Files are never edited by hand and are the only source for any published number.

---

## 12. Requirements & Traceability

Every requirement maps to at least one test. The matrix is kept in `docs/traceability.md` and checked in CI so a requirement without a test fails the build.

| ID | Requirement | Verified by |
|---|---|---|
| R-01 | Block Manager shall never hand out the same block to two requests (without sharing enabled). | `test_block_manager_property` (I1, I3) |
| R-02 | `free + used = total` shall hold after every operation. | `test_block_manager_property` (I5) |
| R-03 | Appending a token shall allocate a new block only when the last block is full. | `test_append_slot_boundaries` |
| R-04 | Freed blocks shall be reusable immediately. | `test_reuse_after_free` |
| R-05 | CPU paged attention shall equal naive PyTorch attention within tolerance. | `test_cpu_attention_vs_torch` |
| R-06 | Each CUDA decode kernel version shall equal the CPU oracle within tolerance across the test matrix (lengths, GQA ratios, shuffled block tables). | `test_cuda_decode_vs_oracle` (GPU session) |
| R-07 | `reshape_and_cache` followed by a read through the block table shall return the written values. | `test_cache_roundtrip` |
| R-08 | FP32 greedy output for supported test models shall match HuggingFace for N tokens. | `test_greedy_matches_hf_fp32` |
| R-09 | FP16 logits shall stay within documented error bounds of the FP32 reference. | `test_fp16_logit_error` |
| R-10 | Scheduler shall not exceed `max_num_seqs` or `max_num_batched_tokens`. | `test_scheduler_limits` |
| R-11 | No request shall wait indefinitely in the test scenarios (no starvation). | `test_scheduler_starvation` |
| R-12 | When blocks run out, preemption shall let all requests finish with unchanged greedy output. | `test_preempt_recompute_equivalence` |
| R-13 | Engine shall never write outside its allocated KV pool. | `compute-sanitizer` run plus bounds tests |
| R-14 | Unsupported architectures shall be rejected with a message naming the unsupported feature. | `test_unsupported_model_error` |
| R-15 | Out-of-memory at startup shall produce a clear error stating required and available memory. | `test_oom_message` |
| R-16 | REST server shall stream tokens and conform to the supported OpenAI subset. | `test_api_contract` |
| R-17 | Benchmark files shall contain all required metadata fields. | `test_bench_schema` |
| R-18 | CPU-only install shall pass all non-GPU tests on a machine without CUDA. | CI job on CPU runner |
| R-19 | Every published performance number shall trace to a stored result file. | Release checklist and `scripts/check_claims` |

---

## 13. Correctness Analysis & Honest Limits

**Numerical behavior**
- FP16 storage with FP32 accumulation and softmax is the default. Different summation orders give slightly different results, so GPU and CPU outputs agree within tolerance, not bit-for-bit.
- Greedy decoding can diverge from the reference after a near-tie between two tokens even when logits are within tolerance. Tests therefore use (a) exact token match in FP32 and (b) logit-error bounds plus "first divergence position" statistics in FP16. The tolerances are chosen from measurements and recorded, not guessed.
- Results can depend on batch composition (different kernels and reduction orders at different batch sizes). Kernelite does **not** promise batch-invariant outputs. Stating this openly is part of the design.

**Memory safety**
- All GPU memory is allocated once at startup. Kernel indexing is bounds-tested and run under `compute-sanitizer`.
- A `CUDA_CHECK` macro wraps every runtime call. Errors surface in Python as exceptions with file and line.

**Honest limits (these go into the README)**
- Performance is below production engines. This is a learning and research engine.
- v1.0 supports a defined set of decoder-only families. It is not universal.
- Single GPU only. No multi-GPU, no quantized weights.
- GPU results measured on specific hardware do not transfer to other GPUs. Report the hardware every time.
- Cloud GPU results are noisy: shared hosts, variable clocks, possible throttling. Repeat runs and report spread.
- Security: the server is meant for trusted networks until Tier 3 hardening. Weights are loaded from `safetensors` only; custom model code from the internet is never executed.
- Free cloud notebooks can disallow or throttle profilers. Counter-based claims are made only where they could be measured.

---

## 14. Coding Standard

**C++ / CUDA**
- C++20, compiled with `-Wall -Wextra -Wpedantic -Werror`. `clang-format` and `clang-tidy` enforced in CI.
- RAII for every resource (device memory, streams, events). No raw `new`/`delete` or unowned `cudaMalloc` outside the pool wrapper.
- Every CUDA runtime call goes through `CUDA_CHECK(...)`. Every kernel launch is followed by a launch-error check (and a device sync in debug builds).
- Kernels are plain functions with a **raw-pointer interface** (pointers, shapes, dtype, stream). They do not include PyTorch headers (see 19.1 for why).
- Block Manager and Scheduler contain no CUDA code and no PyTorch code, and are deterministic given the same inputs (no hidden randomness, no wall-clock reads inside decisions).
- Each kernel has a header comment: purpose, grid/block layout, memory access pattern, assumptions (alignment, head_dim), and the bytes-moved formula used for bandwidth numbers.

**Python**
- Python 3.10+, type hints throughout, `ruff` (lint and format), `mypy` on the package, `pytest`.
- The Python wrapper validates tensor devices, dtypes, shapes, contiguity and alignment before passing raw pointers to C++. Bad inputs raise exceptions, never crash.

**General**
- One topic per commit, Conventional Commit messages, small pull requests (even solo), pre-commit hooks.
- No benchmark number is typed by hand into docs. Docs are generated from result files, or link to them.

---

## 15. Testing Strategy

| Layer | What | Tools | Runs where |
|---|---|---|---|
| Unit (C++) | Block Manager, Scheduler, config parsing | GoogleTest, seeded randomized tests | CI (CPU), laptop |
| Property tests | Random sequences of allocate/append/free/fork checked against invariants I1 to I5 | Seeded random C++ tests; Hypothesis in Python | CI, laptop |
| Fuzzing (Tier 2) | Operation sequences into the Block Manager, malformed config/API input | libFuzzer with ASan/UBSan | Laptop (WSL2) |
| Sanitizers | AddressSanitizer, UndefinedBehaviorSanitizer on CPU code | Compiler flags | CI |
| Kernel correctness | Every CUDA kernel vs. the CPU oracle over the randomized matrix (Section 10.3) | pytest marker `gpu` | GPU sessions |
| GPU memory checking | Out-of-bounds and race detection | `compute-sanitizer` memcheck, racecheck | GPU sessions, before releases |
| Differential model tests | Logits and greedy tokens vs. HuggingFace for each supported family | pytest (CPU for tiny models in CI, GPU for larger) | CI plus GPU sessions |
| Scheduler scenario tests | Scripted arrivals with a mock backend (no model needed): limits, starvation, preemption equivalence | GoogleTest or pytest with a fake backend | CI |
| API contract | Schema and streaming behavior of the REST server | pytest with HTTP test client | CI (CPU backend, tiny model) |
| Golden benchmark schema | Result files contain all required fields | pytest | CI |
| End-to-end smoke | `kernelite generate` on a tiny model | shell script | CI and sessions |
| Coverage | Line coverage report for C++ and Python | gcov/llvm-cov, coverage.py | CI (reported, with a target set after the first measurement, not guessed) |

**Key design for testability:** because the scheduler talks only to a backend interface, a **fake backend** (returns scripted tokens, no real model) lets you test continuous batching, preemption and starvation in milliseconds on any laptop.

**GPU test discipline.** GPU tests cannot run in free CI. They run in GPU sessions via one script (`scripts/gpu_session.sh`), and the result log is saved into `benchmarks/sessions/` with the environment recorded. A release requires a GPU-session log from the same commit.

---

## 16. Benchmarking Plan

### 16.1 Principles

- Same model, same weights, same dtype, same prompts, same stopping rule, same hardware for every system compared.
- Warm up before timing. Use CUDA events (or synchronize) so asynchronous GPU work is actually measured.
- Repeat: at least 5 runs for microbenchmarks and at least 3 for end-to-end. Report the **median and the min-max range**.
- Laptop GPUs throttle with heat, and cloud GPUs are shared. Record GPU clocks and temperature during runs (`nvidia-smi` sampling) and flag runs that throttled.
- Use **open-loop** load for latency tests: request arrival times are drawn in advance (Poisson process, seeded) and do not slow down when the system slows down. Closed-loop tests alone hide queueing delays (the coordinated-omission problem).
- Report what the system is bad at, too.

### 16.2 Metrics

| Metric | Meaning |
|---|---|
| Output tokens/s | Generated tokens per second across all requests |
| TTFT | Time to first token |
| TPOT / ITL | Time per output token / inter-token latency |
| End-to-end latency p50, p95, p99 | Per request |
| Peak GPU memory | Allocated by the engine |
| Max concurrent requests at a fixed memory budget | Memory-efficiency headline number |
| Reserved vs. used token slots | Internal waste percentage |
| Preemption count | Cost of running near memory limits |
| Kernel time and achieved bandwidth | Microbenchmarks |

### 16.3 Workloads

All synthetic and seeded, so no dataset license questions arise: (W1) fixed short prompts and outputs, (W2) mixed lengths from a log-normal distribution, (W3) heavy tail (a few very long requests among many short), (W4) long-context, few requests. A public prompt dataset may be added later only after checking its license and availability.

### 16.4 Systems Compared

| ID | System | Purpose |
|---|---|---|
| B1 | HuggingFace `generate` with padded static batches (cache grows by concatenation) | The "naive concatenation" baseline from the original idea |
| B2 | Kernelite, paging **off** (contiguous pre-allocation of `max_len` per request) | Isolates the paging effect inside one engine |
| B3 | Kernelite, static batching, paging on | Isolates the continuous-batching effect |
| B4 | Kernelite, full (paging on, continuous batching) | The system under test |
| B5 | vLLM, same model and hardware, pinned version and recorded settings | Reference production engine (requires Linux or WSL2 and enough GPU memory; may not run on every setup) |

Expect B5 to be faster than B4 in most settings. The report states that plainly. The goal is to show where Kernelite's design wins relative to B1 to B3 and how close it gets to B5, with explanations.

### 16.5 Roofline and Bandwidth Methodology

- Decode attention does about one floating-point operation per byte read, so it is **memory-bound**. The right metric is achieved memory bandwidth.
- **Bytes moved (useful bytes):** `2 x ctx x num_kv_heads x head_dim x dtype_bytes` per request per layer (K and V each read once). With GQA, counting only unique bytes means a kernel that re-reads K/V for each query head looks worse, which is correct.
- **Achieved bandwidth:** `useful_bytes / kernel_time`.
- **Reference peaks (two, both reported):**
  1. *Datasheet peak* from the GPU's published specification (look it up for the exact GPU and record the source).
  2. *Measured achievable peak* from a `bandwidth_probe` kernel (large streaming read or device-to-device copy) run on the same GPU in the same session. Realistic kernels cannot exceed the measured peak, so "% of measured peak" is the fairer number.
- The original ">70%" is a **target** against the measured peak, for large contexts. Small contexts are dominated by launch overhead and will not reach it. The report shows the curve across context lengths, not one cherry-picked point.
- **Tools:** Nsight Systems (timeline: gaps, launches, transfers, NVTX phases) works for the whole engine. Nsight Compute (kernel counters: DRAM throughput, occupancy, warp stalls) needs access to GPU performance counters. On Windows laptops this must be enabled in NVIDIA settings, and on free cloud notebooks it is often unavailable. Where counters cannot be collected, bandwidth comes from CUDA-event timing plus the formula above, and the report says which method was used for each number.

### 16.6 Ablation Studies

| Study | Variable | Fixed |
|---|---|---|
| A1 Kernel versions v1 to v6 | Kernel | Model shapes, context, batch |
| A2 Block size | 8, 16, 32, 64 | Workload W2 |
| A3 Paging on vs. off | Allocation mode | Everything else |
| A4 Continuous vs. static | Scheduling mode | Everything else |
| A5 Memory budget | Pool size | Workload W3, count preemptions |
| A6 Context length curve | 128 to 8192+ (as memory allows) | Kernel v4/v6 |
| A7 (Tier 3) INT8 vs. FP16 cache | KV dtype | Accuracy and speed |
| A8 (Tier 3) Prefix caching | On/off | Workload with shared prefixes |

### 16.7 Targets (to be verified, never to be claimed before measured)

| Target | Origin | Honest status |
|---|---|---|
| About 2x or more higher max concurrency than contiguous pre-allocation at fixed memory | Original "2.4x" idea | Unknown until A3 is run |
| Kernel at 70% or more of measured bandwidth for large contexts | Original ">70%" idea | Unknown until A1/A6 are run |
| Output matches HuggingFace in FP32 for supported test models | Requirement R-08 | Pass/fail |

---

## 17. Developer Manual

### 17.1 Repo Layout

```
kernelite/
├─ README.md                 honest overview, quickstart, results, limits
├─ LICENSE                   Apache-2.0
├─ CHANGELOG.md  CONTRIBUTING.md  SECURITY.md  CITATION.cff
├─ CMakeLists.txt  pyproject.toml
├─ core/                     C++20, no CUDA, no PyTorch
│  ├─ include/kernelite/     block_manager.h  scheduler.h  request.h  config.h
│  ├─ src/
│  └─ tests/                 GoogleTest
├─ backends/
│  ├─ cpu/                   reference paged attention, reshape_and_cache (oracle)
│  └─ cuda/                  .cu kernels with raw-pointer API, bandwidth_probe
├─ bindings/                 pybind11 module: kernelite._C
├─ python/kernelite/
│  ├─ engine.py  sampling.py  config.py  spec.py
│  ├─ models/                gpt2.py  llama.py  qwen2.py  (adapters)
│  ├─ server/                openai-compatible API
│  ├─ bench/                 workloads, runner, report generation
│  └─ cli.py
├─ tests/                    pytest (cpu and gpu markers)
├─ benchmarks/
│  ├─ results/               result JSON files (source of all published numbers)
│  └─ sessions/              GPU-session logs
├─ scripts/                  gpu_session.sh  check_claims.py  make_report.py
├─ docs/                     design.md  traceability.md  kernels.md  tutorials/
├─ docker/                   Dockerfile.cpu  Dockerfile.cuda
└─ .github/workflows/        ci.yml  release.yml
```

### 17.2 Daily Workflow (on the laptop without a GPU)

1. Write or change C++ in `core/` or `backends/cpu/`. Build, run `ctest`, run sanitizers.
2. Write Python model-runner or API changes. Run `pytest -m "not gpu"`.
3. For CUDA code: write the kernel, compile-check it with `nvcc` (compiles without a GPU), and write the correctness test and microbenchmark so it is ready to run at the next GPU session.
4. At a GPU session (friend's laptop, Colab or Kaggle): run `scripts/gpu_session.sh`. It runs `doctor`, builds, runs GPU tests, runs the chosen benchmark suite, and bundles results. Commit the results from the session.

### 17.3 GPU Session Checklist

- [ ] `kernelite doctor` output saved
- [ ] Clean build on this machine's GPU architecture
- [ ] `pytest -m gpu` passes, log saved
- [ ] `compute-sanitizer` run on the kernel tests (before releases)
- [ ] `bandwidth_probe` run first, result saved
- [ ] Benchmark suite run with at least the planned repeats
- [ ] GPU clocks and temperatures sampled; throttled runs flagged
- [ ] Everything committed with the machine name in the session log

---

## 18. Environment Setup

### 18.1 Your Laptop (Ryzen 5 5500U, 16 GB RAM, integrated Radeon, no NVIDIA GPU)

- **What it can do:** all C++ development, all CPU-backend work, allocator and scheduler tests, the terminal demo, the CPU-backend model runs on small models (slow but real), CUDA code compile-checking, documentation.
- **What it cannot do:** run CUDA kernels. The integrated Radeon GPU does not run CUDA, and ROCm support for this class of integrated GPU should not be relied on. An AMD backend is not part of v1.0.
- **Recommended setup: Linux through WSL2** (Windows 10 version 2004 or later, or Windows 11), Ubuntu LTS, because the CUDA tooling, sanitizers and profilers target Linux. Virtualization must be enabled in the BIOS. A full VirtualBox VM also works (as in AeroCore) but is heavier, and VirtualBox and WSL2 can conflict on some Windows configurations.
- **Toolchain inside Ubuntu:** `build-essential`, `cmake`, `ninja-build`, `clang`, `clang-format`, `clang-tidy`, `gdb`, Python 3.10+ with `venv`, `git`.
- **PyTorch (CPU build)** from the official CPU wheel index.
- **CUDA toolkit without a driver:** install only the toolkit (compiler `nvcc`, headers, `compute-sanitizer`) from NVIDIA's WSL-Ubuntu package repository. Do **not** install a Linux GPU driver inside WSL. Follow NVIDIA's current instructions, since package names and versions change.
- **Disk and RAM:** 1B-class model weights are a few GB. Keep at least 30 GB free. With 16 GB RAM the CPU backend can run models up to about 1B parameters comfortably.

### 18.2 Friend's Laptop (RTX 4050, used occasionally)

- **Get facts first (open item O-1):** run `nvidia-smi` and record the GPU name, memory, driver and CUDA version. A laptop RTX 4050 normally has **6 GB** of VRAM, so the "24 GB" you mentioned is probably system RAM. The plan works either way, but verify.
- Use **WSL2 with CUDA support**: the Windows NVIDIA driver provides the GPU to WSL2, and only the CUDA toolkit is installed inside Ubuntu.
- Keep everything in a separate folder or user account so nothing on his machine is changed. Clone from GitHub at session start.
- For Nsight Compute counters on Windows, GPU performance-counter access must be enabled in the NVIDIA settings. Get his permission before changing that setting.
- Plan around laptop thermal throttling: run benchmarks plugged in, with a cooling pad if possible, and record clocks.
- With about 6 GB, 1B-class models in FP16 fit (weights about 2 GB plus cache). 7B FP16 does not fit.

### 18.3 Google Colab and Kaggle

- Both give a Linux notebook with a GPU (commonly a 16 GB T4 class GPU on free tiers; availability, GPU type, session length and weekly quotas change, so check current limits).
- They are temporary machines: every session starts clean. `scripts/gpu_session.sh` handles clone, build and run, and saves results to your own storage before the session ends.
- Kaggle needs internet enabled in the notebook settings to clone the repo and download models. Check the GPU architecture each session, because older GPUs need an older CUDA toolkit.
- Profilers and performance counters are often restricted. Treat Nsight Compute as unavailable there unless proven otherwise.
- **You wanted to see things working on a computer in your hand.** That is why the CPU backend and `kernelite demo` exist: the allocator, block table, scheduler and generation all run on your own laptop. GPU sessions then add speed and the GPU numbers.

### 18.4 GPU Architecture Targets

Build for the architectures you will actually use, listed in CMake (examples: 75 for T4-class, 80 for A100-class, 86 and 89 for newer consumer and Ada GPUs, 60 for P100-class). Newer CUDA toolkit major versions drop support for older GPU architectures, so check the toolkit's release notes against the GPUs you will meet. `kernelite doctor` prints the GPU's compute capability and whether the build contains a matching kernel image.

---

## 19. Deployment, CI, Packaging & Open-Source Release

### 19.1 Design Decision: Raw-Pointer Kernel ABI

Kernels and the CPU backend take raw pointers, shapes and a CUDA stream handle, not PyTorch tensor types. Python passes `tensor.data_ptr()` and `torch.cuda.current_stream().cuda_stream`. Consequences:

- The compiled extension does **not link against PyTorch**, so one wheel works across PyTorch versions. This avoids the most painful part of shipping PyTorch extensions.
- Kernels can be compile-checked and unit-tested without PyTorch (plain C++ test driver with `cudaMalloc`).
- Cost: less automatic type safety, so the Python wrapper must validate everything before the call (Section 14).
- CUDA runtime is linked statically, so a CUDA wheel needs only a compatible NVIDIA driver on the user's machine (verify at packaging time).

### 19.2 Continuous Integration (GitHub Actions, free CPU runners)

| Job | Contents |
|---|---|
| `build-test` | CMake build, GoogleTest, `ctest`, compile-check of `.cu` files if the CUDA toolkit is installed on the runner |
| `sanitizers` | ASan and UBSan builds of core and CPU backend |
| `python` | `ruff`, `mypy`, `pytest -m "not gpu"` on Python 3.10 to 3.12 |
| `traceability` | Fails if a requirement has no test |
| `claims-check` | Fails if docs contain a performance number with no matching result file |
| `wheels` (release only) | Build CPU wheels and an sdist |

GPU tests are **not** in CI. They run in sessions, and the release checklist requires a session log from the release commit.

### 19.3 Packaging

| Artifact | Contents | Tier |
|---|---|---|
| PyPI `kernelite` | sdist plus CPU wheels (Linux first). The CUDA backend builds from source if `nvcc` is found. | Tier 2 |
| Docker CPU image | For demos and tests | Tier 2 |
| Docker CUDA image | Based on an NVIDIA CUDA runtime image, run with the NVIDIA container toolkit (`--gpus all`) | Tier 2 |
| Prebuilt CUDA wheels | For selected CUDA major versions and architectures | Tier 3 |
| Docs | Markdown in the repo, optionally published with GitHub Pages | Tier 2 |

**Before choosing the PyPI name, check that `kernelite` is available** (open item O-3). If taken, pick another name and update the plan.

### 19.4 Running as a Service

`kernelite serve` starts the REST server. Typical small deployment: Docker CUDA image on a single GPU machine, behind a reverse proxy (TLS and authentication handled there), metrics scraped by Prometheus. Document the limits honestly: single GPU, supported model families, trusted network until hardening (T3-11).

### 19.5 Open-Source Release Checklist (v1.0)

- [ ] License file (Apache-2.0), CONTRIBUTING, SECURITY, CITATION
- [ ] README with quickstart, supported models, honest results with links to result files, honest limits
- [ ] Credits to prior work (PagedAttention paper, continuous-batching/Orca paper, FlashAttention and flash-decoding work, vLLM) in README and report
- [ ] All traceability rows green; GPU-session log from the release commit
- [ ] Tagged release `v1.0.0`, CHANGELOG entry
- [ ] Demo recording or terminal capture of `kernelite demo`
- [ ] TestPyPI upload verified before real PyPI
- [ ] Report draft included in the repo

---

## 20. Roadmap: Versions, Weeks & Learning Plan

### 20.1 Honest Feasibility

About 40 hours (8 weeks x 5 hours) is enough to finish **all of Tier 1** if you stay disciplined, and **part of Tier 2**. It is not enough for all of Tier 2 plus Tier 3. The plan therefore defines a minimum v1.0 (20.3) that can be tagged by 31 December 2026, and treats the rest as v1.x after the new year. Extra hours, especially around holidays, go to Tier 2 first. The biggest schedule risks are the CUDA learning curve and the limited GPU access, and the plan is arranged around both.

### 20.2 Week-by-Week Plan (weeks start Tuesday 3 November 2026)

Each week lists the **"done when"** condition and the learning focus. Learning is part of the plan, not extra.

| Week | Dates | Hours | Build | Learn | Done when |
|---|---|---|---|---|---|
| **W1** | 3 to 9 Nov | 5 | Environment (WSL2, toolchain, CMake, GoogleTest, repo, CI skeleton). Block Manager v1 with unit tests. | Modern C++20 refresher (RAII, `std::span`, `constexpr`), how transformers decode (KV cache, attention math on paper), paging idea | `ctest` green; Block Manager invariants I1 to I5 tested; repo on GitHub with CI running |
| **W2** | 10 to 16 Nov | 5 | CPU reference paged attention, `reshape_and_cache` (CPU), pybind11 bindings, `kernelite demo` (terminal block map), `sim-alloc` first version. **Tag v0.1.** | pybind11, stable softmax, GQA concept | Demo runs on your laptop; CPU attention equals naive PyTorch attention on random data |
| **W3** | 17 to 23 Nov | 5 | CUDA basics. `bandwidth_probe`. `reshape_and_cache` CUDA. Decode kernel **v1 naive** and test harness. **GPU Session 1 (Colab or Kaggle):** run correctness and probe. | CUDA execution model, memory hierarchy, coalescing, `CUDA_CHECK`, `nvcc`, events | v1 matches the CPU oracle on a real GPU; probe number recorded |
| **W4** | 24 to 30 Nov | 5 | Kernel **v2 coalesced + warp shuffles, v3 vectorized, v4 online softmax**. Microbenchmark script. **GPU Session 2.** **Tag v0.2.** | Warp-level primitives, vectorized loads, online softmax, reading achieved bandwidth | A1 table (v1 to v4) with real numbers; all versions pass correctness |
| **W5** | 1 to 7 Dec | 5 | Model runner for GPT-2 style, weight loading, tokenizer, greedy and basic sampling, differential tests vs. HuggingFace (CPU first). Prefill attention (simple tiled kernel, or PyTorch fallback documented). | Transformer block internals, weight naming and layout, FP16 vs. FP32 behavior | CPU: greedy output equals HuggingFace in FP32. **Tag v0.3.** |
| **W6** | 8 to 14 Dec | 5 | Scheduler (continuous batching, admission, preemption by recompute), fake-backend tests, engine loop, CLI `generate`. Llama-family adapter if time allows. **GPU Session 3:** end-to-end generation on GPU. **Tag v0.4.** | Iteration-level scheduling (Orca idea), preemption, starvation | Scheduler scenario tests green; end-to-end GPU generation matches the CPU path |
| **W7** | 15 to 21 Dec | 5 | Benchmark harness, workloads, baselines B1 to B4 (B5 vLLM if feasible). **GPU Session 4** (the main benchmark session, ideally on the RTX 4050 laptop plus Colab/Kaggle). Minimal REST server. | Benchmark methodology, open-loop load, percentiles | Result files for A1, A3, A4 exist; tables generated from them |
| **W8** | 22 to 28 Dec | 5 | Documentation, README with honest results, traceability matrix, release checklist, TestPyPI test, report draft. **GPU Session 5** (final logs from the release commit). **Tag v1.0.0.** | Technical writing, packaging | Release checklist (19.5) complete for the v1.0 minimum |
| **Buffer** | 29 to 31 Dec | flex | Fix, re-run, slip protection | | v1.0.0 tagged by 31 Dec |

**GPU access planning:** five sessions are planned. Book friend's-laptop sessions early, and always have Colab/Kaggle as the fallback so a missed session slips by days, not weeks. Prepare scripts and tests in advance so a session of 1 to 2 hours is enough.

### 20.3 Definition of Done for v1.0.0 (31 Dec 2026)

Must have: T1-01 to T1-12 (all of Tier 1), plus T2-01 (Llama adapter) or, if time is short, a second GPT-2 size, T2-05 (Python API), a minimal T2-06 (CLI: `doctor`, `inspect-model`, `generate`, `demo`, `bench`), a minimal T2-07 (REST with streaming), ablations A1, A3, A4, T2-12 (README and docs), T2-13 (report draft).

Not required for v1.0 (v1.x after the new year): T2-02, T2-03 (GQA and split-KV kernels), T2-08 (metrics endpoint), T2-09 (vLLM baseline if it does not run), T2-11 Docker CUDA and PyPI release (TestPyPI is enough for v1.0), and all of Tier 3.

### 20.4 Cut List (what to drop first if time slips)

Drop in this order: (1) report polish, (2) Docker CUDA image, (3) vLLM baseline, (4) metrics endpoint, (5) split-KV kernel, (6) GQA-grouped kernel (keep GQA *correctness*), (7) REST streaming polish, (8) Llama adapter (keep GPT-2 and the engine). **Never cut:** Block Manager tests, kernel correctness tests against the oracle, the CPU backend, `kernelite demo`, A1 and A3 measurements, the honest README.

### 20.5 After v1.0 (v1.x, January 2027 onward)

GQA and split-KV kernels, prefix caching, INT8 KV cache, chunked prefill, swap preemption, Triton comparison, CUDA graphs, API hardening, prebuilt CUDA wheels, final report, upstream discussions.

---

## 21. Risk Analysis

| Risk | Impact | Mitigation |
|---|---|---|
| No local GPU | Cannot debug kernels interactively | CPU oracle, compile-checking with `nvcc`, tests ready before each session, standalone kernel test drivers, 5 planned sessions, Colab/Kaggle fallback |
| Friend's laptop only occasionally available | Missed sessions | Early booking, scripts that finish in 1 to 2 hours, cloud fallback |
| Laptop GPU has only about 6 GB (verify) | Models and batch sizes limited | Design and tests target 1B-class models; capacity experiments use a fixed small memory budget; report hardware honestly |
| Cloud GPU variability and session limits | Noisy, non-comparable numbers | Repeat runs, record GPU type and clocks, compare only within a session |
| Profiler counters unavailable on cloud | Cannot show occupancy or DRAM counters | Bandwidth from CUDA events and the bytes formula; counters only where measured (RTX 4050 laptop session) |
| CUDA learning curve | Slow W3 to W4 | Staged kernel versions, learn by doing, correctness before speed, reading list (Section 25) |
| Scope creep ("as many additions as possible") | Missed 31 Dec date | Tiers, minimum v1.0, cut list, Never-cut list |
| 40 hours is tight | Tier 2 incomplete | Honest v1.0 definition, v1.x plan, any extra hours go to Tier 2 |
| FP16 differences vs. HuggingFace | Confusing test failures | FP32 exactness tests, FP16 tolerance measured, first-divergence statistics |
| Model weight-mapping bugs (layouts, transposes, tied embeddings) | Garbage output | Per-family mapping tests, logits comparison layer by layer |
| Preemption or scheduler bugs corrupt outputs | Wrong text under load | Preemption-equivalence test, fake backend, property tests |
| Packaging pain (CUDA wheels, ABI) | Cannot `pip install` easily | Raw-pointer ABI, static CUDA runtime, CPU wheel first, source build documented |
| PyPI name taken | Rebrand late | Check in W1 (O-3) |
| Over-claiming performance | Credibility loss | Claims-check CI, result files, "targets" language, honest positioning (5.3) |
| Comparison with vLLM looks unfavorable | Disappointment | Expected and stated in advance; the project's value is explanation, measurement and the CPU-first design |
| Thermal throttling on laptop GPU | Misleading numbers | Plugged in, cooling pad, clock logging, repeat runs |
| Gated model licenses (e.g. Llama) | Blocks reproducibility | Ungated models first |
| Dependence on third-party model files | Reproducibility | Record model name and revision hash in results |
| Burnout or holiday weeks | Slip | Buffer days, minimum v1.0, stretch work clearly optional |

---

## 22. Decision Log & Open Items

### 22.1 Decisions You Made

| ID | Decision | Source |
|---|---|---|
| D-01 | Solo project | You |
| D-02 | Goals: resume/portfolio first, then real-world package and technical report (your option c) | You |
| D-03 | Scope: both a focused library and a full serving engine, with extras | You |
| D-04 | Tiers accepted, with finishing before 1 January 2027 as the main target | You |
| D-05 | Hardware: friend's laptop occasionally, plus Colab/Kaggle; own laptop (no NVIDIA GPU) for development | You |
| D-06 | Interfaces: all (library, Python, CLI, REST), no GUI needed | You |
| D-07 | Compare against several baselines | You |
| D-08 | Mixed numeric precision | You |
| D-09 | Support small and medium models, but be architecture-general and robust | You |
| D-10 | Build for the widest honest use, learning along the way | You |

### 22.2 Decisions Delegated to Me (change any of them)

| ID | Decision | Reason |
|---|---|---|
| D-11 | Hand-written CUDA core; cuBLAS (via PyTorch) for large matrix multiplies; Triton as Tier 3 comparison; CUTLASS dropped from v1 | Fits the memory-bound decode problem and the time budget |
| D-12 | PyTorch supplies tensors, weight loading and cuBLAS; Kernelite supplies allocator, scheduler, kernels | Only feasible way to support many models in 40 hours |
| D-13 | Raw-pointer kernel ABI, no libtorch linking | Simpler packaging, testable without PyTorch |
| D-14 | CPU reference backend as correctness oracle and laptop demo | Solves the no-GPU constraint, strengthens testing |
| D-15 | KV layout `[blocks, block_size, kv_heads, head_dim]`, default block size 16 | Simple first, alternatives later |
| D-16 | Prefill and decode as separate steps in Tier 1 | Simplest correct design |
| D-17 | Preemption by recomputation first, swap in Tier 3 | Simplicity |
| D-18 | Supported families: GPT-2 (Tier 1), Llama and Qwen2 (Tier 2), Mistral sliding window (Tier 3) | Increasing complexity |
| D-19 | Ungated models first (GPT-2, TinyLlama, Qwen, SmolLM) | Reproducibility without accounts |
| D-20 | WSL2 Ubuntu as the development environment | Best CUDA tooling, lighter than a VM |
| D-21 | OpenAI-compatible REST subset with SSE streaming | Widest tool compatibility |
| D-22 | Synthetic, seeded workloads | No dataset license issues |
| D-23 | License Apache-2.0 | Permissive, patent grant, suited to company use |
| D-24 | Config through dataclass, CLI flags, environment variables and optional TOML | Simple and standard |
| D-25 | Name stays `Kernelite`, with the tagline clarifying it is an attention-cache engine | Keeps your branding |

### 22.3 Open Items (need an answer from you or a check)

| ID | Item | Why it matters |
|---|---|---|
| **O-1** | Run `nvidia-smi` on the friend's laptop and record GPU name, VRAM, driver, CUDA version. Confirm whether "24 GB" is VRAM or system RAM. | Decides which models and batch sizes can be demonstrated there |
| **O-2** | Agree actual dates for the GPU sessions with your friend and confirm he is fine with WSL2 and a separate folder | Schedule risk |
| **O-3** | Check that the PyPI name `kernelite` is free; if not, choose another | Packaging |
| **O-4** | Check at GPU Session 1 whether Colab/Kaggle currently offer the GPUs, quotas and profiler access assumed here | Plan assumes common free-tier behavior that may have changed |
| **O-5** | Check whether vLLM installs and runs on the GPU you have in W7 | Decides baseline B5 |
| **O-6** | If you can spare more than 5 hours/week, say so | Moves items from the cut list back in |

---

## 23. Resume & Interview Kit

### 23.1 Thirty-Second Pitch

"Kernelite is an LLM inference engine I built to understand serving performance end to end. It stores the attention cache in fixed-size pages with a block table, runs a hand-written CUDA decode-attention kernel built up in measured stages, and schedules requests at every token step. A CPU reference backend lets me test everything without a GPU, and the CUDA kernels are verified against it. I benchmarked against HuggingFace, a naive contiguous cache and vLLM, and I report where my engine wins and where it does not."

### 23.2 Resume Bullets (fill in **only** from stored benchmark result files)

- Built a C++20/CUDA LLM inference engine with a paged KV-cache allocator and continuous-batching scheduler; at a fixed memory budget it served **[measured]**x more concurrent requests than contiguous pre-allocation (**[model]**, **[GPU]**).
- Implemented a CUDA paged decode-attention kernel through six measured optimization stages (coalescing, vectorized loads, warp-shuffle reductions, online softmax, split-KV, GQA grouping), reaching **[measured]%** of measured memory bandwidth on **[GPU]** at **[context length]**.
- Verified correctness with a CPU reference backend, differential tests against HuggingFace, property-based allocator tests, sanitizers and `compute-sanitizer`; shipped CLI, OpenAI-compatible server and a pip package under Apache-2.0.

Use only the bullets that are true after your measurements. If a stage was cut, remove it from the bullet.

### 23.3 Questions to Be Ready For

| Question | Core of the answer |
|---|---|
| Why paging for a KV cache? | Requests have unpredictable lengths. Fixed-size blocks give zero external fragmentation and bound internal waste to under one block per request, so more requests fit. |
| What is the block table? | A per-request list mapping logical block index to physical block id, like a page table, used by the kernel to find each token's K/V. |
| Why is decode memory-bound? | One query token per request means about one floating-point operation per byte read from the cache. Speed depends on bandwidth, so the metric is achieved bandwidth. |
| Where does tiling help then? | In prefill (many queries, GEMM-like). In decode, shared memory is mostly for the query, softmax merging and GQA sharing. |
| What is online softmax? | Keeping a running max and running sum so softmax can be computed in one pass over the data, without storing all scores. |
| What does continuous batching change? | Batch membership is decided every token step, so finished requests leave and new ones enter immediately instead of waiting for the batch. |
| What happens when memory runs out? | The scheduler preempts the newest request, frees its blocks, and recomputes it later; output is unchanged for greedy decoding. |
| Why a CPU backend? | It is the correctness oracle and lets the system run and be tested without a GPU. |
| How do you know it is correct? | CPU oracle comparison, HuggingFace differential tests, property-based invariants, sanitizers. FP16 differences are bounded and measured, not hidden. |
| How does it compare to vLLM? | vLLM is faster and more complete. Here is the measured comparison and the reason for each gap. |
| What is GQA? | Several query heads share one K/V head, shrinking the cache. The GQA-grouped kernel loads each K/V element once for the whole group. |
| Why raw pointers instead of PyTorch extension types? | The extension does not link PyTorch, so it works across PyTorch versions and compiles and tests without it. |
| What are the limits? | Single GPU, defined model families, no quantized weights, noisy cloud and laptop measurements. |
| What would you do next? | Prefix caching, INT8 cache, chunked prefill, swap preemption, CUDA graphs, multi-GPU. |

---

## 24. Technical Report Plan

**Working title:** *Kernelite: A Hardware-Agnostic Paged-KV Inference Engine with Staged CUDA Decode Attention and Ablation-Based Evaluation* (title will change with results).

**Structure:** (1) Abstract, (2) Introduction and motivation, (3) Background (KV cache, attention, PagedAttention, continuous batching, flash-decoding), (4) Design (allocator, backend interface, kernels, scheduler), (5) Methodology (hardware, models, workloads, metrics, roofline method), (6) Results (kernel stages, paging effect, scheduling effect, block size, context curve, comparison with baselines), (7) Limitations, (8) Related work and credits, (9) Future work, (10) Reproducibility appendix (commands, commit, result-file index).

**Rules for the report:** every number links to a result file; negative and neutral results are included; hardware is named for every table; the report does not claim novelty for published algorithms, only for what is genuinely new (the CPU-first engine design, the combined ablation study, the tooling).

**Publication paths (in rising effort):** repository `docs/` and GitHub release; a blog-style write-up; a preprint server (a first-time author may need an endorsement, so check the current rules); a workshop or student-track submission if results are strong. Decide after the data exists, not before.

---

## 25. Learning Resources

Pointers to look up (check current editions and links yourself):

- **Papers:** *Efficient Memory Management for Large Language Model Serving with PagedAttention* (Kwon et al.); *Orca: A Distributed Serving System for Transformer-Based Generative Models* (Yu et al.); *FlashAttention* (Dao et al.) and the flash-decoding write-up; *Attention Is All You Need*; the grouped-query attention paper (Ainslie et al.); the RoPE paper (Su et al.); the Roofline model paper (Williams, Waterman, Patterson).
- **CUDA:** NVIDIA *CUDA C++ Programming Guide* and *Best Practices Guide*; *Programming Massively Parallel Processors* (Kirk and Hwu); Mark Harris's "Optimizing Parallel Reduction in CUDA"; Simon Boehm's CUDA matrix-multiplication optimization write-up; NVIDIA Nsight Systems and Nsight Compute documentation; `compute-sanitizer` documentation.
- **Transformers:** Andrej Karpathy's "Let's build GPT" and nanoGPT; Jay Alammar's "The Illustrated Transformer"; HuggingFace documentation for model configs and `safetensors`.
- **Existing engines (read their docs and design notes, not just run them):** vLLM documentation, SGLang, TensorRT-LLM.
- **C++:** cppreference.com; *Effective Modern C++* (Meyers); GoogleTest documentation; `clang-tidy` checks list.
- **Python packaging and tools:** pybind11 documentation, scikit-build-core, `pytest`, Hypothesis, FastAPI documentation, Prometheus text-format documentation.
- **Benchmarking:** writing on coordinated omission and latency measurement (for example Gil Tene's talks).

---

## 26. Glossary

| Term | Meaning |
|---|---|
| LLM | Large language model |
| Token | Unit of text the model reads and writes |
| Prefill | Processing the whole prompt at once, compute-bound |
| Decode | Generating one token per step, memory-bound |
| Attention | Mechanism where each token weighs earlier tokens |
| KV cache | Stored Key and Value vectors of earlier tokens for every layer |
| Block / page | Fixed-size group of token slots in the KV pool |
| Block table | Per-request map from logical block index to physical block id |
| Slot mapping | For each new token, the flat slot index where its K/V is written |
| Paged attention | Attention that reads the KV cache through a block table |
| Internal fragmentation | Reserved memory that is unused inside an allocation |
| External fragmentation | Free memory split into pieces too small to use |
| Continuous batching | Changing the batch every token step instead of per request |
| Static batching | Fixed batch that runs until every request ends |
| Preemption | Pausing a request and freeing its memory to make room |
| Recomputation | Rebuilding a preempted request's cache by re-running its tokens |
| Swap | Moving blocks between GPU and host memory |
| TTFT / TPOT / ITL | Time to first token / time per output token / inter-token latency |
| MHA / GQA / MQA | Multi-head / grouped-query / multi-query attention |
| RoPE | Rotary position embedding |
| RMSNorm / LayerNorm | Normalization layers |
| SwiGLU | Gated MLP activation used in Llama-style models |
| Online softmax | Streaming softmax with a running max and sum |
| Split-KV / flash-decoding | Splitting long contexts across thread blocks and merging partial results |
| Warp | Group of 32 GPU threads executing together |
| Warp shuffle | Instruction exchanging register values between threads in a warp |
| Shared memory | Fast on-chip memory shared by threads in a block |
| Coalescing | Neighboring threads reading neighboring addresses in one transaction |
| Occupancy | Fraction of a GPU multiprocessor's thread capacity in use |
| Roofline | Model relating achieved performance to compute and bandwidth limits |
| Achieved bandwidth | Useful bytes moved divided by kernel time |
| Bandwidth probe | Simple kernel measuring the GPU's achievable memory bandwidth |
| Nsight Systems | NVIDIA timeline profiler |
| Nsight Compute | NVIDIA kernel counter profiler |
| NVTX | Annotation ranges that label phases in a profiler timeline |
| `compute-sanitizer` | NVIDIA tool for finding GPU memory errors and races |
| CUDA Graphs | Recording a sequence of GPU launches to replay with low overhead |
| Oracle | Slow, obviously correct implementation used to check fast ones |
| Differential testing | Comparing two implementations on the same inputs |
| Open-loop load | Request arrivals fixed in advance, independent of system speed |
| Coordinated omission | Benchmark flaw where a stalled system hides its own bad latency |
| Raw-pointer ABI | Interface passing memory addresses and shapes instead of framework tensor types |
| ModelSpec | Kernelite's description of a model's architecture numbers and features |
| Tier 1 / 2 / 3 | Must-ship / real-world usable / stretch feature groups |

---

*This document is a living reference. Every section (scope, thresholds, hardware, timings, targets) is expected to change through building, testing and measuring.*
