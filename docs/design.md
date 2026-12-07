# Kernelite Design Notes

## Block Manager

### Purpose

In transformer LLM serving, the Key/Value (KV) cache grows one token at a time and has an unpredictable final length per request. Reserving one large contiguous buffer per request up front wastes unused tail space (internal fragmentation) and leaves gaps between allocations (external fragmentation).

The `BlockManager` (`core/include/kernelite/block_manager.h`, `core/src/block_manager.cpp`) solves this using **paging**, modeled after an operating system's virtual memory page table:

- The KV pool is divided into `total_blocks` fixed-size physical blocks, each holding `block_size` token slots.
- Each request gets a `block_table` mapping logical block indices (`0, 1, 2, ...`) to non-contiguous physical `BlockId`s.
- Internal waste per request is bounded to at most `block_size - 1` unused slots in its final block, and external fragmentation is zero because any free physical block can serve any request.
- By layering rule, `BlockManager` is pure C++20 with **no CUDA, no PyTorch, no Python, no threads, no randomness, and no wall-clock reads**.

### Internal State

- `total_blocks_`, `block_size_`, `watermark_blocks_` — pool geometry and admission reserve configured at construction.
- `free_list_` (`std::vector<BlockId>`) — stack of available physical block IDs. Initialized in **descending** order (`total_blocks - 1` down to `0`) so `back()` pops block `0`, then `1`, `2`, and so on.
- `refcounts_` (`std::vector<std::int32_t>`) — per-block reference count (`0` when free, `>= 1` when allocated; supports block sharing in future tiers).
- `requests_` (`std::map<RequestId, RequestState>`) — maps each active `RequestId` to its `block_table` (`std::vector<BlockId>`) and current `num_tokens`.

### Operations

| Operation | Behavior |
|---|---|
| `blocks_needed(n)` | Returns `ceil(n / block_size)` computed in 64-bit arithmetic and checked-cast to `int32_t` (`0 -> 0`; throws if `n < 0`). |
| `can_allocate(n)` | Admission check: returns `true` iff `blocks_needed(n) <= num_free_blocks() - watermark_blocks_` (throws if `n <= 0`). |
| `allocate(id, n)` | Allocates `blocks_needed(n)` blocks for a new request `id` (`n >= 1`). Ignores `watermark_blocks_` and checks physical availability only. |
| `can_append_slot(id)` | Returns `true` if `id`'s last block still has room (`num_tokens % block_size != 0`) or at least one free block exists (including watermark blocks). |
| `append_slot(id)` | Computes `slot = block_id * block_size + (num_tokens % block_size)` before incrementing `num_tokens`. Allocates a new block if `num_tokens % block_size == 0`. |
| `free(id)` | Walks `id`'s `block_table` in **reverse** order, decrements refcounts, pushes blocks whose refcount reaches `0` back onto `free_list_`, and erases the request. |
| `stats()` | Returns `BlockManagerStats`: `total_blocks`, `free_blocks`, `used_blocks`, `num_requests`, `tokens_stored`, `slots_reserved`, and `internal_waste_slots`. |
| `check_invariants()` | Rebuilds free-list membership and reference counts from scratch to verify `I1`–`I5`, returning `std::nullopt` on success or an error message naming the first violation. |

Walking `block_table` in reverse during `free(id)` ensures that if a request is freed and immediately re-allocated at the same size, the blocks come off the stack in the exact same order and reproduce the same `block_table`.

### Invariants (`I1`–`I5`)

- **I1 (Partitioning & valid IDs):** Every block ID is in `[0, total_blocks)` and is either on `free_list_` (at most once) or referenced in active request tables — never both, never neither.
- **I2 (Refcount sign):** Every free block has refcount `0`; every allocated block has refcount `>= 1`.
- **I3 (Refcount accuracy):** `refcounts_[b]` equals the exact count of references to block `b` across all active `block_table`s.
- **I4 (Table length):** For every active request, `num_tokens > 0` and `block_table.size() == blocks_needed(num_tokens)`.
- **I5 (Conservation):** `free_blocks + used_blocks == total_blocks` holds at all times.

### Watermark Rule

`watermark_blocks` reserves a small cushion of free blocks so **already-running** requests can keep generating tokens instead of immediately triggering preemption when the pool gets tight:

- `can_allocate(n)` subtracts `watermark_blocks` from `num_free_blocks()`, preventing *new* requests from consuming the last `watermark_blocks` blocks.
- `can_append_slot(id)` and `append_slot(id)` **are allowed** to draw from the watermark reserve when a running request crosses a block boundary.
- `allocate(id, n)` itself only checks physical availability (`blocks_needed(n) <= num_free_blocks()`); callers (such as the Scheduler) are expected to gate admission with `can_allocate(n)` first.

### Exception-Safety Policy

All three mutators — `allocate()`, `append_slot()`, and `free()` — provide the **strong exception guarantee**: if an error or `std::bad_alloc` occurs, `BlockManager` state remains identical to before the call. Every mutator follows a strict three-phase structure:

1. **Validate** all preconditions (`BlockManagerError` checks).
2. **Allocate/reserve** any heap memory that could throw (`std::vector::reserve`, `std::map::emplace`) *before* modifying `free_list_`, `refcounts_`, or existing request counters.
3. **Commit** using `noexcept` operations only (`pop_back`, `push_back` within reserved capacity, refcount updates, `std::map::erase(iterator)`).

### Determinism

- `requests_` uses `std::map<RequestId, RequestState>` rather than `std::unordered_map`, so iteration order in `stats()` and `check_invariants()` is always deterministic and independent of hash seeds or pointer addresses.
- `free_list_` is a deterministic LIFO stack seeded in descending block-ID order.
- Given the same sequence of calls, two `BlockManager` instances always produce identical block tables and statistics.
- `BlockManager` is **not thread-safe**; concurrent callers must synchronize externally.

### Complexity

Let `B = total_blocks`, `K` be the number of blocks allocated/freed in a call, `R` be `num_requests`, and `T` be the sum of `block_table.size()` across all active requests:

- `allocate(id, n)`: `O(log R + K)`
- `append_slot(id)`: `O(log R)` (popping/appending at most one block is `O(1)`)
- `free(id)`: `O(log R + K)`
- `can_allocate(n)`, `blocks_needed(n)`, `num_free_blocks()`, `num_used_blocks()`: `O(1)`
- `can_append_slot(id)`, `num_tokens(id)`, `block_table(id)`: `O(log R)`
- `stats()`: `O(R)`
- `check_invariants()`: `O(B + T)`

### `std::span` Invalidation Warning

`block_table(id)` returns `std::span<const BlockId>` pointing directly into the request's internal `std::vector<BlockId>` without copying. That span is invalidated if `append_slot(id)` triggers vector reallocation or `free(id)` erases the request. Callers should consume the span immediately or copy its elements before mutating `BlockManager`.

### Worked Address-Translation Example

Suppose `block_size = 4` and a request has `block_table = [7, 2, 5]` (capacity for `3 * 4 = 12` tokens). To map a logical token position `t` to a physical KV slot index:

```text
logical_block = t / block_size
offset        = t % block_size
physical_id   = block_table[logical_block]
slot_index    = physical_id * block_size + offset
```

| Logical token `t` | `logical_block = t / 4` | `offset = t % 4` | `physical_id = block_table[logical_block]` | `slot_index = physical_id * 4 + offset` |
|---|---|---|---|---|
| `0` | `0` | `0` | `7` | `7 * 4 + 0 = 28` |
| `3` | `0` | `3` | `7` | `7 * 4 + 3 = 31` |
| `4` | `1` | `0` | `2` | `2 * 4 + 0 = 8` |
| `6` | `1` | `2` | `2` | `2 * 4 + 2 = 10` |
| `9` | `2` | `1` | `5` | `5 * 4 + 1 = 21` |

Even though physical blocks `7`, `2`, and `5` are scattered in the pool, the block table lets attention kernels translate every logical token position `t` into its exact physical slot in `O(1)`.
