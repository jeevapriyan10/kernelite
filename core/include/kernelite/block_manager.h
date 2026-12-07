#pragma once

#include <cstdint>
#include <map>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace kernelite {

// Forward declaration for the unit-test helper defined in block_manager_test.cpp.
// Exists solely so tests can deliberately corrupt internal state to verify that
// check_invariants() catches every invariant violation.
struct BlockManagerTestPeer;

/// Physical block index inside the KV-cache pool, in [0, total_blocks).
using BlockId = std::int32_t;

/// Unique caller-assigned identifier for an inference request.
using RequestId = std::int64_t;

/// Flat token slot index inside the KV-cache pool: block_id * block_size + offset.
using SlotIndex = std::int64_t;

/// Exception thrown when any BlockManager precondition or contract is violated.
class BlockManagerError : public std::runtime_error {
  public:
    using std::runtime_error::runtime_error;
};

/// Configuration parameters for constructing a BlockManager.
struct BlockManagerConfig {
    /// Total number of physical blocks in the KV pool (must be > 0).
    std::int32_t total_blocks = 0;

    /// Number of token slots stored in each physical block (must be > 0).
    std::int32_t block_size = 0;

    /// Number of free blocks held in reserve when admitting NEW requests via
    /// can_allocate(). Must satisfy 0 <= watermark_blocks < total_blocks.
    /// Running requests may still consume watermark blocks when appending tokens.
    std::int32_t watermark_blocks = 0;
};

/// Snapshot of BlockManager pool usage and fragmentation counters.
struct BlockManagerStats {
    std::int32_t total_blocks = 0;
    std::int32_t free_blocks = 0;
    std::int32_t used_blocks = 0;
    std::int32_t num_requests = 0;
    std::int64_t tokens_stored = 0;
    std::int64_t slots_reserved = 0;
    std::int64_t internal_waste_slots = 0;
};

/// Paged KV-cache block allocator (pure C++20, no CUDA, no PyTorch).
///
/// Maps each active request's logical token positions onto fixed-size physical
/// blocks via a per-request block table, just like an OS page table.
///
/// Guarantees:
/// - Deterministic: uses std::map (ordered by RequestId) and a deterministic
///   free-list stack, with no randomness, hashing, or wall-clock reads.
/// - Strong exception safety on allocate(), append_slot(), and free():
///   validation and any potentially throwing allocations occur before mutating
///   the free list, refcounts, or request state.
/// - Not thread-safe: external synchronization is required if shared across threads.
class BlockManager {
  public:
    /// Constructs a BlockManager with the given pool geometry.
    ///
    /// Initial free list is populated in DESCENDING block id order
    /// (total_blocks - 1 down to 0) so stack pops hand out block 0, then 1, ...
    /// Throws BlockManagerError if total_blocks <= 0, block_size <= 0,
    /// watermark_blocks < 0, or watermark_blocks >= total_blocks.
    explicit BlockManager(const BlockManagerConfig &config);

    /// Returns total physical blocks configured for the pool.
    [[nodiscard]] std::int32_t total_blocks() const noexcept;

    /// Returns token capacity per physical block.
    [[nodiscard]] std::int32_t block_size() const noexcept;

    /// Returns the number of blocks reserved by the admission watermark.
    [[nodiscard]] std::int32_t watermark_blocks() const noexcept;

    /// Returns the number of currently unallocated blocks on the free list.
    [[nodiscard]] std::int32_t num_free_blocks() const noexcept;

    /// Returns the number of currently allocated blocks (total - free).
    [[nodiscard]] std::int32_t num_used_blocks() const noexcept;

    /// Returns the number of active requests currently holding blocks.
    [[nodiscard]] std::int32_t num_requests() const noexcept;

    /// Returns true if `id` currently owns an allocation in this manager.
    [[nodiscard]] bool has_request(RequestId id) const noexcept;

    /// Returns ceil(num_tokens / block_size), computed in 64-bit arithmetic and
    /// checked-cast to int32_t. Returns 0 when num_tokens == 0.
    /// Throws BlockManagerError if num_tokens < 0.
    [[nodiscard]] std::int32_t blocks_needed(std::int32_t num_tokens) const;

    /// Returns true if a NEW request of `num_tokens` can be admitted while
    /// preserving the watermark: num_tokens >= 1 and
    /// blocks_needed(num_tokens) <= num_free_blocks() - watermark_blocks().
    /// Throws BlockManagerError if num_tokens <= 0.
    [[nodiscard]] bool can_allocate(std::int32_t num_tokens) const;

    /// Returns true if `id` can append one more token: either its last block
    /// still has an unused slot, or at least one free block exists (including
    /// blocks inside the watermark reserve).
    /// Throws BlockManagerError if `id` is unknown.
    [[nodiscard]] bool can_append_slot(RequestId id) const;

    /// Returns the current token count stored for `id`.
    /// Throws BlockManagerError if `id` is unknown.
    [[nodiscard]] std::int32_t num_tokens(RequestId id) const;

    /// Returns a read-only view of `id`'s physical block table.
    /// Warning: the returned span points into internal vector storage and is
    /// invalidated by any subsequent append_slot(id) or free(id).
    /// Throws BlockManagerError if `id` is unknown.
    [[nodiscard]] std::span<const BlockId> block_table(RequestId id) const;

    /// Computes aggregate pool usage and internal-fragmentation statistics.
    [[nodiscard]] BlockManagerStats stats() const noexcept;

    /// Rebuilds free-set membership and per-block reference counts from scratch
    /// to verify invariants I1 through I5 in O(total_blocks + total_table_entries).
    /// Returns std::nullopt if all invariants hold, or a message naming the first
    /// violated invariant.
    [[nodiscard]] std::optional<std::string> check_invariants() const;

    /// Allocates blocks for a new request `id` with `num_tokens` initial tokens.
    /// Note: allocate() does NOT enforce the admission watermark; it only requires
    /// that enough free blocks physically exist. Callers should check can_allocate()
    /// first. Blocks are appended to the request's table in pop order (0, 1, ...),
    /// each starting with refcount 1.
    /// Throws BlockManagerError if num_tokens <= 0, `id` already exists, or fewer
    /// than blocks_needed(num_tokens) free blocks exist.
    void allocate(RequestId id, std::int32_t num_tokens);

    /// Advances `id` by one token and returns the flat slot index for the NEW
    /// token: block_id * block_size + (num_tokens % block_size) computed BEFORE
    /// incrementing num_tokens. Allocates a new block from the free list (allowed
    /// to draw from the watermark reserve) when num_tokens % block_size == 0.
    /// Throws BlockManagerError if `id` is unknown or a new block is needed and
    /// none is free.
    SlotIndex append_slot(RequestId id);

    /// Releases all blocks owned by `id` and removes the request.
    /// Traverses `id`'s block table in REVERSE order, decrementing refcounts and
    /// pushing blocks back onto the free list stack when their refcount hits 0,
    /// so immediately re-allocating the same size yields the same block table.
    /// Throws BlockManagerError if `id` is unknown (including double free).
    void free(RequestId id);

  private:
    friend struct BlockManagerTestPeer;

    /// Per-request tracking record.
    struct RequestState {
        std::vector<BlockId> block_table;
        std::int32_t num_tokens = 0;
    };

    std::int32_t total_blocks_;
    std::int32_t block_size_;
    std::int32_t watermark_blocks_;

    /// Stack of unallocated block ids (pop/push at the back for O(1) operations).
    std::vector<BlockId> free_list_;

    /// Reference count indexed by BlockId (0 when free, >= 1 when allocated).
    std::vector<std::int32_t> refcounts_;

    /// Active requests ordered deterministically by RequestId.
    std::map<RequestId, RequestState> requests_;
};

} // namespace kernelite
