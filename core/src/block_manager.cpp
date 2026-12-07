#include "kernelite/block_manager.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace kernelite {
namespace {

// Helper struct bundling the rebuilt per-block counts used by check_invariants().
struct InvariantTally {
    std::vector<std::int32_t> free_counts;
    std::vector<std::int32_t> expected_refs;
};

// Helper for check_invariants(): validates that every block id in free_list is in
// [0, total_blocks) and appears at most once (Invariant I1), populating free_counts.
std::optional<std::string> verify_free_list(const std::vector<BlockId> &free_list,
                                            std::int32_t total_blocks,
                                            std::vector<std::int32_t> &free_counts) {
    for (const BlockId kId : free_list) {
        if (kId < 0 || kId >= total_blocks) {
            return "I1: out-of-range block id " + std::to_string(kId) + " in free_list";
        }
        const auto kIdx = static_cast<std::size_t>(kId);
        free_counts[kIdx] += 1;
        if (free_counts[kIdx] > 1) {
            return "I1: duplicate block id " + std::to_string(kId) + " in free_list";
        }
    }
    return std::nullopt;
}

// Helper for check_invariants(): checks each request's block-table length (Invariant I4)
// and tallies how many times each physical block is referenced across all requests.
template <typename RequestMap>
std::optional<std::string>
verify_request_tables(const BlockManager &manager, const RequestMap &requests,
                      std::int32_t total_blocks, std::vector<std::int32_t> &expected_refs) {
    for (const auto &[kReqId, kState] : requests) {
        if (kState.num_tokens <= 0) {
            return "I4: request " + std::to_string(kReqId) + " has non-positive num_tokens";
        }
        const std::int32_t kExpectedLen = manager.blocks_needed(kState.num_tokens);
        if (kState.block_table.size() != static_cast<std::size_t>(kExpectedLen)) {
            return "I4: request " + std::to_string(kReqId) + " block_table length (" +
                   std::to_string(kState.block_table.size()) + ") does not match blocks_needed (" +
                   std::to_string(kExpectedLen) + ")";
        }
        for (const BlockId kId : kState.block_table) {
            if (kId < 0 || kId >= total_blocks) {
                return "I1: out-of-range block id " + std::to_string(kId) + " in request " +
                       std::to_string(kReqId);
            }
            expected_refs[static_cast<std::size_t>(kId)] += 1;
        }
    }
    return std::nullopt;
}

// Helper for check_invariants(): verifies per-block partitioning (I1), refcount sign (I2),
// and exact refcount equality against all block tables (I3), counting used blocks.
std::optional<std::string> verify_block_states(std::int32_t total_blocks,
                                               const InvariantTally &tally,
                                               const std::vector<std::int32_t> &refcounts,
                                               std::int32_t &used_count) {
    used_count = 0;
    for (BlockId id = 0; id < total_blocks; ++id) {
        const auto kIdx = static_cast<std::size_t>(id);
        const bool kOnFreeList = (tally.free_counts[kIdx] == 1);
        const bool kIsReferenced = (tally.expected_refs[kIdx] > 0);

        if (kOnFreeList && kIsReferenced) {
            return "I1: block " + std::to_string(id) +
                   " is both on the free list and referenced by a request";
        }
        if (!kOnFreeList && !kIsReferenced) {
            return "I1: block " + std::to_string(id) +
                   " is neither on the free list nor referenced (leaked)";
        }
        if (refcounts[kIdx] != tally.expected_refs[kIdx]) {
            return "I3: block " + std::to_string(id) +
                   " refcount mismatch (stored=" + std::to_string(refcounts[kIdx]) +
                   ", expected=" + std::to_string(tally.expected_refs[kIdx]) + ")";
        }
        if (kOnFreeList && refcounts[kIdx] != 0) {
            return "I2: free block " + std::to_string(id) + " has non-zero refcount";
        }
        if (!kOnFreeList && refcounts[kIdx] < 1) {
            return "I2: allocated block " + std::to_string(id) + " has refcount < 1";
        }
        if (kIsReferenced) {
            used_count += 1;
        }
    }
    return std::nullopt;
}

} // namespace

BlockManager::BlockManager(const BlockManagerConfig &config)
    : total_blocks_(config.total_blocks), block_size_(config.block_size),
      watermark_blocks_(config.watermark_blocks) {
    if (total_blocks_ <= 0) {
        throw BlockManagerError("total_blocks must be > 0");
    }
    if (block_size_ <= 0) {
        throw BlockManagerError("block_size must be > 0");
    }
    if (watermark_blocks_ < 0 || watermark_blocks_ >= total_blocks_) {
        throw BlockManagerError(
            "watermark_blocks must satisfy 0 <= watermark_blocks < total_blocks");
    }

    // Reserve exact capacity once so push_back never reallocates during setup or free().
    free_list_.reserve(static_cast<std::size_t>(total_blocks_));
    refcounts_.assign(static_cast<std::size_t>(total_blocks_), 0);

    // Push block ids in DESCENDING order onto the stack so the top (back) is 0,
    // ensuring the first blocks popped are 0, 1, 2, ...
    for (BlockId id = total_blocks_ - 1; id >= 0; --id) {
        free_list_.push_back(id);
    }
}

std::int32_t BlockManager::total_blocks() const noexcept { return total_blocks_; }

std::int32_t BlockManager::block_size() const noexcept { return block_size_; }

std::int32_t BlockManager::watermark_blocks() const noexcept { return watermark_blocks_; }

std::int32_t BlockManager::num_free_blocks() const noexcept {
    return static_cast<std::int32_t>(free_list_.size());
}

std::int32_t BlockManager::num_used_blocks() const noexcept {
    return total_blocks_ - num_free_blocks();
}

std::int32_t BlockManager::num_requests() const noexcept {
    return static_cast<std::int32_t>(requests_.size());
}

bool BlockManager::has_request(RequestId id) const noexcept {
    return requests_.find(id) != requests_.end();
}

std::int32_t BlockManager::blocks_needed(std::int32_t num_tokens) const {
    if (num_tokens < 0) {
        throw BlockManagerError("num_tokens must be >= 0");
    }
    if (num_tokens == 0) {
        return 0;
    }

    // Compute ceiling division in 64-bit so (num_tokens + block_size - 1) cannot
    // overflow int32_t when num_tokens is near INT32_MAX.
    const std::int64_t kTokens64 = num_tokens;
    const std::int64_t kBlockSize64 = block_size_;
    const std::int64_t kNeeded64 = (kTokens64 + kBlockSize64 - 1) / kBlockSize64;

    if (kNeeded64 > std::numeric_limits<std::int32_t>::max()) {
        throw BlockManagerError("blocks_needed overflows int32_t");
    }
    return static_cast<std::int32_t>(kNeeded64);
}

bool BlockManager::can_allocate(std::int32_t num_tokens) const {
    if (num_tokens <= 0) {
        throw BlockManagerError("can_allocate requires num_tokens >= 1");
    }

    const std::int32_t kNeeded = blocks_needed(num_tokens);
    // Subtract watermark in 64-bit to keep the expression clear of overflow concerns.
    const std::int64_t kAvailable =
        static_cast<std::int64_t>(num_free_blocks()) - watermark_blocks_;
    return static_cast<std::int64_t>(kNeeded) <= kAvailable;
}

bool BlockManager::can_append_slot(RequestId id) const {
    const auto kIt = requests_.find(id);
    if (kIt == requests_.end()) {
        throw BlockManagerError("unknown request id in can_append_slot");
    }

    // If the current token count is not an exact multiple of block_size, the
    // request's last block still has free token slots. Otherwise, one new block
    // is required (and watermark blocks are fair game for already-running requests).
    const std::int32_t kOffset = kIt->second.num_tokens % block_size_;
    return kOffset != 0 || !free_list_.empty();
}

std::int32_t BlockManager::num_tokens(RequestId id) const {
    const auto kIt = requests_.find(id);
    if (kIt == requests_.end()) {
        throw BlockManagerError("unknown request id in num_tokens");
    }
    return kIt->second.num_tokens;
}

std::span<const BlockId> BlockManager::block_table(RequestId id) const {
    const auto kIt = requests_.find(id);
    if (kIt == requests_.end()) {
        throw BlockManagerError("unknown request id in block_table");
    }
    return std::span<const BlockId>{kIt->second.block_table};
}

BlockManagerStats BlockManager::stats() const noexcept {
    BlockManagerStats result;
    result.total_blocks = total_blocks_;
    result.free_blocks = num_free_blocks();
    result.used_blocks = num_used_blocks();
    result.num_requests = num_requests();

    for (const auto &[kId, kState] : requests_) {
        (void)kId;
        result.tokens_stored += kState.num_tokens;
        result.slots_reserved += static_cast<std::int64_t>(kState.block_table.size()) * block_size_;
    }
    result.internal_waste_slots = result.slots_reserved - result.tokens_stored;
    return result;
}

std::optional<std::string> BlockManager::check_invariants() const {
    if (refcounts_.size() != static_cast<std::size_t>(total_blocks_)) {
        return "I2/I3: refcounts_ size does not match total_blocks";
    }

    InvariantTally tally{
        std::vector<std::int32_t>(static_cast<std::size_t>(total_blocks_), 0),
        std::vector<std::int32_t>(static_cast<std::size_t>(total_blocks_), 0),
    };
    if (auto err = verify_free_list(free_list_, total_blocks_, tally.free_counts)) {
        return err;
    }
    if (auto err = verify_request_tables(*this, requests_, total_blocks_, tally.expected_refs)) {
        return err;
    }

    std::int32_t used_count = 0;
    if (auto err = verify_block_states(total_blocks_, tally, refcounts_, used_count)) {
        return err;
    }

    // Verify conservation of blocks: free + used == total (Invariant I5).
    const auto kFreeCount = static_cast<std::int64_t>(free_list_.size());
    if (kFreeCount + used_count != total_blocks_ ||
        num_free_blocks() + num_used_blocks() != total_blocks_) {
        return "I5: free + used does not equal total_blocks";
    }

    return std::nullopt;
}

// Public API fixes parameter order (RequestId, int32_t); suppress only this swappable-types
// warning.
void BlockManager::allocate(
    RequestId id, std::int32_t num_tokens) { // NOLINT(bugprone-easily-swappable-parameters)
    // --- Phase 1: Validate all preconditions before allocating or mutating ---
    if (num_tokens <= 0) {
        throw BlockManagerError("allocate requires num_tokens >= 1");
    }
    if (has_request(id)) {
        throw BlockManagerError("request id already exists");
    }

    const std::int32_t kNeeded = blocks_needed(num_tokens);
    // allocate() ignores watermark_blocks_ by design; it checks physical availability only.
    if (kNeeded > num_free_blocks()) {
        throw BlockManagerError("insufficient free blocks for allocate");
    }

    // --- Phase 2: Perform every operation that might throw (allocations) ---
    // If reserve() or emplace() throws std::bad_alloc, neither free_list_ nor
    // refcounts_ has been touched, preserving the strong exception guarantee.
    RequestState new_state;
    new_state.num_tokens = num_tokens;
    new_state.block_table.reserve(static_cast<std::size_t>(kNeeded));
    auto [it, inserted] = requests_.emplace(id, std::move(new_state));
    (void)inserted;

    // --- Phase 3: Commit using noexcept operations only ---
    // Pop blocks from the back of free_list_ so the table records them in pop order.
    for (std::int32_t i = 0; i < kNeeded; ++i) {
        const BlockId kBlockId = free_list_.back();
        free_list_.pop_back();
        refcounts_[static_cast<std::size_t>(kBlockId)] = 1;
        it->second.block_table.push_back(kBlockId);
    }
}

SlotIndex BlockManager::append_slot(RequestId id) {
    // --- Phase 1: Validate preconditions ---
    const auto kIt = requests_.find(id);
    if (kIt == requests_.end()) {
        throw BlockManagerError("unknown request id in append_slot");
    }

    RequestState &state = kIt->second;
    if (state.num_tokens == std::numeric_limits<std::int32_t>::max()) {
        throw BlockManagerError("num_tokens overflow in append_slot");
    }

    // Compute the offset of the NEW token BEFORE incrementing num_tokens.
    // When offset == 0, every prior block is full so one new physical block is needed.
    const std::int32_t kOffset = state.num_tokens % block_size_;
    const bool kNeedsNewBlock = (kOffset == 0);
    if (kNeedsNewBlock && free_list_.empty()) {
        throw BlockManagerError("no free blocks available for append_slot");
    }

    // --- Phase 2: Reserve memory before touching free_list_ or refcounts_ ---
    if (kNeedsNewBlock) {
        state.block_table.reserve(state.block_table.size() + 1);
    }

    // --- Phase 3: Commit using noexcept operations only ---
    if (kNeedsNewBlock) {
        const BlockId kNewBlock = free_list_.back();
        free_list_.pop_back();
        refcounts_[static_cast<std::size_t>(kNewBlock)] = 1;
        state.block_table.push_back(kNewBlock);
    }

    const BlockId kTargetBlock = state.block_table.back();
    const SlotIndex kSlot =
        (static_cast<SlotIndex>(kTargetBlock) * static_cast<SlotIndex>(block_size_)) +
        static_cast<SlotIndex>(kOffset);
    state.num_tokens += 1;
    return kSlot;
}

void BlockManager::free(RequestId id) {
    // --- Phase 1: Validate request existence ---
    const auto kIt = requests_.find(id);
    if (kIt == requests_.end()) {
        throw BlockManagerError("unknown request id in free");
    }

    // --- Phase 2: Ensure free_list_ has capacity before mutating anything ---
    const std::vector<BlockId> &table = kIt->second.block_table;
    free_list_.reserve(free_list_.size() + table.size());

    // --- Phase 3: Commit using noexcept operations only ---
    // Walk the block table in REVERSE order so the earliest block in the table
    // ends up closest to the top of the free-list stack; re-allocating the same
    // size immediately after free() therefore yields the identical block table.
    for (const BlockId kBlockId : std::ranges::reverse_view(table)) {
        std::int32_t &count = refcounts_[static_cast<std::size_t>(kBlockId)];
        count -= 1;
        if (count == 0) {
            free_list_.push_back(kBlockId);
        }
    }
    requests_.erase(kIt);
}

} // namespace kernelite
