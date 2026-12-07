#include "kernelite/block_manager.h"

#include <cstdint>
#include <gtest/gtest.h>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace kernelite {

// Test-only friend struct declared in block_manager.h. Used exclusively to inject
// state corruption and verify that BlockManager::check_invariants() detects it.
struct BlockManagerTestPeer {
    static void push_duplicate_free_block(BlockManager &bm, BlockId id) {
        bm.free_list_.push_back(id);
    }

    static void set_refcount(BlockManager &bm, BlockId id, std::int32_t value) {
        bm.refcounts_[static_cast<std::size_t>(id)] = value;
    }

    static void truncate_block_table(BlockManager &bm, RequestId id) {
        bm.requests_.at(id).block_table.pop_back();
    }
};

namespace {

// Helper to compare a std::span<const BlockId> with an expected std::vector<BlockId>.
void expect_table_eq(std::span<const BlockId> actual, const std::vector<BlockId> &expected) {
    ASSERT_EQ(actual.size(), expected.size());
    for (std::size_t i = 0; i < expected.size(); ++i) {
        EXPECT_EQ(actual[i], expected[i]) << "Mismatch at block_table index " << i;
    }
}

void expect_stats_eq(const BlockManagerStats &actual, const BlockManagerStats &expected) {
    EXPECT_EQ(actual.total_blocks, expected.total_blocks);
    EXPECT_EQ(actual.free_blocks, expected.free_blocks);
    EXPECT_EQ(actual.used_blocks, expected.used_blocks);
    EXPECT_EQ(actual.num_requests, expected.num_requests);
    EXPECT_EQ(actual.tokens_stored, expected.tokens_stored);
    EXPECT_EQ(actual.slots_reserved, expected.slots_reserved);
    EXPECT_EQ(actual.internal_waste_slots, expected.internal_waste_slots);
}

TEST(BlockManagerTest, ConstructionValidInitialStateAndInvalidConfigs) {
    // Arrange & Act: construct a valid BlockManager with a non-zero watermark.
    const BlockManager bm({.total_blocks = 8, .block_size = 16, .watermark_blocks = 2});

    // Assert: initial pool state is completely free and invariants hold.
    EXPECT_EQ(bm.total_blocks(), 8);
    EXPECT_EQ(bm.block_size(), 16);
    EXPECT_EQ(bm.watermark_blocks(), 2);
    EXPECT_EQ(bm.num_free_blocks(), 8);
    EXPECT_EQ(bm.num_used_blocks(), 0);
    EXPECT_EQ(bm.num_requests(), 0);
    EXPECT_FALSE(bm.has_request(1));
    expect_stats_eq(bm.stats(), BlockManagerStats{
                                    .total_blocks = 8,
                                    .free_blocks = 8,
                                    .used_blocks = 0,
                                    .num_requests = 0,
                                    .tokens_stored = 0,
                                    .slots_reserved = 0,
                                    .internal_waste_slots = 0,
                                });
    EXPECT_EQ(bm.check_invariants(), std::nullopt);

    // Assert: every invalid configuration throws BlockManagerError.
    EXPECT_THROW(BlockManager({.total_blocks = 0, .block_size = 16}), BlockManagerError);
    EXPECT_THROW(BlockManager({.total_blocks = -1, .block_size = 16}), BlockManagerError);
    EXPECT_THROW(BlockManager({.total_blocks = 8, .block_size = 0}), BlockManagerError);
    EXPECT_THROW(BlockManager({.total_blocks = 8, .block_size = -4}), BlockManagerError);
    EXPECT_THROW(BlockManager({.total_blocks = 8, .block_size = 16, .watermark_blocks = -1}),
                 BlockManagerError);
    EXPECT_THROW(BlockManager({.total_blocks = 8, .block_size = 16, .watermark_blocks = 8}),
                 BlockManagerError);
    EXPECT_THROW(BlockManager({.total_blocks = 8, .block_size = 16, .watermark_blocks = 9}),
                 BlockManagerError);
}

TEST(BlockManagerTest, BlocksNeededCeilingDivisionAndValidation) {
    // Arrange
    const BlockManager bm({.total_blocks = 10, .block_size = 16});

    // Act & Assert: boundary cases around multiples of block_size = 16.
    EXPECT_EQ(bm.blocks_needed(0), 0);
    EXPECT_EQ(bm.blocks_needed(1), 1);
    EXPECT_EQ(bm.blocks_needed(16), 1);
    EXPECT_EQ(bm.blocks_needed(17), 2);
    EXPECT_EQ(bm.blocks_needed(32), 2);
    EXPECT_EQ(bm.blocks_needed(33), 3);

    EXPECT_THROW(static_cast<void>(bm.blocks_needed(-1)), BlockManagerError);
    EXPECT_THROW(static_cast<void>(bm.blocks_needed(-100)), BlockManagerError);
}

TEST(BlockManagerTest, AllocateExactTablesAndDisjointRequests) {
    // Arrange & Act & Assert: exact block tables for 1, 16, and 17 tokens.
    {
        BlockManager bm({.total_blocks = 6, .block_size = 16});
        bm.allocate(1, 1);
        EXPECT_EQ(bm.check_invariants(), std::nullopt);
        expect_table_eq(bm.block_table(1), {0});
    }
    {
        BlockManager bm({.total_blocks = 6, .block_size = 16});
        bm.allocate(1, 16);
        EXPECT_EQ(bm.check_invariants(), std::nullopt);
        expect_table_eq(bm.block_table(1), {0});
    }
    {
        BlockManager bm({.total_blocks = 6, .block_size = 16});
        bm.allocate(1, 17);
        EXPECT_EQ(bm.check_invariants(), std::nullopt);
        expect_table_eq(bm.block_table(1), {0, 1});

        // Two requests receive consecutive disjoint blocks.
        bm.allocate(2, 10);
        EXPECT_EQ(bm.check_invariants(), std::nullopt);
        expect_table_eq(bm.block_table(2), {2});
    }
}

TEST(BlockManagerTest, AllocateErrorCasesAndStrongExceptionGuarantee) {
    // Arrange
    BlockManager bm({.total_blocks = 3, .block_size = 16});
    bm.allocate(10, 17); // Uses 2 blocks ([0, 1]), leaving 1 free block.
    EXPECT_EQ(bm.check_invariants(), std::nullopt);

    const BlockManagerStats stats_before = bm.stats();
    const std::vector<BlockId> table_before{bm.block_table(10).begin(), bm.block_table(10).end()};

    // Act & Assert: duplicate id, non-positive token counts, and insufficient blocks throw
    // and leave existing state completely unchanged.
    EXPECT_THROW(bm.allocate(10, 1), BlockManagerError);
    EXPECT_EQ(bm.check_invariants(), std::nullopt);

    EXPECT_THROW(bm.allocate(20, 0), BlockManagerError);
    EXPECT_EQ(bm.check_invariants(), std::nullopt);

    EXPECT_THROW(bm.allocate(20, -5), BlockManagerError);
    EXPECT_EQ(bm.check_invariants(), std::nullopt);

    // Requesting 2 blocks (17 tokens) when only 1 block is free must fail atomically.
    EXPECT_THROW(bm.allocate(20, 17), BlockManagerError);
    EXPECT_EQ(bm.check_invariants(), std::nullopt);
    EXPECT_FALSE(bm.has_request(20));
    expect_stats_eq(bm.stats(), stats_before);
    expect_table_eq(bm.block_table(10), table_before);
}

TEST(BlockManagerTest, WatermarkReservesAdmissionHeadroomOnly) {
    // Arrange: 10 total blocks with 2 reserved as watermark -> 8 blocks available for new
    // admission.
    BlockManager bm({.total_blocks = 10, .block_size = 16, .watermark_blocks = 2});

    // Act & Assert: can_allocate enforces watermark and rejects non-positive token counts.
    EXPECT_TRUE(bm.can_allocate(8 * 16));
    EXPECT_FALSE(bm.can_allocate(8 * 16 + 1));
    EXPECT_THROW(static_cast<void>(bm.can_allocate(0)), BlockManagerError);
    EXPECT_THROW(static_cast<void>(bm.can_allocate(-1)), BlockManagerError);

    // allocate() itself ignores the watermark when called directly.
    bm.allocate(1, 9 * 16);
    EXPECT_EQ(bm.check_invariants(), std::nullopt);
    EXPECT_EQ(bm.num_free_blocks(), 1);
    EXPECT_FALSE(bm.can_allocate(1));
}

TEST(BlockManagerTest, AppendSlotBoundariesAndNonZeroBlockIds) {
    // Arrange: req 1 takes block 0, req 2 starts at block 1 with 15 tokens.
    BlockManager bm({.total_blocks = 6, .block_size = 16});
    bm.allocate(1, 1);
    EXPECT_EQ(bm.check_invariants(), std::nullopt);
    bm.allocate(2, 15);
    EXPECT_EQ(bm.check_invariants(), std::nullopt);
    expect_table_eq(bm.block_table(2), {1});

    // Act 1: 16th token (index 15) fits in block 1 -> slot 1 * 16 + 15 = 31.
    const SlotIndex slot_in_same_block = bm.append_slot(2);
    EXPECT_EQ(bm.check_invariants(), std::nullopt);

    // Assert 1
    EXPECT_EQ(slot_in_same_block, 1 * 16 + 15);
    EXPECT_EQ(bm.num_tokens(2), 16);
    expect_table_eq(bm.block_table(2), {1});

    // Act 2: 17th token requires allocating block 2 -> slot 2 * 16 + 0 = 32.
    const SlotIndex slot_in_new_block = bm.append_slot(2);
    EXPECT_EQ(bm.check_invariants(), std::nullopt);

    // Assert 2
    EXPECT_EQ(slot_in_new_block, 2 * 16 + 0);
    EXPECT_EQ(bm.num_tokens(2), 17);
    expect_table_eq(bm.block_table(2), {1, 2});
}

TEST(BlockManagerTest, CanAppendSlotWithFullPoolAndWatermarkReserve) {
    // Arrange: pool of 3 blocks, watermark 1; req 1 holds 1 block (15 tokens),
    // req 2 holds 1 block (16 tokens), leaving 1 block inside the watermark reserve.
    BlockManager bm({.total_blocks = 3, .block_size = 16, .watermark_blocks = 1});
    bm.allocate(1, 15);
    EXPECT_EQ(bm.check_invariants(), std::nullopt);
    bm.allocate(2, 16);
    EXPECT_EQ(bm.check_invariants(), std::nullopt);
    ASSERT_EQ(bm.num_free_blocks(), 1);

    // Act & Assert: running req 2 may consume the watermark-reserved block to grow.
    EXPECT_TRUE(bm.can_append_slot(2));
    const SlotIndex slot_from_watermark = bm.append_slot(2);
    EXPECT_EQ(bm.check_invariants(), std::nullopt);
    EXPECT_EQ(slot_from_watermark, 2 * 16 + 0);
    ASSERT_EQ(bm.num_free_blocks(), 0);

    // With 0 free blocks, req 1 still has room in its last block (15 < 16), so it can append once.
    EXPECT_TRUE(bm.can_append_slot(1));
    EXPECT_EQ(bm.append_slot(1), 0 * 16 + 15);
    EXPECT_EQ(bm.check_invariants(), std::nullopt);

    // Now req 1's last block is full (16 tokens) and 0 blocks remain free.
    EXPECT_FALSE(bm.can_append_slot(1));
    const BlockManagerStats stats_before = bm.stats();
    const std::vector<BlockId> table_before{bm.block_table(1).begin(), bm.block_table(1).end()};

    EXPECT_THROW(static_cast<void>(bm.append_slot(1)), BlockManagerError);
    EXPECT_EQ(bm.check_invariants(), std::nullopt);
    EXPECT_EQ(bm.num_tokens(1), 16);
    expect_stats_eq(bm.stats(), stats_before);
    expect_table_eq(bm.block_table(1), table_before);
}

TEST(BlockManagerTest, FreeReturnsBlocksLifoAndRejectsUnknownOrDoubleFree) {
    // Arrange
    BlockManager bm({.total_blocks = 5, .block_size = 16});
    bm.allocate(1, 17); // [0, 1]
    EXPECT_EQ(bm.check_invariants(), std::nullopt);
    bm.allocate(2, 1); // [2]
    EXPECT_EQ(bm.check_invariants(), std::nullopt);
    const std::vector<BlockId> original_table{bm.block_table(1).begin(), bm.block_table(1).end()};

    // Act: free req 1; reverse push restores 0 above 1 on the stack.
    bm.free(1);
    EXPECT_EQ(bm.check_invariants(), std::nullopt);

    // Assert: req 1 is gone and blocks returned.
    EXPECT_FALSE(bm.has_request(1));
    EXPECT_EQ(bm.num_requests(), 1);
    EXPECT_EQ(bm.num_used_blocks(), 1);
    EXPECT_EQ(bm.num_free_blocks(), 4);

    // Re-allocating the same size immediately returns the identical block table.
    bm.allocate(3, 17);
    EXPECT_EQ(bm.check_invariants(), std::nullopt);
    expect_table_eq(bm.block_table(3), original_table);

    // Unknown id and double free throw.
    EXPECT_THROW(bm.free(999), BlockManagerError);
    EXPECT_EQ(bm.check_invariants(), std::nullopt);
    bm.free(3);
    EXPECT_EQ(bm.check_invariants(), std::nullopt);
    EXPECT_THROW(bm.free(3), BlockManagerError);
    EXPECT_EQ(bm.check_invariants(), std::nullopt);
}

TEST(BlockManagerTest, FragmentationFreeNonContiguousBlocksCombineForTwoBlockRequest) {
    // Arrange: 4 blocks total, filled by 4 single-block requests ([0], [1], [2], [3]).
    BlockManager bm({.total_blocks = 4, .block_size = 16});
    bm.allocate(1, 16);
    EXPECT_EQ(bm.check_invariants(), std::nullopt);
    bm.allocate(2, 16);
    EXPECT_EQ(bm.check_invariants(), std::nullopt);
    bm.allocate(3, 16);
    EXPECT_EQ(bm.check_invariants(), std::nullopt);
    bm.allocate(4, 16);
    EXPECT_EQ(bm.check_invariants(), std::nullopt);
    ASSERT_EQ(bm.num_free_blocks(), 0);

    // Act: free the 1st (block 0) and 3rd (block 2) requests, leaving blocks 1 and 3 busy.
    bm.free(1);
    EXPECT_EQ(bm.check_invariants(), std::nullopt);
    bm.free(3);
    EXPECT_EQ(bm.check_invariants(), std::nullopt);

    // A 2-block (32-token) request succeeds by stitching non-contiguous blocks [2, 0].
    bm.allocate(5, 32);
    EXPECT_EQ(bm.check_invariants(), std::nullopt);

    // Assert
    expect_table_eq(bm.block_table(5), {2, 0});
    EXPECT_EQ(bm.num_free_blocks(), 0);
}

TEST(BlockManagerTest, StatsCountsInternalWasteCorrectly) {
    // Arrange
    BlockManager bm({.total_blocks = 8, .block_size = 16});

    // Act: allocate 1, 16, and 17 tokens -> 1 + 1 + 2 = 4 blocks = 64 reserved slots.
    bm.allocate(1, 1);
    EXPECT_EQ(bm.check_invariants(), std::nullopt);
    bm.allocate(2, 16);
    EXPECT_EQ(bm.check_invariants(), std::nullopt);
    bm.allocate(3, 17);
    EXPECT_EQ(bm.check_invariants(), std::nullopt);

    // Assert
    expect_stats_eq(bm.stats(), BlockManagerStats{
                                    .total_blocks = 8,
                                    .free_blocks = 4,
                                    .used_blocks = 4,
                                    .num_requests = 3,
                                    .tokens_stored = 34,
                                    .slots_reserved = 64,
                                    .internal_waste_slots = 30,
                                });
}

TEST(BlockManagerTest, UnknownRequestAccessorsThrowAndBlockTableSpanMatches) {
    // Arrange
    BlockManager bm({.total_blocks = 4, .block_size = 16});
    bm.allocate(7, 20);
    EXPECT_EQ(bm.check_invariants(), std::nullopt);

    // Act
    const std::span<const BlockId> span = bm.block_table(7);

    // Assert
    expect_table_eq(span, {0, 1});
    EXPECT_THROW(static_cast<void>(bm.can_append_slot(42)), BlockManagerError);
    EXPECT_THROW(static_cast<void>(bm.num_tokens(42)), BlockManagerError);
    EXPECT_THROW(static_cast<void>(bm.block_table(42)), BlockManagerError);
}

TEST(BlockManagerTest, DeterminismAndCopyability) {
    // Arrange
    auto run_script = [](BlockManager &bm) {
        bm.allocate(10, 17);
        EXPECT_EQ(bm.check_invariants(), std::nullopt);
        bm.allocate(20, 5);
        EXPECT_EQ(bm.check_invariants(), std::nullopt);
        static_cast<void>(bm.append_slot(20));
        EXPECT_EQ(bm.check_invariants(), std::nullopt);
        bm.free(10);
        EXPECT_EQ(bm.check_invariants(), std::nullopt);
        bm.allocate(30, 32);
        EXPECT_EQ(bm.check_invariants(), std::nullopt);
    };

    BlockManager first({.total_blocks = 8, .block_size = 16});
    BlockManager second({.total_blocks = 8, .block_size = 16});

    // Act
    run_script(first);
    run_script(second);

    // Assert: identical block tables and stats across independent runs.
    expect_table_eq(first.block_table(20), {2});
    expect_table_eq(second.block_table(20), {2});
    expect_table_eq(first.block_table(30), {0, 1});
    expect_table_eq(second.block_table(30), {0, 1});
    expect_stats_eq(first.stats(), second.stats());

    // Copyability check: mutating a copy leaves the original untouched.
    BlockManager copy = first;
    copy.free(20);
    EXPECT_EQ(copy.check_invariants(), std::nullopt);
    EXPECT_TRUE(first.has_request(20));
    EXPECT_FALSE(copy.has_request(20));
}

TEST(BlockManagerTest, CheckInvariantsDetectsInjectedCorruptions) {
    // 1. Duplicate id in the free list -> violates I1.
    {
        BlockManager bm({.total_blocks = 4, .block_size = 16});
        BlockManagerTestPeer::push_duplicate_free_block(bm, 0);
        const std::optional<std::string> msg = bm.check_invariants();
        ASSERT_TRUE(msg.has_value());
        EXPECT_NE(msg->find("I1"), std::string::npos) << *msg;
    }

    // 2. Wrong refcount on an allocated block -> violates I3.
    {
        BlockManager bm({.total_blocks = 4, .block_size = 16});
        bm.allocate(1, 1);
        EXPECT_EQ(bm.check_invariants(), std::nullopt);
        BlockManagerTestPeer::set_refcount(bm, 0, 2);
        const std::optional<std::string> msg = bm.check_invariants();
        ASSERT_TRUE(msg.has_value());
        EXPECT_NE(msg->find("I3"), std::string::npos) << *msg;
    }

    // 3. A block that is both on the free list and referenced by a request -> violates I1.
    {
        BlockManager bm({.total_blocks = 4, .block_size = 16});
        bm.allocate(1, 1); // References block 0.
        EXPECT_EQ(bm.check_invariants(), std::nullopt);
        BlockManagerTestPeer::push_duplicate_free_block(bm, 0);
        const std::optional<std::string> msg = bm.check_invariants();
        ASSERT_TRUE(msg.has_value());
        EXPECT_NE(msg->find("I1"), std::string::npos) << *msg;
    }

    // 4. Truncated block table -> violates I4.
    {
        BlockManager bm({.total_blocks = 4, .block_size = 16});
        bm.allocate(1, 17); // Expects 2 blocks.
        EXPECT_EQ(bm.check_invariants(), std::nullopt);
        BlockManagerTestPeer::truncate_block_table(bm, 1);
        const std::optional<std::string> msg = bm.check_invariants();
        ASSERT_TRUE(msg.has_value());
        EXPECT_NE(msg->find("I4"), std::string::npos) << *msg;
    }
}

} // namespace
} // namespace kernelite
