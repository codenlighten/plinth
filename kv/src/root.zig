//! plinth-kv — paged KV-cache block management.
//!
//! The bookkeeping under an LLM serving stack: fixed-size cache blocks,
//! reference-counted for cheap prefix sharing and forking, with copy-on-write
//! when a shared block is written. Manages block *indices*; the KV tensors
//! live wherever the caller keeps them, and `Geometry` maps a block to a byte
//! range there.
//!
//! ```zig
//! var mgr = try plinth_kv.BlockManager.init(allocator, num_blocks, block_size);
//! defer mgr.deinit();
//!
//! const seq = try mgr.createSequence();
//! try mgr.appendTokens(seq, prompt_len, null);
//! const beam = try mgr.fork(seq);            // shares blocks, no copy
//!
//! var cows: std.ArrayList(plinth_kv.Cow) = .empty;
//! defer cows.deinit(allocator);
//! try mgr.appendTokens(beam, 1, &cows);      // may emit a copy-on-write
//! for (cows.items) |cow| copyKvBlock(cow.from, cow.to);
//! ```

const std = @import("std");

pub const BlockPool = @import("block_pool.zig");
pub const BlockManager = @import("block_manager.zig");
pub const Geometry = @import("geometry.zig");

pub const BlockId = BlockManager.BlockId;
pub const SeqId = BlockManager.SeqId;
pub const Cow = BlockManager.Cow;
pub const Slot = BlockManager.Slot;

test {
    _ = BlockPool;
    _ = BlockManager;
    _ = Geometry;
    _ = @import("model_test.zig");
}
