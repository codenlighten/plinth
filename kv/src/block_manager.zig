//! Paged KV-cache management: sequences, their block tables, prefix sharing,
//! forking, and copy-on-write -- the bookkeeping vLLM's PagedAttention does,
//! as a portable library over `BlockPool`.
//!
//! A sequence's tokens are stored in fixed-size blocks of `block_size` tokens.
//! The block table maps logical block index to a physical block in the pool.
//! Logical token position `p` lives at block `table[p / block_size]`, offset
//! `p % block_size`.
//!
//! Forking shares every block by reference (beam search, parallel sampling).
//! When a sequence then writes into a block another sequence still shares,
//! copy-on-write kicks in: a private block is allocated and the manager emits
//! a `Cow{ from, to }` telling the caller to copy the KV bytes -- this library
//! tracks block *indices*, so the actual tensor copy is the caller's to do.

const std = @import("std");
const BlockPool = @import("block_pool.zig");

const BlockManager = @This();

pub const BlockId = BlockPool.BlockId;
pub const SeqId = u32;

/// A copy-on-write instruction: duplicate the KV contents of physical block
/// `from` into `to` before writing continues. Emitted when a write lands in a
/// shared block.
pub const Cow = struct { from: BlockId, to: BlockId };

const Sequence = struct {
    /// Logical block index -> physical block. Heap-stable across map growth.
    table: std.ArrayList(BlockId),
    /// Tokens currently stored.
    length: usize,
};

allocator: std.mem.Allocator,
pool: BlockPool,
block_size: u32,
sequences: std.AutoHashMapUnmanaged(SeqId, Sequence),
next_id: SeqId,

pub const Error = error{
    /// The pool has no free blocks for this request. Not fatal -- callers
    /// evict a sequence or reject the request and retry.
    OutOfBlocks,
    /// No live sequence has this id.
    UnknownSequence,
} || BlockPool.Error || std.mem.Allocator.Error;

pub fn init(allocator: std.mem.Allocator, num_blocks: usize, block_size: u32) Error!BlockManager {
    std.debug.assert(block_size > 0);
    return .{
        .allocator = allocator,
        .pool = try BlockPool.init(allocator, num_blocks),
        .block_size = block_size,
        .sequences = .empty,
        .next_id = 0,
    };
}

pub fn deinit(self: *BlockManager) void {
    var it = self.sequences.valueIterator();
    while (it.next()) |seq| seq.table.deinit(self.allocator);
    self.sequences.deinit(self.allocator);
    self.pool.deinit(self.allocator);
    self.* = undefined;
}

pub fn freeBlocks(self: *const BlockManager) usize {
    return self.pool.freeCount();
}

pub fn capacity(self: *const BlockManager) usize {
    return self.pool.capacity();
}

fn seqPtr(self: *BlockManager, id: SeqId) Error!*Sequence {
    return self.sequences.getPtr(id) orelse error.UnknownSequence;
}

/// Create an empty sequence.
pub fn createSequence(self: *BlockManager) Error!SeqId {
    const id = self.next_id;
    try self.sequences.put(self.allocator, id, .{ .table = .empty, .length = 0 });
    self.next_id += 1;
    return id;
}

pub fn sequenceLength(self: *BlockManager, id: SeqId) Error!usize {
    return (try self.seqPtr(id)).length;
}

/// Physical block count a sequence currently owns (entries in its table).
pub fn blockCount(self: *BlockManager, id: SeqId) Error!usize {
    return (try self.seqPtr(id)).table.items.len;
}

fn ceilDiv(a: usize, b: usize) usize {
    return (a + b - 1) / b;
}

/// Blocks that appending `n` tokens to sequence `id` would consume from the
/// free pool, including a copy-on-write of a shared partial last block. Lets a
/// scheduler check headroom before committing.
pub fn blocksToAppend(self: *BlockManager, id: SeqId, n: usize) Error!usize {
    if (n == 0) return 0;
    const seq = try self.seqPtr(id);
    const b = self.block_size;
    const new_blocks = ceilDiv(seq.length + n, b) - seq.table.items.len;
    const cow = try self.needsCow(seq);
    return new_blocks + @intFromBool(cow);
}

/// Whether appending `n` tokens would emit a copy-on-write. Lets a caller
/// size its Cow buffer before committing. At most one COW ever occurs per
/// append, so the answer bounds the count at 0 or 1.
pub fn willCopyOnWrite(self: *BlockManager, id: SeqId, n: usize) Error!bool {
    if (n == 0) return false;
    return self.needsCow(try self.seqPtr(id));
}

/// A write into the current partial last block would hit a block still shared
/// with another sequence.
fn needsCow(self: *BlockManager, seq: *const Sequence) Error!bool {
    if (seq.length == 0) return false;
    if (seq.length % self.block_size == 0) return false; // last block is full
    const last = seq.table.items[seq.table.items.len - 1];
    return (try self.pool.refCount(last)) > 1;
}

/// Append `n` tokens, allocating and copy-on-writing as needed. Any Cow
/// instructions are appended to `cow_out` (pass null if the caller has no
/// shared sequences and wants to assert none arise).
///
/// Atomic: if the pool lacks the blocks, nothing is mutated and
/// `error.OutOfBlocks` is returned. At most one Cow is emitted per call, since
/// a block becomes private the moment it is copied.
pub fn appendTokens(
    self: *BlockManager,
    id: SeqId,
    n: usize,
    cow_out: ?*std.ArrayList(Cow),
) Error!void {
    if (n == 0) return;
    const seq = try self.seqPtr(id);
    const b = self.block_size;

    const new_blocks = ceilDiv(seq.length + n, b) - seq.table.items.len;
    const cow = try self.needsCow(seq);
    const need = new_blocks + @intFromBool(cow);
    if (self.pool.freeCount() < need) return error.OutOfBlocks;

    // Pre-checked, so every alloc below succeeds. Copy-on-write the shared
    // last block first: give this sequence a private replacement.
    if (cow) {
        const last_idx = seq.table.items.len - 1;
        const old = seq.table.items[last_idx];
        const new = self.pool.alloc().?;
        _ = try self.pool.decRef(old); // shared, so this only drops our ref
        seq.table.items[last_idx] = new;
        if (cow_out) |out| try out.append(self.allocator, .{ .from = old, .to = new });
    }

    var i: usize = 0;
    while (i < new_blocks) : (i += 1) {
        try seq.table.append(self.allocator, self.pool.alloc().?);
    }
    seq.length += n;
}

/// Fork `parent` into a new sequence sharing all its blocks by reference.
/// Cheap: no copying, just refcount bumps. The two diverge lazily via
/// copy-on-write on the next write into a shared block.
pub fn fork(self: *BlockManager, parent: SeqId) Error!SeqId {
    const p = try self.seqPtr(parent);

    var table = try p.table.clone(self.allocator);
    errdefer table.deinit(self.allocator);
    for (table.items) |blk| try self.pool.incRef(blk);

    const child_id = self.next_id;
    try self.sequences.put(self.allocator, child_id, .{ .table = table, .length = p.length });
    self.next_id += 1;
    return child_id;
}

/// Free a sequence, dropping a reference to each of its blocks. Shared blocks
/// survive for the sequences still holding them.
pub fn freeSequence(self: *BlockManager, id: SeqId) Error!void {
    const seq = try self.seqPtr(id);
    for (seq.table.items) |blk| _ = try self.pool.decRef(blk);
    seq.table.deinit(self.allocator);
    _ = self.sequences.remove(id);
}

/// Physical location of a logical token position: which block, and the slot
/// within it. This is what a caller turns into a byte offset (see
/// `geometry.zig`) to read or write KV for that token.
pub const Slot = struct { block: BlockId, offset: u32 };

pub fn slotOf(self: *BlockManager, id: SeqId, pos: usize) Error!Slot {
    const seq = try self.seqPtr(id);
    if (pos >= seq.length) return error.OutOfRange;
    return .{
        .block = seq.table.items[pos / self.block_size],
        .offset = @intCast(pos % self.block_size),
    };
}

// -- test-only invariant check ----------------------------------------------

/// The invariant that binds the manager to the pool: every physical block's
/// refcount equals the number of block-table slots across all live sequences
/// that point at it. A missed incRef on fork, a missed decRef on free or COW,
/// a double count -- any of them breaks this. Also checks each table's length
/// matches its token count. O(total table entries); tests call it after every
/// mutation.
pub fn assertConsistent(self: *BlockManager) !void {
    const t = std.testing;
    try self.pool.assertConsistent();

    const counts = try t.allocator.alloc(u32, self.pool.capacity());
    defer t.allocator.free(counts);
    @memset(counts, 0);

    var it = self.sequences.valueIterator();
    while (it.next()) |seq| {
        try t.expectEqual(ceilDiv(seq.length, self.block_size), seq.table.items.len);
        for (seq.table.items) |blk| {
            try t.expect(blk < self.pool.capacity());
            counts[blk] += 1;
        }
    }
    for (counts, 0..) |c, blk| {
        try t.expectEqual(c, self.pool.refcounts[blk]);
    }
}

// -- tests ------------------------------------------------------------------

const testing = std.testing;

fn expectSlot(m: *BlockManager, id: SeqId, pos: usize, block: BlockId, offset: u32) !void {
    const s = try m.slotOf(id, pos);
    try testing.expectEqual(block, s.block);
    try testing.expectEqual(offset, s.offset);
}

test "append allocates a block per block_size tokens" {
    var m = try BlockManager.init(testing.allocator, 16, 4);
    defer m.deinit();

    const s = try m.createSequence();
    try m.appendTokens(s, 3, null);
    try testing.expectEqual(@as(usize, 1), try m.blockCount(s)); // 3 tokens -> 1 block
    try m.assertConsistent();

    try m.appendTokens(s, 1, null); // fills the block (4 tokens)
    try testing.expectEqual(@as(usize, 1), try m.blockCount(s));
    try m.appendTokens(s, 1, null); // spills into a second block
    try testing.expectEqual(@as(usize, 2), try m.blockCount(s));
    try testing.expectEqual(@as(usize, 5), try m.sequenceLength(s));
    try m.assertConsistent();
}

test "slot mapping follows block_size" {
    var m = try BlockManager.init(testing.allocator, 16, 4);
    defer m.deinit();
    const s = try m.createSequence();
    try m.appendTokens(s, 6, null);

    const b0 = (try m.slotOf(s, 0)).block;
    const b1 = (try m.slotOf(s, 4)).block;
    try expectSlot(&m, s, 0, b0, 0);
    try expectSlot(&m, s, 3, b0, 3);
    try expectSlot(&m, s, 4, b1, 0); // crosses into block 1
    try expectSlot(&m, s, 5, b1, 1);
}

test "append is atomic under exhaustion" {
    var m = try BlockManager.init(testing.allocator, 2, 4); // 2 blocks only
    defer m.deinit();
    const s = try m.createSequence();
    try m.appendTokens(s, 8, null); // exactly fills 2 blocks
    try testing.expectEqual(@as(usize, 0), m.freeBlocks());

    // One more token needs a 3rd block; must fail without mutating.
    try testing.expectError(error.OutOfBlocks, m.appendTokens(s, 1, null));
    try testing.expectEqual(@as(usize, 8), try m.sequenceLength(s));
    try m.assertConsistent();
}

test "fork shares blocks by reference" {
    var m = try BlockManager.init(testing.allocator, 16, 4);
    defer m.deinit();

    const parent = try m.createSequence();
    try m.appendTokens(parent, 8, null); // 2 full blocks
    const used_before = m.capacity() - m.freeBlocks();

    const child = try m.fork(parent);
    // No new blocks consumed -- the child shares the parent's.
    try testing.expectEqual(used_before, m.capacity() - m.freeBlocks());
    try testing.expectEqual(try m.sequenceLength(parent), try m.sequenceLength(child));
    // Same physical blocks.
    try testing.expectEqual((try m.slotOf(parent, 0)).block, (try m.slotOf(child, 0)).block);
    try m.assertConsistent();
}

test "writing a shared partial block triggers copy-on-write" {
    var m = try BlockManager.init(testing.allocator, 16, 4);
    defer m.deinit();

    const parent = try m.createSequence();
    try m.appendTokens(parent, 2, null); // partial block, 2/4 filled
    const shared_block = (try m.slotOf(parent, 0)).block;

    const child = try m.fork(parent); // both share that partial block

    var cows: std.ArrayList(Cow) = .empty;
    defer cows.deinit(testing.allocator);
    try m.appendTokens(child, 1, &cows); // child writes into the shared block

    // Exactly one COW, from the shared block to a fresh private one.
    try testing.expectEqual(@as(usize, 1), cows.items.len);
    try testing.expectEqual(shared_block, cows.items[0].from);
    const child_block = (try m.slotOf(child, 0)).block;
    try testing.expectEqual(cows.items[0].to, child_block);
    try testing.expect(child_block != shared_block);

    // Parent still sees the original block, unshared now.
    try testing.expectEqual(shared_block, (try m.slotOf(parent, 0)).block);
    try testing.expectEqual(@as(u32, 1), try m.pool.refCount(shared_block));
    try m.assertConsistent();
}

test "no copy-on-write when growing into a fresh block after a fork" {
    var m = try BlockManager.init(testing.allocator, 16, 4);
    defer m.deinit();

    const parent = try m.createSequence();
    try m.appendTokens(parent, 4, null); // exactly one full block
    const child = try m.fork(parent);

    // The shared block is full, so the next token opens a new private block --
    // no copy needed.
    var cows: std.ArrayList(Cow) = .empty;
    defer cows.deinit(testing.allocator);
    try m.appendTokens(child, 1, &cows);
    try testing.expectEqual(@as(usize, 0), cows.items.len);
    try m.assertConsistent();
}

test "freeing a sequence returns only its unshared blocks" {
    var m = try BlockManager.init(testing.allocator, 16, 4);
    defer m.deinit();

    const parent = try m.createSequence();
    try m.appendTokens(parent, 8, null);
    const child = try m.fork(parent);
    const free_after_fork = m.freeBlocks();

    try m.freeSequence(child);
    // Blocks were shared, so freeing the child returns nothing to the pool.
    try testing.expectEqual(free_after_fork, m.freeBlocks());
    try m.assertConsistent();

    try m.freeSequence(parent);
    try testing.expectEqual(m.capacity(), m.freeBlocks()); // all back
    try m.assertConsistent();
}

test "unknown sequence id errors" {
    var m = try BlockManager.init(testing.allocator, 4, 4);
    defer m.deinit();
    try testing.expectError(error.UnknownSequence, m.sequenceLength(999));
    try testing.expectError(error.UnknownSequence, m.appendTokens(999, 1, null));
    try testing.expectError(error.UnknownSequence, m.fork(999));
}

test "randomized create/append/fork/free preserves every invariant" {
    // The strong check: after each op, pool consistency plus refcount ==
    // number of table slots pointing at each block, across all sequences.
    // Any refcount bug in fork/COW/free breaks it immediately.
    var m = try BlockManager.init(testing.allocator, 64, 4);
    defer m.deinit();

    var prng = std.Random.DefaultPrng.init(0x5EED_0C0FFEE);
    const rand = prng.random();

    var live: std.ArrayList(SeqId) = .empty;
    defer live.deinit(testing.allocator);

    var cows: std.ArrayList(Cow) = .empty;
    defer cows.deinit(testing.allocator);

    for (0..4000) |_| {
        switch (rand.enumValue(enum { create, append, fork, free })) {
            .create => try live.append(testing.allocator, try m.createSequence()),
            .append => if (live.items.len > 0) {
                const id = live.items[rand.uintLessThan(usize, live.items.len)];
                const n = rand.uintLessThan(usize, 10) + 1;
                cows.clearRetainingCapacity();
                m.appendTokens(id, n, &cows) catch |err| {
                    try testing.expect(err == error.OutOfBlocks);
                };
            },
            .fork => if (live.items.len > 0) {
                const id = live.items[rand.uintLessThan(usize, live.items.len)];
                try live.append(testing.allocator, try m.fork(id));
            },
            .free => if (live.items.len > 0) {
                const i = rand.uintLessThan(usize, live.items.len);
                try m.freeSequence(live.swapRemove(i));
            },
        }
        try m.assertConsistent();
    }
}
