//! A reference-counted pool of fixed-size KV-cache blocks.
//!
//! This manages block *bookkeeping*, not the KV bytes themselves: it hands out
//! physical block indices and tracks how many sequences reference each one.
//! The actual key/value tensors live wherever the caller keeps them (GPU,
//! host arena, ...); `geometry.zig` maps a block index to a byte range there.
//!
//! Reference counting is what makes prefix sharing and forking cheap: two
//! sequences with a common prompt point at the same physical blocks, and a
//! block returns to the free list only when its last referrer lets go.
//!
//! The invariant that ties it together, checked by `assertConsistent` in
//! tests after every mutation: a block sits in the free list exactly when its
//! refcount is zero, and the free list holds no duplicates.

const std = @import("std");

const BlockPool = @This();

/// Physical block index. `none` is the null sentinel for block-table slots.
pub const BlockId = u32;
pub const none: BlockId = std.math.maxInt(BlockId);

/// Per-block reference count. u32 allows a block shared by far more sequences
/// than any real workload while keeping overflow a non-concern in practice
/// (incRef still checks it).
refcounts: []u32,
/// Free indices, used as a stack: `free[0..free_count]` are available.
free: []BlockId,
free_count: usize,

pub const Error = error{
    /// A block id was >= capacity.
    OutOfRange,
    /// incRef/decRef on a block whose refcount is zero (not allocated).
    NotAllocated,
    /// Refcount would overflow -- pathological sharing.
    RefcountOverflow,
} || std.mem.Allocator.Error;

pub fn init(allocator: std.mem.Allocator, num_blocks: usize) std.mem.Allocator.Error!BlockPool {
    const refcounts = try allocator.alloc(u32, num_blocks);
    errdefer allocator.free(refcounts);
    @memset(refcounts, 0);

    const free = try allocator.alloc(BlockId, num_blocks);
    // Free stack seeded with every block. Descending so the first alloc hands
    // out block 0, which just makes traces easier to read.
    for (free, 0..) |*slot, i| slot.* = @intCast(num_blocks - 1 - i);

    return .{ .refcounts = refcounts, .free = free, .free_count = num_blocks };
}

pub fn deinit(self: *BlockPool, allocator: std.mem.Allocator) void {
    allocator.free(self.refcounts);
    allocator.free(self.free);
    self.* = undefined;
}

pub fn capacity(self: *const BlockPool) usize {
    return self.refcounts.len;
}

pub fn freeCount(self: *const BlockPool) usize {
    return self.free_count;
}

pub fn allocatedCount(self: *const BlockPool) usize {
    return self.capacity() - self.free_count;
}

/// Take a free block, refcount 1. Null when the pool is exhausted -- callers
/// treat this as backpressure (evict or reject a request), never a crash.
pub fn alloc(self: *BlockPool) ?BlockId {
    if (self.free_count == 0) return null;
    self.free_count -= 1;
    const id = self.free[self.free_count];
    std.debug.assert(self.refcounts[id] == 0);
    self.refcounts[id] = 1;
    return id;
}

pub fn refCount(self: *const BlockPool, id: BlockId) Error!u32 {
    if (id >= self.capacity()) return error.OutOfRange;
    return self.refcounts[id];
}

/// Add a reference (another sequence now shares this block).
pub fn incRef(self: *BlockPool, id: BlockId) Error!void {
    if (id >= self.capacity()) return error.OutOfRange;
    if (self.refcounts[id] == 0) return error.NotAllocated;
    if (self.refcounts[id] == std.math.maxInt(u32)) return error.RefcountOverflow;
    self.refcounts[id] += 1;
}

/// Drop a reference. Returns true if this freed the block (refcount hit zero
/// and it went back on the free list).
pub fn decRef(self: *BlockPool, id: BlockId) Error!bool {
    if (id >= self.capacity()) return error.OutOfRange;
    if (self.refcounts[id] == 0) return error.NotAllocated;
    self.refcounts[id] -= 1;
    if (self.refcounts[id] != 0) return false;
    self.free[self.free_count] = id;
    self.free_count += 1;
    return true;
}

// -- test-only invariant check ----------------------------------------------

/// Verify the core invariant: a block is free iff its refcount is zero, and
/// the free list is a set (no duplicates, all in range). O(capacity); tests
/// call it after every mutation.
pub fn assertConsistent(self: *const BlockPool) !void {
    const t = std.testing;
    var in_free = try t.allocator.alloc(bool, self.capacity());
    defer t.allocator.free(in_free);
    @memset(in_free, false);

    try t.expect(self.free_count <= self.capacity());
    for (self.free[0..self.free_count]) |id| {
        try t.expect(id < self.capacity());
        try t.expect(!in_free[id]); // no duplicate in the free stack
        in_free[id] = true;
        try t.expectEqual(@as(u32, 0), self.refcounts[id]);
    }
    // Every block not on the free stack must be allocated (refcount > 0).
    for (self.refcounts, 0..) |rc, id| {
        if (!in_free[id]) try t.expect(rc > 0);
    }
}

// -- tests ------------------------------------------------------------------

const testing = std.testing;

test "fresh pool is entirely free" {
    var p = try BlockPool.init(testing.allocator, 8);
    defer p.deinit(testing.allocator);
    try testing.expectEqual(@as(usize, 8), p.capacity());
    try testing.expectEqual(@as(usize, 8), p.freeCount());
    try testing.expectEqual(@as(usize, 0), p.allocatedCount());
    try p.assertConsistent();
}

test "alloc draws down the free list, decRef returns blocks" {
    var p = try BlockPool.init(testing.allocator, 3);
    defer p.deinit(testing.allocator);

    const a = p.alloc().?;
    const b = p.alloc().?;
    try testing.expect(a != b);
    try testing.expectEqual(@as(usize, 1), p.freeCount());
    try p.assertConsistent();

    try testing.expectEqual(true, try p.decRef(a));
    try testing.expectEqual(@as(usize, 2), p.freeCount());
    try p.assertConsistent();
}

test "exhaustion returns null, not a crash" {
    var p = try BlockPool.init(testing.allocator, 2);
    defer p.deinit(testing.allocator);
    _ = p.alloc().?;
    _ = p.alloc().?;
    try testing.expectEqual(@as(?BlockId, null), p.alloc());
    try p.assertConsistent();
}

test "shared block frees only on the last decRef" {
    var p = try BlockPool.init(testing.allocator, 4);
    defer p.deinit(testing.allocator);

    const id = p.alloc().?; // refcount 1
    try p.incRef(id); // 2
    try p.incRef(id); // 3
    try testing.expectEqual(@as(u32, 3), try p.refCount(id));

    try testing.expectEqual(false, try p.decRef(id)); // 2
    try testing.expectEqual(false, try p.decRef(id)); // 1
    try testing.expectEqual(@as(usize, 3), p.freeCount()); // still held
    try testing.expectEqual(true, try p.decRef(id)); // 0 -> freed
    try testing.expectEqual(@as(usize, 4), p.freeCount());
    try p.assertConsistent();
}

test "operations on invalid or freed blocks error" {
    var p = try BlockPool.init(testing.allocator, 2);
    defer p.deinit(testing.allocator);

    try testing.expectError(error.OutOfRange, p.incRef(99));
    try testing.expectError(error.OutOfRange, p.refCount(99));

    const id = p.alloc().?;
    _ = try p.decRef(id); // now free
    // A freed block cannot be referenced again without a fresh alloc.
    try testing.expectError(error.NotAllocated, p.incRef(id));
    try testing.expectError(error.NotAllocated, p.decRef(id));
}

test "a freed block is reused, keeping capacity fixed" {
    var p = try BlockPool.init(testing.allocator, 2);
    defer p.deinit(testing.allocator);

    const a = p.alloc().?;
    _ = p.alloc().?;
    _ = try p.decRef(a);
    const c = p.alloc().?; // must reuse a's slot
    try testing.expectEqual(a, c);
    try testing.expectEqual(@as(usize, 0), p.freeCount());
    try p.assertConsistent();
}

test "randomized alloc/inc/dec keeps the invariant" {
    // Every operation is followed by a consistency check, so any bookkeeping
    // slip (double free, stale refcount, leaked block) trips immediately.
    var p = try BlockPool.init(testing.allocator, 16);
    defer p.deinit(testing.allocator);

    var prng = std.Random.DefaultPrng.init(0xB10C);
    const rand = prng.random();

    var live: std.ArrayList(BlockId) = .empty;
    defer live.deinit(testing.allocator);

    for (0..5000) |_| {
        switch (rand.enumValue(enum { alloc, inc, dec })) {
            .alloc => if (p.alloc()) |id| try live.append(testing.allocator, id),
            .inc => if (live.items.len > 0) {
                const id = live.items[rand.uintLessThan(usize, live.items.len)];
                try p.incRef(id);
                try live.append(testing.allocator, id); // track the extra ref
            },
            .dec => if (live.items.len > 0) {
                const i = rand.uintLessThan(usize, live.items.len);
                _ = try p.decRef(live.swapRemove(i));
            },
        }
        try p.assertConsistent();
    }
}
