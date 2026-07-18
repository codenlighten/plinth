//! C ABI for plinth-kv.
//!
//! Wraps BlockManager: create sequences, append tokens (with copy-on-write
//! instructions returned into a caller buffer), fork, free, and query slot and
//! byte-offset geometry.
//!
//! Conventions match the other plinth libraries: fallible calls return a
//! status, out-params are written only on OK, and null pointers return an
//! error rather than crashing.

const std = @import("std");
const BlockManager = @import("block_manager.zig");
const Geometry = @import("geometry.zig");

const allocator = std.heap.c_allocator;

pub const Status = enum(c_int) {
    ok = 0,
    null_argument = 1,
    out_of_memory = 2,
    /// The pool has no free blocks for this append. Retryable after eviction.
    out_of_blocks = 3,
    /// No live sequence has this id.
    unknown_sequence = 4,
    /// A position or index was out of range.
    out_of_range = 5,
    /// Geometry dimensions were zero or a size computation overflowed.
    invalid_geometry = 6,
    /// The caller's copy-on-write buffer was too small; required count
    /// reported. Retry with a bigger buffer.
    cow_buffer_too_small = 7,
    /// An internal invariant was violated (a bug in this library).
    internal = 8,
};

fn statusOf(err: anyerror) Status {
    return switch (err) {
        error.OutOfMemory => .out_of_memory,
        error.OutOfBlocks => .out_of_blocks,
        error.UnknownSequence => .unknown_sequence,
        error.OutOfRange => .out_of_range,
        error.InvalidGeometry => .invalid_geometry,
        error.NotAllocated, error.RefcountOverflow => .internal,
        else => .internal,
    };
}

/// A copy-on-write instruction for C: copy KV block `from` to `to`.
pub const Cow = extern struct { from: u32, to: u32 };

/// A physical slot: which block and the token offset within it.
pub const Slot = extern struct { block: u32, offset: u32 };

const Handle = BlockManager;

export fn plinth_kv_status_message(status: Status) [*:0]const u8 {
    return switch (status) {
        .ok => "ok",
        .null_argument => "null argument",
        .out_of_memory => "out of memory",
        .out_of_blocks => "no free KV blocks; evict a sequence and retry",
        .unknown_sequence => "no such sequence id",
        .out_of_range => "position or index out of range",
        .invalid_geometry => "invalid cache geometry",
        .cow_buffer_too_small => "copy-on-write buffer too small; required count reported",
        .internal => "internal invariant violation",
    };
}

/// Create a block manager over `num_blocks` blocks of `block_size` tokens.
export fn plinth_kv_open(num_blocks: usize, block_size: u32, out: ?**Handle) Status {
    const out_ptr = out orelse return .null_argument;
    if (block_size == 0) return .invalid_geometry;

    const h = allocator.create(Handle) catch return .out_of_memory;
    errdefer allocator.destroy(h);
    h.* = BlockManager.init(allocator, num_blocks, block_size) catch |err| {
        allocator.destroy(h);
        return statusOf(err);
    };
    out_ptr.* = h;
    return .ok;
}

export fn plinth_kv_free(handle: ?*Handle) void {
    const h = handle orelse return;
    h.deinit();
    allocator.destroy(h);
}

export fn plinth_kv_capacity(handle: ?*const Handle) usize {
    const h = handle orelse return 0;
    return h.capacity();
}

export fn plinth_kv_free_blocks(handle: ?*const Handle) usize {
    const h = handle orelse return 0;
    return h.pool.freeCount();
}

export fn plinth_kv_create_sequence(handle: ?*Handle, out_seq: ?*u32) Status {
    const h = handle orelse return .null_argument;
    const sp = out_seq orelse return .null_argument;
    sp.* = h.createSequence() catch |err| return statusOf(err);
    return .ok;
}

export fn plinth_kv_sequence_length(handle: ?*Handle, seq: u32, out_len: ?*usize) Status {
    const h = handle orelse return .null_argument;
    const lp = out_len orelse return .null_argument;
    lp.* = h.sequenceLength(seq) catch |err| return statusOf(err);
    return .ok;
}

/// Blocks appending `n` tokens would consume, so a scheduler can check
/// headroom before committing.
export fn plinth_kv_blocks_to_append(handle: ?*Handle, seq: u32, n: usize, out: ?*usize) Status {
    const h = handle orelse return .null_argument;
    const op = out orelse return .null_argument;
    op.* = h.blocksToAppend(seq, n) catch |err| return statusOf(err);
    return .ok;
}

/// Append `n` tokens to `seq`. Any copy-on-write instructions are written to
/// `cow_buf` (up to `cow_cap`), with the number produced in `*cow_len`.
///
/// If the COW buffer is too small, nothing is mutated and
/// `cow_buffer_too_small` is returned with the required count in `*cow_len`.
/// At most one COW arises per call, so a `cow_cap` of 1 always suffices; the
/// buffer is offered for callers that prefer a fixed pattern.
export fn plinth_kv_append_tokens(
    handle: ?*Handle,
    seq: u32,
    n: usize,
    cow_buf: ?[*]Cow,
    cow_cap: usize,
    cow_len: ?*usize,
) Status {
    const h = handle orelse return .null_argument;
    const lp = cow_len orelse return .null_argument;

    // Decide the COW buffer need *before* mutating, so a too-small buffer
    // leaves the manager untouched. At most one COW can occur per append.
    const will_cow = h.willCopyOnWrite(seq, n) catch |err| return statusOf(err);
    if (will_cow and cow_cap < 1) {
        lp.* = 1;
        return .cow_buffer_too_small;
    }

    var cows: std.ArrayList(BlockManager.Cow) = .empty;
    defer cows.deinit(allocator);

    h.appendTokens(seq, n, &cows) catch |err| return statusOf(err);

    lp.* = cows.items.len;
    if (cows.items.len > 0) {
        const dest = cow_buf orelse return .null_argument;
        for (cows.items, 0..) |c, i| dest[i] = .{ .from = c.from, .to = c.to };
    }
    return .ok;
}

export fn plinth_kv_fork(handle: ?*Handle, parent: u32, out_child: ?*u32) Status {
    const h = handle orelse return .null_argument;
    const cp = out_child orelse return .null_argument;
    cp.* = h.fork(parent) catch |err| return statusOf(err);
    return .ok;
}

export fn plinth_kv_free_sequence(handle: ?*Handle, seq: u32) Status {
    const h = handle orelse return .null_argument;
    h.freeSequence(seq) catch |err| return statusOf(err);
    return .ok;
}

/// Physical slot (block + offset) for logical token position `pos`.
export fn plinth_kv_get_slot(handle: ?*Handle, seq: u32, pos: usize, out_slot: ?*Slot) Status {
    const h = handle orelse return .null_argument;
    const sp = out_slot orelse return .null_argument;
    const s = h.slotOf(seq, pos) catch |err| return statusOf(err);
    sp.* = .{ .block = s.block, .offset = s.offset };
    return .ok;
}

// -- geometry -------------------------------------------------------------
//
// Stateless byte-offset arithmetic; no handle needed. Dimensions are passed
// each call so a C caller need not mirror the Geometry struct.

fn makeGeometry(
    num_layers: u32,
    num_blocks: u32,
    block_size: u32,
    num_kv_heads: u32,
    head_dim: u32,
    dtype_size: u32,
) Geometry.Error!Geometry {
    return Geometry.init(.{
        .num_layers = num_layers,
        .num_blocks = num_blocks,
        .block_size = block_size,
        .num_kv_heads = num_kv_heads,
        .head_dim = head_dim,
        .dtype_size = dtype_size,
    });
}

/// Total bytes a cache of this geometry needs.
export fn plinth_kv_cache_bytes(
    num_layers: u32,
    num_blocks: u32,
    block_size: u32,
    num_kv_heads: u32,
    head_dim: u32,
    dtype_size: u32,
    out_bytes: ?*u64,
) Status {
    const bp = out_bytes orelse return .null_argument;
    const g = makeGeometry(num_layers, num_blocks, block_size, num_kv_heads, head_dim, dtype_size) catch
        return .invalid_geometry;
    bp.* = g.totalBytes() catch return .invalid_geometry;
    return .ok;
}

/// Byte offset of a block's data for a given layer and kv plane (0 = key, 1 =
/// value), and the block's byte length.
export fn plinth_kv_block_offset(
    num_layers: u32,
    num_blocks: u32,
    block_size: u32,
    num_kv_heads: u32,
    head_dim: u32,
    dtype_size: u32,
    layer: u32,
    kv: u32,
    block: u32,
    out_offset: ?*u64,
    out_len: ?*u64,
) Status {
    const op = out_offset orelse return .null_argument;
    const lp = out_len orelse return .null_argument;
    if (kv > 1) return .out_of_range;
    const g = makeGeometry(num_layers, num_blocks, block_size, num_kv_heads, head_dim, dtype_size) catch
        return .invalid_geometry;
    op.* = g.blockOffset(layer, @enumFromInt(kv), block) catch |err| return statusOf(err);
    lp.* = g.blockBytes() catch return .invalid_geometry;
    return .ok;
}

// -- tests ------------------------------------------------------------------

const testing = std.testing;

test "open, grow, fork with copy-on-write, and free through the C surface" {
    var h: *Handle = undefined;
    try testing.expectEqual(Status.ok, plinth_kv_open(32, 4, &h));
    defer plinth_kv_free(h);

    try testing.expectEqual(@as(usize, 32), plinth_kv_capacity(h));

    var seq: u32 = undefined;
    try testing.expectEqual(Status.ok, plinth_kv_create_sequence(h, &seq));

    var cow: [1]Cow = undefined;
    var cow_len: usize = undefined;
    try testing.expectEqual(Status.ok, plinth_kv_append_tokens(h, seq, 2, &cow, 1, &cow_len));
    try testing.expectEqual(@as(usize, 0), cow_len); // fresh block, no COW

    var child: u32 = undefined;
    try testing.expectEqual(Status.ok, plinth_kv_fork(h, seq, &child));

    // Writing into the shared partial block copies-on-write.
    try testing.expectEqual(Status.ok, plinth_kv_append_tokens(h, child, 1, &cow, 1, &cow_len));
    try testing.expectEqual(@as(usize, 1), cow_len);
    try testing.expect(cow[0].from != cow[0].to);

    var slot: Slot = undefined;
    try testing.expectEqual(Status.ok, plinth_kv_get_slot(h, child, 0, &slot));
    try testing.expectEqual(cow[0].to, slot.block); // child now on its private block

    try testing.expectEqual(Status.ok, plinth_kv_free_sequence(h, child));
    try testing.expectEqual(Status.ok, plinth_kv_free_sequence(h, seq));
}

test "a too-small COW buffer is reported atomically" {
    var h: *Handle = undefined;
    try testing.expectEqual(Status.ok, plinth_kv_open(32, 4, &h));
    defer plinth_kv_free(h);

    var seq: u32 = undefined;
    _ = plinth_kv_create_sequence(h, &seq);
    var cow_len: usize = undefined;
    _ = plinth_kv_append_tokens(h, seq, 2, null, 0, &cow_len); // partial block
    const child = blk: {
        var c: u32 = undefined;
        _ = plinth_kv_fork(h, seq, &c);
        break :blk c;
    };

    const len_before = plinth_kv_sequence_length: {
        var l: usize = undefined;
        _ = plinth_kv_sequence_length(h, child, &l);
        break :plinth_kv_sequence_length l;
    };
    // A COW is due, but the buffer has no room: must refuse without mutating.
    try testing.expectEqual(
        Status.cow_buffer_too_small,
        plinth_kv_append_tokens(h, child, 1, null, 0, &cow_len),
    );
    try testing.expectEqual(@as(usize, 1), cow_len);
    var len_after: usize = undefined;
    _ = plinth_kv_sequence_length(h, child, &len_after);
    try testing.expectEqual(len_before, len_after); // unchanged
}

test "out of blocks is reported, not fatal" {
    var h: *Handle = undefined;
    try testing.expectEqual(Status.ok, plinth_kv_open(1, 4, &h)); // one block
    defer plinth_kv_free(h);

    var seq: u32 = undefined;
    _ = plinth_kv_create_sequence(h, &seq);
    var cow_len: usize = undefined;
    try testing.expectEqual(Status.ok, plinth_kv_append_tokens(h, seq, 4, null, 0, &cow_len));
    // A 5th token needs a 2nd block that doesn't exist.
    try testing.expectEqual(
        Status.out_of_blocks,
        plinth_kv_append_tokens(h, seq, 1, null, 0, &cow_len),
    );
}

test "geometry offsets via the C surface" {
    var total: u64 = undefined;
    try testing.expectEqual(Status.ok, plinth_kv_cache_bytes(4, 100, 16, 8, 64, 2, &total));
    try testing.expectEqual(@as(u64, 16384 * 100 * 2 * 4), total);

    var off: u64 = undefined;
    var len: u64 = undefined;
    try testing.expectEqual(Status.ok, plinth_kv_block_offset(4, 100, 16, 8, 64, 2, 1, 0, 6, &off, &len));
    try testing.expectEqual(@as(u64, 16384), len);

    try testing.expectEqual(
        Status.out_of_range,
        plinth_kv_block_offset(4, 100, 16, 8, 64, 2, 1, 2, 6, &off, &len), // kv=2 invalid
    );
}

test "null arguments do not crash" {
    var h: *Handle = undefined;
    try testing.expectEqual(Status.null_argument, plinth_kv_open(4, 4, null));
    try testing.expectEqual(Status.invalid_geometry, plinth_kv_open(4, 0, &h));
    try testing.expectEqual(@as(usize, 0), plinth_kv_capacity(null));
    plinth_kv_free(null);

    var seq: u32 = undefined;
    try testing.expectEqual(Status.null_argument, plinth_kv_create_sequence(null, &seq));
}

test "every status has a message" {
    inline for (@typeInfo(Status).@"enum".fields) |f| {
        try testing.expect(std.mem.len(plinth_kv_status_message(@enumFromInt(f.value))) > 0);
    }
}
