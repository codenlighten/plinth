//! Byte-offset arithmetic bridging block indices to real KV-cache memory.
//!
//! BlockManager deals in block *indices*; the key/value tensors live in a
//! buffer the caller owns (GPU, host arena, a file). This computes where a
//! given block's data sits in that buffer, for the standard paged layout
//!
//!     cache[layer][kv][block][slot][head][dim]
//!
//! with key and value planes per layer (kv = 0 for K, 1 for V). That is the
//! shape vLLM-style engines use; a caller with a different layout can ignore
//! this and do its own arithmetic against BlockManager's slot mapping.
//!
//! Everything is computed in u64 with overflow checks: cache sizes routinely
//! exceed 4 GiB, and a geometry that silently wrapped would hand out a slice
//! into the wrong tensor.

const std = @import("std");

const Geometry = @This();

num_layers: u32,
num_blocks: u32,
block_size: u32,
num_kv_heads: u32,
head_dim: u32,
/// Bytes per element (2 for f16/bf16, 4 for f32, 1 for int8, ...).
dtype_size: u32,

pub const Error = error{
    /// A dimension was zero, or a size computation overflowed u64.
    InvalidGeometry,
    /// A block index, layer, or kv plane was out of range.
    OutOfRange,
};

pub const Kv = enum(u1) { key = 0, value = 1 };

fn mul(a: u64, b: u64) Error!u64 {
    const r = @mulWithOverflow(a, b);
    if (r[1] != 0) return error.InvalidGeometry;
    return r[0];
}

pub fn init(g: Geometry) Error!Geometry {
    if (g.num_layers == 0 or g.num_blocks == 0 or g.block_size == 0 or
        g.num_kv_heads == 0 or g.head_dim == 0 or g.dtype_size == 0)
    {
        return error.InvalidGeometry;
    }
    // Validate that the whole cache size is representable; every offset below
    // is then a fraction of this and cannot overflow.
    _ = try g.totalBytes();
    return g;
}

/// Bytes in one block's data for a single (layer, kv-plane):
/// block_size * num_kv_heads * head_dim * dtype_size.
pub fn blockBytes(g: Geometry) Error!u64 {
    var n: u64 = g.block_size;
    n = try mul(n, g.num_kv_heads);
    n = try mul(n, g.head_dim);
    n = try mul(n, g.dtype_size);
    return n;
}

/// Total bytes of the whole cache: num_layers * 2 * num_blocks * blockBytes.
pub fn totalBytes(g: Geometry) Error!u64 {
    var n = try g.blockBytes();
    n = try mul(n, g.num_blocks);
    n = try mul(n, 2); // key and value planes
    n = try mul(n, g.num_layers);
    return n;
}

/// Byte offset of a block's data within the cache buffer, for a given layer
/// and kv plane. The block occupies `blockBytes()` bytes from here.
///
/// Layout order, outermost to innermost: layer, kv, block. So blocks of the
/// same layer/plane are contiguous, which is what attention kernels want.
pub fn blockOffset(g: Geometry, layer: u32, kv: Kv, block: u32) Error!u64 {
    if (layer >= g.num_layers or block >= g.num_blocks) return error.OutOfRange;

    const block_bytes = try g.blockBytes();
    const plane_bytes = try mul(block_bytes, g.num_blocks); // one layer/plane
    const layer_bytes = try mul(plane_bytes, 2); // both planes of a layer

    var off = try mul(layer, layer_bytes);
    off = try addU64(off, try mul(@intFromEnum(kv), plane_bytes));
    off = try addU64(off, try mul(block, block_bytes));
    return off;
}

/// Byte offset of one token slot within a block: offset `slot` of `block`,
/// stepping past `slot` tokens' worth of (head, dim) elements.
pub fn slotOffset(g: Geometry, layer: u32, kv: Kv, block: u32, slot: u32) Error!u64 {
    if (slot >= g.block_size) return error.OutOfRange;
    const base = try g.blockOffset(layer, kv, block);
    const per_slot = try mul(@as(u64, g.num_kv_heads), try mul(g.head_dim, g.dtype_size));
    return addU64(base, try mul(slot, per_slot));
}

fn addU64(a: u64, b: u64) Error!u64 {
    const r = @addWithOverflow(a, b);
    if (r[1] != 0) return error.InvalidGeometry;
    return r[0];
}

// -- tests ------------------------------------------------------------------

const testing = std.testing;

fn geo() Geometry {
    return Geometry.init(.{
        .num_layers = 4,
        .num_blocks = 100,
        .block_size = 16,
        .num_kv_heads = 8,
        .head_dim = 64,
        .dtype_size = 2, // f16
    }) catch unreachable;
}

test "block byte size is the product of the inner dimensions" {
    const g = geo();
    // 16 * 8 * 64 * 2 = 16384
    try testing.expectEqual(@as(u64, 16384), try g.blockBytes());
}

test "total cache size accounts for layers and both planes" {
    const g = geo();
    // 16384 * 100 blocks * 2 planes * 4 layers
    try testing.expectEqual(@as(u64, 16384 * 100 * 2 * 4), try g.totalBytes());
}

test "consecutive blocks in a plane are one blockBytes apart" {
    const g = geo();
    const b0 = try g.blockOffset(1, .key, 5);
    const b1 = try g.blockOffset(1, .key, 6);
    try testing.expectEqual(try g.blockBytes(), b1 - b0);
}

test "key and value planes of a layer are a plane apart" {
    const g = geo();
    const k = try g.blockOffset(2, .key, 0);
    const v = try g.blockOffset(2, .value, 0);
    const plane = try mul(try g.blockBytes(), g.num_blocks);
    try testing.expectEqual(plane, v - k);
}

test "every block maps to a distinct, in-bounds byte range" {
    const g = geo();
    const total = try g.totalBytes();
    const bb = try g.blockBytes();
    var layer: u32 = 0;
    while (layer < g.num_layers) : (layer += 1) {
        for ([_]Geometry.Kv{ .key, .value }) |kv| {
            var block: u32 = 0;
            while (block < g.num_blocks) : (block += 1) {
                const off = try g.blockOffset(layer, kv, block);
                try testing.expect(off + bb <= total);
            }
        }
    }
}

test "slot offsets step evenly and stay within the block" {
    const g = geo();
    const s0 = try g.slotOffset(0, .key, 3, 0);
    const s1 = try g.slotOffset(0, .key, 3, 1);
    const per_slot = @as(u64, g.num_kv_heads) * g.head_dim * g.dtype_size;
    try testing.expectEqual(per_slot, s1 - s0);

    // Last slot's data ends exactly at the block boundary.
    const last = try g.slotOffset(0, .key, 3, g.block_size - 1);
    const block_start = try g.blockOffset(0, .key, 3);
    try testing.expectEqual(try g.blockBytes(), last + per_slot - block_start);
}

test "out of range indices and zero dimensions error" {
    const g = geo();
    try testing.expectError(error.OutOfRange, g.blockOffset(99, .key, 0)); // layer
    try testing.expectError(error.OutOfRange, g.blockOffset(0, .key, 100)); // block
    try testing.expectError(error.OutOfRange, g.slotOffset(0, .key, 0, 16)); // slot

    try testing.expectError(error.InvalidGeometry, Geometry.init(.{
        .num_layers = 0, // zero dimension
        .num_blocks = 1,
        .block_size = 1,
        .num_kv_heads = 1,
        .head_dim = 1,
        .dtype_size = 1,
    }));
}

test "a cache larger than 4 GiB does not overflow" {
    // 80 layers, 4096 blocks, 16-token blocks, 8 heads, 128 dim, f16.
    const g = try Geometry.init(.{
        .num_layers = 80,
        .num_blocks = 4096,
        .block_size = 16,
        .num_kv_heads = 8,
        .head_dim = 128,
        .dtype_size = 2,
    });
    const total = try g.totalBytes();
    try testing.expect(total > (4 << 30)); // > 4 GiB, so u32 would have wrapped
    // The last block's range is still within the total.
    const off = try g.blockOffset(79, .value, 4095);
    try testing.expect(off + (try g.blockBytes()) <= total);
}
