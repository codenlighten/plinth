//! An in-memory GGUF writer, for tests.
//!
//! Lets the parser's tests construct exactly the file they need -- including
//! deliberately broken ones -- without shipping a fixture per case. It writes
//! the same layout the parser reads, using the shared ggml type table to size
//! tensor data, so the two stay consistent by construction.
//!
//! This is not a general-purpose writer: it always emits little-endian v3 and
//! makes no attempt to match another writer's key ordering. Real-file
//! agreement is checked separately, against the `gguf` reference reader.

const std = @import("std");
const Gguf = @import("gguf.zig");
const ggml_types = @import("ggml_types.zig");

const Builder = @This();

const TensorSpec = struct {
    name: []const u8,
    dims: []const u64,
    type_id: u32,
};

allocator: std.mem.Allocator,
arena: std.heap.ArenaAllocator,
kvs: std.ArrayList(Gguf.KV) = .empty,
tensors: std.ArrayList(TensorSpec) = .empty,

pub fn init(allocator: std.mem.Allocator) Builder {
    return .{ .allocator = allocator, .arena = std.heap.ArenaAllocator.init(allocator) };
}

pub fn deinit(self: *Builder) void {
    self.kvs.deinit(self.allocator);
    self.tensors.deinit(self.allocator);
    self.arena.deinit();
}

fn a(self: *Builder) std.mem.Allocator {
    return self.arena.allocator();
}

pub fn addValue(self: *Builder, key: []const u8, value: Gguf.Value) !void {
    try self.kvs.append(self.allocator, .{ .key = key, .value = value });
}

pub fn addU32(self: *Builder, key: []const u8, v: u32) !void {
    try self.addValue(key, .{ .uint32 = v });
}

pub fn addString(self: *Builder, key: []const u8, v: []const u8) !void {
    try self.addValue(key, .{ .string = v });
}

pub fn addStringArray(self: *Builder, key: []const u8, values: []const []const u8) !void {
    const items = try self.a().alloc(Gguf.Value, values.len);
    for (items, values) |*item, v| item.* = .{ .string = v };
    try self.addValue(key, .{ .array = .{ .elem_type = .string, .items = items } });
}

/// Add a tensor of the given ggml type. Its data is written as zeros of the
/// correct length; tests inspect descriptors and bounds, not weights.
pub fn addTensor(self: *Builder, name: []const u8, dims: []const u64, type_id: u32) !void {
    try self.tensors.append(self.allocator, .{
        .name = try self.a().dupe(u8, name),
        .dims = try self.a().dupe(u64, dims),
        .type_id = type_id,
    });
}

fn alignment(self: *Builder) u32 {
    for (self.kvs.items) |kv| {
        if (std.mem.eql(u8, kv.key, "general.alignment")) {
            return @intCast(kv.value.asU64() orelse 32);
        }
    }
    return 32;
}

/// Serialize to a freshly allocated buffer the caller owns.
pub fn finish(self: *Builder) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(self.allocator);
    const w = &out;
    const al = self.allocator;

    try w.appendSlice(al, "GGUF");
    try writeInt(w, al, u32, 3);
    try writeInt(w, al, u64, self.tensors.items.len);
    try writeInt(w, al, u64, self.kvs.items.len);

    for (self.kvs.items) |kv| {
        try writeString(w, al, kv.key);
        try writeValue(w, al, kv.value);
    }

    // Tensor infos, assigning each a running aligned offset -- the same rule
    // the parser re-derives and checks.
    const align_v = self.alignment();
    var next_offset: u64 = 0;
    var total_data: u64 = 0;
    for (self.tensors.items) |t| {
        try writeString(w, al, t.name);
        try writeInt(w, al, u32, @intCast(t.dims.len));
        var n_elements: u64 = 1;
        for (t.dims) |d| {
            try writeInt(w, al, u64, d);
            n_elements *= d;
        }
        try writeInt(w, al, u32, t.type_id);
        try writeInt(w, al, u64, next_offset);

        // Unknown types have no size; such tensors carry no data, which still
        // exercises the parser's type-rejection path.
        const byte_len = if (ggml_types.layout(t.type_id)) |layout|
            (n_elements / layout.block_elems) * layout.type_size
        else
            0;
        next_offset = alignUp(next_offset + byte_len, align_v);
        total_data = @max(total_data, next_offset);
    }

    // Pad to the tensor-data boundary, then append the (zero) data region.
    while (out.items.len % align_v != 0) try out.append(al, 0);
    try out.appendNTimes(al, 0, @intCast(total_data));

    return out.toOwnedSlice(al);
}

fn alignUp(x: u64, al: u32) u64 {
    return (x + al - 1) & ~@as(u64, al - 1);
}

fn writeInt(w: *std.ArrayList(u8), al: std.mem.Allocator, comptime T: type, v: T) !void {
    var buf: [@divExact(@typeInfo(T).int.bits, 8)]u8 = undefined;
    std.mem.writeInt(T, &buf, v, .little);
    try w.appendSlice(al, &buf);
}

fn writeString(w: *std.ArrayList(u8), al: std.mem.Allocator, s: []const u8) !void {
    try writeInt(w, al, u64, s.len);
    try w.appendSlice(al, s);
}

fn writeValue(w: *std.ArrayList(u8), al: std.mem.Allocator, value: Gguf.Value) !void {
    try writeInt(w, al, u32, @intFromEnum(std.meta.activeTag(value)));
    try writePayload(w, al, value);
}

fn writePayload(w: *std.ArrayList(u8), al: std.mem.Allocator, value: Gguf.Value) !void {
    switch (value) {
        .uint8 => |v| try writeInt(w, al, u8, v),
        .int8 => |v| try writeInt(w, al, i8, v),
        .uint16 => |v| try writeInt(w, al, u16, v),
        .int16 => |v| try writeInt(w, al, i16, v),
        .uint32 => |v| try writeInt(w, al, u32, v),
        .int32 => |v| try writeInt(w, al, i32, v),
        .float32 => |v| try writeInt(w, al, u32, @bitCast(v)),
        .bool => |v| try writeInt(w, al, u8, @intFromBool(v)),
        .string => |v| try writeString(w, al, v),
        .uint64 => |v| try writeInt(w, al, u64, v),
        .int64 => |v| try writeInt(w, al, i64, v),
        .float64 => |v| try writeInt(w, al, u64, @bitCast(v)),
        .array => |arr| {
            try writeInt(w, al, u32, @intFromEnum(arr.elem_type));
            try writeInt(w, al, u64, arr.items.len);
            for (arr.items) |item| try writePayload(w, al, item);
        },
    }
}

test "builder output parses back to what went in" {
    // A focused self-check; the parser's own tests lean on this writer, so a
    // bug here would surface there too.
    var b = Builder.init(std.testing.allocator);
    defer b.deinit();
    try b.addString("k", "v");
    try b.addTensor("t", &.{ 4, 4 }, 0);
    const bytes = try b.finish();
    defer std.testing.allocator.free(bytes);

    var g = try Gguf.parse(std.testing.allocator, bytes);
    defer g.deinit();
    try std.testing.expectEqualStrings("v", g.getString("k").?);
    try std.testing.expectEqual(@as(usize, 64), g.tensorByName("t").?.byte_len);
}
