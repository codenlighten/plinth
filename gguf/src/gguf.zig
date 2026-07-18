//! GGUF model-file parsing: metadata and tensor descriptors from bytes the
//! caller has mapped, with zero-copy, bounds-checked access to tensor data.
//!
//! Parsing borrows the input: metadata strings, tensor names, and tensor data
//! all point into the buffer you pass in. That buffer -- typically an mmap of
//! the file -- must outlive the returned `Gguf`. In exchange, opening a
//! multi-gigabyte model copies nothing.
//!
//! The guarantee that earns the "safe" in safe zero-copy: before any accessor
//! returns tensor bytes, every tensor's byte extent has been validated to lie
//! within the mapping and to start at an aligned offset. A truncated or
//! corrupt file fails at `parse`, never in a caller dereferencing a bad slice.
//!
//! Scope: little-endian GGUF v2 and v3 (the format llama.cpp and friends
//! emit). Big-endian files -- rare, and carrying no in-file flag -- are
//! rejected rather than misread; see `parse`.

const std = @import("std");
const Cursor = @import("cursor.zig");
const ggml_types = @import("ggml_types.zig");

const Gguf = @This();

/// "GGUF" as it appears on disk. Compared as bytes to sidestep the endianness
/// ambiguity of writing it as an integer literal.
const magic = "GGUF";

/// Metadata value type tags, matching the on-wire `gguf_metadata_value_type`.
pub const Type = enum(u32) {
    uint8 = 0,
    int8 = 1,
    uint16 = 2,
    int16 = 3,
    uint32 = 4,
    int32 = 5,
    float32 = 6,
    bool = 7,
    string = 8,
    array = 9,
    uint64 = 10,
    int64 = 11,
    float64 = 12,

    fn fromWire(v: u32) ParseError!Type {
        return std.enums.fromInt(Type, v) orelse error.UnknownValueType;
    }
};

pub const Array = struct {
    elem_type: Type,
    items: []const Value,
};

/// A parsed metadata value. Scalars are held by value; `string` borrows from
/// the input buffer; `array` holds a slice allocated in the arena, its
/// elements parsed recursively.
pub const Value = union(Type) {
    uint8: u8,
    int8: i8,
    uint16: u16,
    int16: i16,
    uint32: u32,
    int32: i32,
    float32: f32,
    bool: bool,
    string: []const u8,
    array: Array,
    uint64: u64,
    int64: i64,
    float64: f64,

    /// Coerce any integer-typed value to u64. Null for non-integer values.
    /// Convenience for metadata like counts and dimensions whose exact width
    /// varies between files.
    pub fn asU64(self: Value) ?u64 {
        return switch (self) {
            .uint8 => |v| v,
            .uint16 => |v| v,
            .uint32 => |v| v,
            .uint64 => |v| v,
            .int8 => |v| if (v >= 0) @intCast(v) else null,
            .int16 => |v| if (v >= 0) @intCast(v) else null,
            .int32 => |v| if (v >= 0) @intCast(v) else null,
            .int64 => |v| if (v >= 0) @intCast(v) else null,
            else => null,
        };
    }
};

pub const KV = struct { key: []const u8, value: Value };

pub const Tensor = struct {
    name: []const u8,
    /// Shape, fastest-varying dimension first (ggml convention). Arena-owned.
    dims: []const u64,
    type_id: u32,
    /// ggml type name, e.g. "Q4_K". "UNKNOWN" never appears -- an unknown
    /// type fails the parse, since its size can't be validated.
    type_name: []const u8,
    n_elements: u64,
    byte_len: usize,
    /// Offset from the start of the tensor-data region.
    relative_offset: u64,
    /// Absolute offset into the input buffer.
    file_offset: usize,
};

pub const ParseError = error{
    NotGguf,
    /// v1 (incompatible layout) or a version this parser doesn't implement.
    UnsupportedVersion,
    /// Version field looks byte-swapped: almost certainly a big-endian file.
    BigEndianUnsupported,
    UnknownValueType,
    /// A nested array's element type was itself `array` with no element type,
    /// or another structural impossibility.
    MalformedValue,
    /// `general.alignment` was zero, not a power of two, or not an integer.
    BadAlignment,
    /// A tensor uses a ggml type this build has no size for (retired or newer
    /// than the bundled table).
    UnsupportedTensorType,
    /// A tensor's element count is not a multiple of its type's block size,
    /// so it cannot be a valid quantized tensor.
    MisalignedTensorShape,
    /// A tensor's offset is not aligned, or its data runs past the buffer.
    TensorDataOutOfRange,
    /// An element count or size computation overflowed.
    Overflow,
} || Cursor.Error || std.mem.Allocator.Error;

arena: std.heap.ArenaAllocator,
/// The input buffer. Borrowed; must outlive this Gguf.
buf: []const u8,
version: u32,
alignment: u32,
metadata: []const KV,
tensors: []const Tensor,
/// Absolute offset where the tensor-data region begins.
tensor_data_offset: usize,

meta_index: std.StringHashMapUnmanaged(usize),
tensor_index: std.StringHashMapUnmanaged(usize),

/// Parse `buf`. On success the returned `Gguf` borrows `buf`, which must
/// remain valid and unmodified until `deinit`.
pub fn parse(gpa: std.mem.Allocator, buf: []const u8) ParseError!Gguf {
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    errdefer arena_state.deinit();
    const arena = arena_state.allocator();

    var c = Cursor.init(buf);

    // A buffer too short to hold the magic is simply not a GGUF file -- a
    // clearer answer than "unexpected end of file".
    if (buf.len < 4 or !std.mem.eql(u8, try c.take(4), magic)) return error.NotGguf;

    const version = try c.u32_();
    switch (version) {
        2, 3 => {},
        1 => return error.UnsupportedVersion,
        else => {
            // A little-endian v2/v3 count read from a big-endian file lands in
            // the high byte: e.g. version 3 becomes 0x03000000.
            if (version >= 0x01000000) return error.BigEndianUnsupported;
            return error.UnsupportedVersion;
        },
    }

    const tensor_count = try c.u64_();
    const kv_count = try c.u64_();
    // Each entry occupies at least a few bytes, so a count exceeding the
    // remaining buffer is corrupt -- reject before allocating for it.
    if (tensor_count > buf.len or kv_count > buf.len) return error.LengthOutOfRange;

    const metadata = try arena.alloc(KV, @intCast(kv_count));
    var meta_index: std.StringHashMapUnmanaged(usize) = .empty;
    try meta_index.ensureTotalCapacity(arena, @intCast(kv_count));

    for (metadata, 0..) |*kv, i| {
        kv.key = try c.string();
        kv.value = try parseValue(arena, &c, try Type.fromWire(try c.u32_()), 0);
        // Last write wins on duplicate keys, matching the reference reader.
        meta_index.putAssumeCapacity(kv.key, i);
    }

    const alignment = try readAlignment(meta_index, metadata);

    const tensors = try arena.alloc(Tensor, @intCast(tensor_count));
    var tensor_index: std.StringHashMapUnmanaged(usize) = .empty;
    try tensor_index.ensureTotalCapacity(arena, @intCast(tensor_count));

    for (tensors) |*t| {
        t.name = try c.string();
        const n_dims = try c.u32_();
        if (n_dims > buf.len / 8) return error.LengthOutOfRange;
        const dims = try arena.alloc(u64, n_dims);
        var n_elements: u64 = 1;
        for (dims) |*d| {
            d.* = try c.u64_();
            n_elements = try mul(n_elements, d.*);
        }
        t.dims = dims;
        t.type_id = try c.u32_();
        t.relative_offset = try c.u64_();
        t.n_elements = n_elements;
    }

    // Tensor data begins at the next alignment boundary after the infos.
    const tensor_data_offset = try alignUp(c.pos, alignment);
    if (tensor_data_offset > buf.len) return error.TensorDataOutOfRange;

    for (tensors, 0..) |*t, i| {
        const layout = ggml_types.layout(t.type_id) orelse return error.UnsupportedTensorType;
        t.type_name = layout.name;

        if (t.n_elements % layout.block_elems != 0) return error.MisalignedTensorShape;
        const blocks = t.n_elements / layout.block_elems;
        const byte_len_u64 = try mul(blocks, layout.type_size);
        t.byte_len = std.math.cast(usize, byte_len_u64) orelse return error.Overflow;

        if (t.relative_offset % alignment != 0) return error.TensorDataOutOfRange;
        // On a 32-bit target a >4 GiB offset genuinely cannot be addressed, so
        // a file claiming one is out of range here rather than truncating.
        const rel = std.math.cast(usize, t.relative_offset) orelse return error.TensorDataOutOfRange;
        const file_offset = try addUsize(tensor_data_offset, rel);
        const end = try addUsize(file_offset, t.byte_len);
        if (end > buf.len) return error.TensorDataOutOfRange;
        t.file_offset = file_offset;

        tensor_index.putAssumeCapacity(t.name, i);
    }

    return .{
        .arena = arena_state,
        .buf = buf,
        .version = version,
        .alignment = alignment,
        .metadata = metadata,
        .tensors = tensors,
        .tensor_data_offset = tensor_data_offset,
        .meta_index = meta_index,
        .tensor_index = tensor_index,
    };
}

pub fn deinit(self: *Gguf) void {
    self.arena.deinit();
    self.* = undefined;
}

/// Recursion depth is bounded so a pathologically nested array (arrays of
/// arrays of ...) cannot blow the stack on a malicious file.
const max_array_depth = 8;

fn parseValue(arena: std.mem.Allocator, c: *Cursor, ty: Type, depth: u32) ParseError!Value {
    return switch (ty) {
        .uint8 => .{ .uint8 = try c.u8_() },
        .int8 => .{ .int8 = try c.i8_() },
        .uint16 => .{ .uint16 = try c.u16_() },
        .int16 => .{ .int16 = try c.i16_() },
        .uint32 => .{ .uint32 = try c.u32_() },
        .int32 => .{ .int32 = try c.i32_() },
        .float32 => .{ .float32 = try c.f32_() },
        .bool => .{ .bool = try c.bool_() },
        .string => .{ .string = try c.string() },
        .uint64 => .{ .uint64 = try c.u64_() },
        .int64 => .{ .int64 = try c.i64_() },
        .float64 => .{ .float64 = try c.f64_() },
        .array => blk: {
            if (depth >= max_array_depth) return error.MalformedValue;
            const elem_type = try Type.fromWire(try c.u32_());
            const len = try c.u64_();
            if (len > c.remaining()) return error.LengthOutOfRange;
            const items = try arena.alloc(Value, @intCast(len));
            for (items) |*item| item.* = try parseValue(arena, c, elem_type, depth + 1);
            break :blk .{ .array = .{ .elem_type = elem_type, .items = items } };
        },
    };
}

fn readAlignment(index: std.StringHashMapUnmanaged(usize), metadata: []const KV) ParseError!u32 {
    const i = index.get("general.alignment") orelse return 32;
    const a = metadata[i].value.asU64() orelse return error.BadAlignment;
    if (a == 0 or a > std.math.maxInt(u32)) return error.BadAlignment;
    const a32: u32 = @intCast(a);
    if (!std.math.isPowerOfTwo(a32)) return error.BadAlignment;
    return a32;
}

fn alignUp(pos: usize, alignment: u32) ParseError!usize {
    const a: usize = alignment;
    const sum = try addUsize(pos, a - 1);
    return sum & ~(a - 1);
}

fn mul(a: u64, b: u64) ParseError!u64 {
    const r = @mulWithOverflow(a, b);
    if (r[1] != 0) return error.Overflow;
    return r[0];
}

fn addUsize(a: usize, b: usize) ParseError!usize {
    const r = @addWithOverflow(a, b);
    if (r[1] != 0) return error.Overflow;
    return r[0];
}

// -- accessors --------------------------------------------------------------

/// The metadata value for `key`, or null if absent.
pub fn get(self: *const Gguf, key: []const u8) ?Value {
    const i = self.meta_index.get(key) orelse return null;
    return self.metadata[i].value;
}

/// String metadata for `key`. Null if absent or not a string.
pub fn getString(self: *const Gguf, key: []const u8) ?[]const u8 {
    const v = self.get(key) orelse return null;
    return switch (v) {
        .string => |s| s,
        else => null,
    };
}

/// Any integer metadata coerced to u64. Null if absent or non-integer.
pub fn getU64(self: *const Gguf, key: []const u8) ?u64 {
    return (self.get(key) orelse return null).asU64();
}

pub fn tensorByName(self: *const Gguf, name: []const u8) ?*const Tensor {
    const i = self.tensor_index.get(name) orelse return null;
    return &self.tensors[i];
}

/// The raw bytes of a tensor, borrowed from the input buffer. Its extent was
/// validated at parse time, so this slice is always in bounds.
pub fn tensorData(self: *const Gguf, t: *const Tensor) []const u8 {
    return self.buf[t.file_offset .. t.file_offset + t.byte_len];
}

// -- tests ------------------------------------------------------------------

const testing = std.testing;
test {
    _ = @import("builder.zig"); // in-memory GGUF writer used by the tests below
    _ = Cursor;
    _ = ggml_types;
}

const Builder = @import("builder.zig");

test "parses a minimal file: header, one metadata key, one tensor" {
    var b = Builder.init(testing.allocator);
    defer b.deinit();
    try b.addString("general.name", "tiny");
    try b.addTensor("weight", &.{ 2, 3 }, 0); // F32, 6 elements
    const bytes = try b.finish();
    defer testing.allocator.free(bytes);

    var g = try parse(testing.allocator, bytes);
    defer g.deinit();

    try testing.expectEqual(@as(u32, 3), g.version);
    try testing.expectEqual(@as(u32, 32), g.alignment);
    try testing.expectEqualStrings("tiny", g.getString("general.name").?);

    const t = g.tensorByName("weight").?;
    try testing.expectEqualSlices(u64, &.{ 2, 3 }, t.dims);
    try testing.expectEqualStrings("F32", t.type_name);
    try testing.expectEqual(@as(u64, 6), t.n_elements);
    try testing.expectEqual(@as(usize, 24), t.byte_len); // 6 * 4
    try testing.expectEqual(t.byte_len, g.tensorData(t).len);
}

test "rejects a non-GGUF buffer" {
    try testing.expectError(error.NotGguf, parse(testing.allocator, "not a model"));
    try testing.expectError(error.NotGguf, parse(testing.allocator, "GG"));
}

test "flags a byte-swapped (big-endian) version" {
    var b = Builder.init(testing.allocator);
    defer b.deinit();
    const bytes = try b.finish();
    defer testing.allocator.free(bytes);

    const swapped = try testing.allocator.dupe(u8, bytes);
    defer testing.allocator.free(swapped);
    // Rewrite the version field big-endian: 3 -> 0x03000000.
    std.mem.writeInt(u32, swapped[4..8], 3, .big);
    try testing.expectError(error.BigEndianUnsupported, parse(testing.allocator, swapped));
}

test "an alignment override moves the tensor-data region" {
    var b = Builder.init(testing.allocator);
    defer b.deinit();
    try b.addU32("general.alignment", 64);
    try b.addTensor("w", &.{4}, 0);
    const bytes = try b.finish();
    defer testing.allocator.free(bytes);

    var g = try parse(testing.allocator, bytes);
    defer g.deinit();
    try testing.expectEqual(@as(u32, 64), g.alignment);
    try testing.expectEqual(@as(usize, 0), g.tensor_data_offset % 64);
}

test "rejects a non-power-of-two alignment" {
    var b = Builder.init(testing.allocator);
    defer b.deinit();
    try b.addU32("general.alignment", 48);
    const bytes = try b.finish();
    defer testing.allocator.free(bytes);
    try testing.expectError(error.BadAlignment, parse(testing.allocator, bytes));
}

test "truncated tensor data is caught at parse, not at access" {
    var b = Builder.init(testing.allocator);
    defer b.deinit();
    try b.addTensor("w", &.{100}, 0); // 100 F32 elements = 400 bytes of data
    const bytes = try b.finish();
    defer testing.allocator.free(bytes);

    // Cut into the tensor's actual data, not just the trailing pad-to-align
    // bytes. The builder rounds each tensor's region up to alignment, so a
    // small truncation would only shave padding and legitimately still parse.
    const t = blk: {
        var g = try parse(testing.allocator, bytes);
        defer g.deinit();
        break :blk g.tensors[0].file_offset + g.tensors[0].byte_len;
    };
    const truncated = bytes[0 .. t - 1];
    try testing.expectError(error.TensorDataOutOfRange, parse(testing.allocator, truncated));
}

test "rejects an unknown tensor type" {
    var b = Builder.init(testing.allocator);
    defer b.deinit();
    try b.addTensor("w", &.{32}, 4); // type 4 is retired
    const bytes = try b.finish();
    defer testing.allocator.free(bytes);
    try testing.expectError(error.UnsupportedTensorType, parse(testing.allocator, bytes));
}

test "rejects a quantized shape that is not a block multiple" {
    var b = Builder.init(testing.allocator);
    defer b.deinit();
    try b.addTensor("w", &.{40}, 2); // Q4_0 needs a multiple of 32
    const bytes = try b.finish();
    defer testing.allocator.free(bytes);
    try testing.expectError(error.MisalignedTensorShape, parse(testing.allocator, bytes));
}

test "reads every scalar metadata type" {
    var b = Builder.init(testing.allocator);
    defer b.deinit();
    try b.addU32("u32", 0xDEADBEEF);
    try b.addValue("i8", .{ .int8 = -5 });
    try b.addValue("f64", .{ .float64 = 2.5 });
    try b.addValue("flag", .{ .bool = true });
    const bytes = try b.finish();
    defer testing.allocator.free(bytes);

    var g = try parse(testing.allocator, bytes);
    defer g.deinit();
    try testing.expectEqual(@as(u64, 0xDEADBEEF), g.getU64("u32").?);
    try testing.expectEqual(@as(i8, -5), g.get("i8").?.int8);
    try testing.expectEqual(@as(f64, 2.5), g.get("f64").?.float64);
    try testing.expectEqual(true, g.get("flag").?.bool);
}

test "reads a string array" {
    var b = Builder.init(testing.allocator);
    defer b.deinit();
    try b.addStringArray("tokens", &.{ "a", "bb", "ccc" });
    const bytes = try b.finish();
    defer testing.allocator.free(bytes);

    var g = try parse(testing.allocator, bytes);
    defer g.deinit();
    const arr = g.get("tokens").?.array;
    try testing.expectEqual(Type.string, arr.elem_type);
    try testing.expectEqual(@as(usize, 3), arr.items.len);
    try testing.expectEqualStrings("bb", arr.items[1].string);
}

test "last value wins on a duplicate key" {
    var b = Builder.init(testing.allocator);
    defer b.deinit();
    try b.addU32("k", 1);
    try b.addU32("k", 2);
    const bytes = try b.finish();
    defer testing.allocator.free(bytes);

    var g = try parse(testing.allocator, bytes);
    defer g.deinit();
    try testing.expectEqual(@as(u64, 2), g.getU64("k").?);
}
