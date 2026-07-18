//! C ABI for plinth-gguf.
//!
//! Two ways to open a model: `plinth_gguf_open` borrows bytes the caller
//! already has mapped; `plinth_gguf_open_file` maps the file itself and the
//! handle owns the mapping. Both give the same read-only, bounds-checked view.
//!
//! Conventions match plinth-tok: every fallible call returns a status, out
//! params are written only on OK, borrowed slices live as long as the handle,
//! and null pointers return an error instead of crashing a host process.

const std = @import("std");
const Gguf = @import("gguf.zig");
const Mapping = @import("mapping.zig");

const allocator = std.heap.c_allocator;

pub const Status = enum(c_int) {
    ok = 0,
    null_argument = 1,
    out_of_memory = 2,
    /// Not a GGUF file (bad magic or too short).
    not_gguf = 3,
    /// v1, or a version this build does not implement.
    unsupported_version = 4,
    /// Version field is byte-swapped: a big-endian file, which is unsupported.
    big_endian = 5,
    /// A metadata value used an unknown type tag.
    unknown_value_type = 6,
    /// A structurally impossible value (e.g. over-nested array).
    malformed_value = 7,
    /// general.alignment was zero, non-power-of-two, or non-integer.
    bad_alignment = 8,
    /// A tensor uses a ggml type this build cannot size.
    unsupported_tensor_type = 9,
    /// A tensor's element count is not a multiple of its block size.
    misaligned_tensor_shape = 10,
    /// A tensor's data is misaligned or runs past the file.
    tensor_out_of_range = 11,
    /// A size or count field was corrupt or a computation overflowed.
    bad_size = 12,
    /// The file could not be opened, mapped, or read.
    io_error = 13,
    /// A requested key or tensor index does not exist.
    not_found = 14,
};

fn statusOf(err: anyerror) Status {
    return switch (err) {
        error.OutOfMemory => .out_of_memory,
        error.NotGguf => .not_gguf,
        error.UnsupportedVersion => .unsupported_version,
        error.BigEndianUnsupported => .big_endian,
        error.UnknownValueType => .unknown_value_type,
        error.MalformedValue => .malformed_value,
        error.BadAlignment => .bad_alignment,
        error.UnsupportedTensorType => .unsupported_tensor_type,
        error.MisalignedTensorShape => .misaligned_tensor_shape,
        error.TensorDataOutOfRange => .tensor_out_of_range,
        error.UnexpectedEof, error.LengthOutOfRange, error.Overflow => .bad_size,
        else => .io_error,
    };
}

/// Handle: the parse plus, when we mapped the file ourselves, the mapping to
/// release on close. A borrowed-bytes open leaves `mapping` null.
const Handle = struct {
    gguf: Gguf,
    mapping: ?Mapping,
};

/// Mirrors `Gguf.Type` for C. Same integer values as the on-wire tags.
pub const ValueType = enum(c_int) {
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
};

export fn plinth_gguf_status_message(status: Status) [*:0]const u8 {
    return switch (status) {
        .ok => "ok",
        .null_argument => "null argument",
        .out_of_memory => "out of memory",
        .not_gguf => "not a GGUF file",
        .unsupported_version => "unsupported GGUF version",
        .big_endian => "big-endian GGUF files are not supported",
        .unknown_value_type => "unknown metadata value type",
        .malformed_value => "malformed metadata value",
        .bad_alignment => "invalid general.alignment",
        .unsupported_tensor_type => "unsupported ggml tensor type",
        .misaligned_tensor_shape => "tensor shape is not a block multiple",
        .tensor_out_of_range => "tensor data is misaligned or out of range",
        .bad_size => "corrupt size or count field",
        .io_error => "could not open or read the file",
        .not_found => "no such key or tensor",
    };
}

/// Parse a GGUF image the caller already holds. `bytes` is borrowed and must
/// stay valid and unmodified until `plinth_gguf_free`.
export fn plinth_gguf_open(bytes: ?[*]const u8, len: usize, out: ?**Handle) Status {
    const b = bytes orelse return .null_argument;
    const out_ptr = out orelse return .null_argument;

    const h = allocator.create(Handle) catch return .out_of_memory;
    errdefer allocator.destroy(h);

    h.gguf = Gguf.parse(allocator, b[0..len]) catch |err| {
        allocator.destroy(h);
        return statusOf(err);
    };
    h.mapping = null;
    out_ptr.* = h;
    return .ok;
}

/// Open and parse a GGUF file, mapping it (mmap where available). The handle
/// owns the mapping. `path` is a NUL-terminated native path.
export fn plinth_gguf_open_file(path: ?[*:0]const u8, out: ?**Handle) Status {
    const p = path orelse return .null_argument;
    const out_ptr = out orelse return .null_argument;

    var threaded: std.Io.Threaded = .init(allocator, .{});
    defer threaded.deinit();

    var mapping = Mapping.open(allocator, threaded.io(), std.mem.span(p)) catch |err| {
        return statusOf(err);
    };
    errdefer mapping.deinit();

    const h = allocator.create(Handle) catch return .out_of_memory;
    errdefer allocator.destroy(h);

    h.gguf = Gguf.parse(allocator, mapping.bytes) catch |err| {
        mapping.deinit();
        allocator.destroy(h);
        return statusOf(err);
    };
    h.mapping = mapping;
    out_ptr.* = h;
    return .ok;
}

export fn plinth_gguf_free(handle: ?*Handle) void {
    const h = handle orelse return;
    h.gguf.deinit();
    if (h.mapping) |*m| m.deinit();
    allocator.destroy(h);
}

export fn plinth_gguf_version(handle: ?*const Handle) u32 {
    const h = handle orelse return 0;
    return h.gguf.version;
}

export fn plinth_gguf_alignment(handle: ?*const Handle) u32 {
    const h = handle orelse return 0;
    return h.gguf.alignment;
}

export fn plinth_gguf_metadata_count(handle: ?*const Handle) u64 {
    const h = handle orelse return 0;
    return h.gguf.metadata.len;
}

export fn plinth_gguf_tensor_count(handle: ?*const Handle) u64 {
    const h = handle orelse return 0;
    return h.gguf.tensors.len;
}

/// The type tag of metadata `key`, via `out_type`. `not_found` if absent.
export fn plinth_gguf_metadata_type(
    handle: ?*const Handle,
    key: ?[*:0]const u8,
    out_type: ?*ValueType,
) Status {
    const h = handle orelse return .null_argument;
    const k = key orelse return .null_argument;
    const tp = out_type orelse return .null_argument;
    const v = h.gguf.get(std.mem.span(k)) orelse return .not_found;
    tp.* = @enumFromInt(@intFromEnum(std.meta.activeTag(v)));
    return .ok;
}

/// Borrowed string metadata for `key`. Not NUL-terminated; `*out_len` gives
/// the length. `not_found` if absent or not a string.
export fn plinth_gguf_get_string(
    handle: ?*const Handle,
    key: ?[*:0]const u8,
    out_text: ?*[*]const u8,
    out_len: ?*usize,
) Status {
    const h = handle orelse return .null_argument;
    const k = key orelse return .null_argument;
    const tp = out_text orelse return .null_argument;
    const lp = out_len orelse return .null_argument;
    const s = h.gguf.getString(std.mem.span(k)) orelse return .not_found;
    tp.* = s.ptr;
    lp.* = s.len;
    return .ok;
}

/// Any integer metadata coerced to u64, via `out_value`. `not_found` if absent
/// or not an integer type.
export fn plinth_gguf_get_u64(
    handle: ?*const Handle,
    key: ?[*:0]const u8,
    out_value: ?*u64,
) Status {
    const h = handle orelse return .null_argument;
    const k = key orelse return .null_argument;
    const vp = out_value orelse return .null_argument;
    vp.* = h.gguf.getU64(std.mem.span(k)) orelse return .not_found;
    return .ok;
}

/// Descriptor for one tensor. All pointers borrow from the handle.
pub const TensorInfo = extern struct {
    /// NUL-terminated? No -- use `name_len`. Points into the file buffer.
    name: [*]const u8,
    name_len: usize,
    n_dims: u32,
    type_id: u32,
    /// ggml type name, NUL-terminated (from the static type table).
    type_name: [*:0]const u8,
    n_elements: u64,
    byte_len: usize,
    file_offset: usize,
    /// Shape, fastest-varying first. Points into the handle's arena.
    dims: [*]const u64,
};

fn fillInfo(t: *const Gguf.Tensor, info: *TensorInfo) void {
    info.* = .{
        .name = t.name.ptr,
        .name_len = t.name.len,
        .n_dims = @intCast(t.dims.len),
        .type_id = t.type_id,
        // type_name comes from the static table, which is NUL-terminated as a
        // Zig string literal only via this cast; the table stores []const u8,
        // so re-look it up as a sentinel slice.
        .type_name = typeNameZ(t.type_id),
        .n_elements = t.n_elements,
        .byte_len = t.byte_len,
        .file_offset = t.file_offset,
        .dims = t.dims.ptr,
    };
}

/// Tensor descriptor by index [0, tensor_count). `not_found` if out of range.
export fn plinth_gguf_tensor_at(
    handle: ?*const Handle,
    index: u64,
    out_info: ?*TensorInfo,
) Status {
    const h = handle orelse return .null_argument;
    const info = out_info orelse return .null_argument;
    if (index >= h.gguf.tensors.len) return .not_found;
    fillInfo(&h.gguf.tensors[@intCast(index)], info);
    return .ok;
}

/// Tensor descriptor by name. `not_found` if no such tensor.
export fn plinth_gguf_tensor_by_name(
    handle: ?*const Handle,
    name: ?[*:0]const u8,
    out_info: ?*TensorInfo,
) Status {
    const h = handle orelse return .null_argument;
    const n = name orelse return .null_argument;
    const info = out_info orelse return .null_argument;
    const t = h.gguf.tensorByName(std.mem.span(n)) orelse return .not_found;
    fillInfo(t, info);
    return .ok;
}

/// Borrowed tensor data for the tensor at `index`. The slice was
/// bounds-validated at open time, so it is always safe to read.
export fn plinth_gguf_tensor_data(
    handle: ?*const Handle,
    index: u64,
    out_data: ?*[*]const u8,
    out_len: ?*usize,
) Status {
    const h = handle orelse return .null_argument;
    const dp = out_data orelse return .null_argument;
    const lp = out_len orelse return .null_argument;
    if (index >= h.gguf.tensors.len) return .not_found;
    const t = &h.gguf.tensors[@intCast(index)];
    const data = h.gguf.tensorData(t);
    dp.* = data.ptr;
    lp.* = data.len;
    return .ok;
}

/// NUL-terminated ggml type name for a type id, "UNKNOWN" if unsized. Static
/// storage; never freed. Provided so C callers can name a type without the
/// bundled table.
export fn plinth_gguf_type_name(type_id: u32) [*:0]const u8 {
    return typeNameZ(type_id);
}

const ggml_types = @import("ggml_types.zig");

/// Map a type id to a NUL-terminated name. The table stores names without a
/// sentinel, so match against a comptime-built sentinel table.
fn typeNameZ(type_id: u32) [*:0]const u8 {
    const names = comptime blk: {
        var arr: [ggml_types.table.len][:0]const u8 = undefined;
        for (ggml_types.table, 0..) |entry, i| {
            arr[i] = if (entry) |e| e.name ++ "" else "UNKNOWN";
        }
        break :blk arr;
    };
    if (type_id >= names.len) return "UNKNOWN";
    return names[type_id].ptr;
}

// -- tests ------------------------------------------------------------------

const testing = std.testing;
const fixture = @embedFile("parity_gguf");

test "open from bytes, read metadata and a tensor" {
    var handle: *Handle = undefined;
    try testing.expectEqual(Status.ok, plinth_gguf_open(fixture.ptr, fixture.len, &handle));
    defer plinth_gguf_free(handle);

    try testing.expectEqual(@as(u32, 3), plinth_gguf_version(handle));
    try testing.expectEqual(@as(u32, 32), plinth_gguf_alignment(handle));
    try testing.expectEqual(@as(u64, 6), plinth_gguf_tensor_count(handle));

    var text: [*]const u8 = undefined;
    var len: usize = undefined;
    try testing.expectEqual(Status.ok, plinth_gguf_get_string(handle, "general.name", &text, &len));
    try testing.expectEqualStrings("parity-fixture", text[0..len]);

    var info: TensorInfo = undefined;
    try testing.expectEqual(Status.ok, plinth_gguf_tensor_by_name(handle, "tok_embd.weight", &info));
    try testing.expectEqualStrings("tok_embd.weight", info.name[0..info.name_len]);
    try testing.expectEqualStrings("F32", std.mem.span(info.type_name));
    try testing.expectEqual(@as(u32, 2), info.n_dims);
    try testing.expectEqualSlices(u64, &.{ 32, 256 }, info.dims[0..info.n_dims]);

    var data: [*]const u8 = undefined;
    var dlen: usize = undefined;
    try testing.expectEqual(Status.ok, plinth_gguf_tensor_data(handle, 0, &data, &dlen));
    try testing.expectEqual(info.byte_len, dlen);
}

test "typed metadata getters and type tags" {
    var handle: *Handle = undefined;
    try testing.expectEqual(Status.ok, plinth_gguf_open(fixture.ptr, fixture.len, &handle));
    defer plinth_gguf_free(handle);

    var v: u64 = undefined;
    try testing.expectEqual(Status.ok, plinth_gguf_get_u64(handle, "test.u32", &v));
    try testing.expectEqual(@as(u64, 4000000000), v);

    var ty: ValueType = undefined;
    try testing.expectEqual(Status.ok, plinth_gguf_metadata_type(handle, "test.tokens", &ty));
    try testing.expectEqual(ValueType.array, ty);

    try testing.expectEqual(Status.not_found, plinth_gguf_get_u64(handle, "nope", &v));
}

test "errors are distinct statuses, and nulls do not crash" {
    var handle: *Handle = undefined;
    const bad = "not a model";
    try testing.expectEqual(Status.not_gguf, plinth_gguf_open(bad.ptr, bad.len, &handle));

    try testing.expectEqual(Status.null_argument, plinth_gguf_open(null, 0, &handle));
    try testing.expectEqual(@as(u32, 0), plinth_gguf_version(null));
    plinth_gguf_free(null);

    try testing.expectEqualStrings("UNKNOWN", std.mem.span(plinth_gguf_type_name(9999)));
    try testing.expectEqualStrings("Q4_K", std.mem.span(plinth_gguf_type_name(12)));
}

test "every status has a message" {
    inline for (@typeInfo(Status).@"enum".fields) |f| {
        try testing.expect(std.mem.len(plinth_gguf_status_message(@enumFromInt(f.value))) > 0);
    }
}
