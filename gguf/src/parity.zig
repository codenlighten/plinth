//! Differential test against the `gguf` reference reader.
//!
//! The parser's own tests use a Zig writer, so they only prove the parser
//! agrees with itself. This parses the exact bytes the reference writer
//! produced and checks every field against what the reference *reader* sees:
//! alignment, each metadata key's type and value, and each tensor's type,
//! shape, absolute offset, and byte length. Those two -- writer and reader --
//! are the code every real GGUF model passed through.
//!
//! Regenerate fixture and oracle:
//!   python3 tools/gen_gguf_fixture.py test/fixtures

const std = @import("std");
const Gguf = @import("gguf.zig");

const fixture = @embedFile("parity_gguf");
const oracle = @embedFile("parity_txt");

const testing = std.testing;

/// Upper-case on-wire type names, matching the reference's GGUFValueType.name.
fn typeName(t: Gguf.Type) []const u8 {
    return switch (t) {
        .uint8 => "UINT8",
        .int8 => "INT8",
        .uint16 => "UINT16",
        .int16 => "INT16",
        .uint32 => "UINT32",
        .int32 => "INT32",
        .float32 => "FLOAT32",
        .bool => "BOOL",
        .string => "STRING",
        .array => "ARRAY",
        .uint64 => "UINT64",
        .int64 => "INT64",
        .float64 => "FLOAT64",
    };
}

/// Write a scalar exactly as the oracle formats it (see fmt_value in the
/// generator): integers decimal, bools 1/0, floats Python-repr-style, strings
/// verbatim. The fixture's floats are exact binary fractions, so `{d}` and
/// Python `repr` agree without rounding ambiguity.
fn writeScalar(w: *std.ArrayList(u8), a: std.mem.Allocator, v: Gguf.Value) !void {
    switch (v) {
        .uint8 => |x| try w.print(a, "{d}", .{x}),
        .int8 => |x| try w.print(a, "{d}", .{x}),
        .uint16 => |x| try w.print(a, "{d}", .{x}),
        .int16 => |x| try w.print(a, "{d}", .{x}),
        .uint32 => |x| try w.print(a, "{d}", .{x}),
        .int32 => |x| try w.print(a, "{d}", .{x}),
        .uint64 => |x| try w.print(a, "{d}", .{x}),
        .int64 => |x| try w.print(a, "{d}", .{x}),
        .float32 => |x| try w.print(a, "{d}", .{x}),
        .float64 => |x| try w.print(a, "{d}", .{x}),
        .bool => |x| try w.appendSlice(a, if (x) "1" else "0"),
        .string => |x| try w.appendSlice(a, x),
        .array => unreachable, // arrays are formatted by the caller
    }
}

/// Reconstruct the oracle's post-key payload for a value: for a scalar,
/// "<TYPE>\t<value>"; for an array, "ARRAY:<ELEM>\t<len>\t<v1>\x1f<v2>...".
fn formatValue(w: *std.ArrayList(u8), a: std.mem.Allocator, v: Gguf.Value) !void {
    switch (v) {
        .array => |arr| {
            try w.print(a, "ARRAY:{s}\t{d}\t", .{ typeName(arr.elem_type), arr.items.len });
            for (arr.items, 0..) |item, i| {
                if (i != 0) try w.append(a, 0x1f); // unit separator
                try writeScalar(w, a, item);
            }
        },
        else => {
            try w.print(a, "{s}\t", .{typeName(v)});
            try writeScalar(w, a, v);
        },
    }
}

/// Split "field\tfield\t..." returning the value after the nth tab, and the
/// segment before it. Minimal, purpose-built for this fixed format.
const Line = struct {
    fields: [8][]const u8,
    n: usize,

    fn parse(line: []const u8) Line {
        var l: Line = .{ .fields = undefined, .n = 0 };
        var it = std.mem.splitScalar(u8, line, '\t');
        while (it.next()) |f| {
            if (l.n == l.fields.len) break;
            l.fields[l.n] = f;
            l.n += 1;
        }
        return l;
    }
};

test "parses the reference fixture identically to the gguf reader" {
    const a = testing.allocator;

    var g = try Gguf.parse(a, fixture);
    defer g.deinit();

    var scratch: std.ArrayList(u8) = .empty;
    defer scratch.deinit(a);

    var meta_checked: usize = 0;
    var tensors_checked: usize = 0;
    var saw_alignment = false;
    var expected_meta: ?usize = null;
    var expected_tensors: ?usize = null;

    var lines = std.mem.splitScalar(u8, oracle, '\n');
    while (lines.next()) |raw| {
        if (raw.len == 0) continue;
        const line = Line.parse(raw);

        if (std.mem.eql(u8, line.fields[0], "alignment")) {
            const want = try std.fmt.parseInt(u32, line.fields[1], 10);
            try testing.expectEqual(want, g.alignment);
            saw_alignment = true;
        } else if (std.mem.eql(u8, line.fields[0], "byte_order")) {
            // 'I' = little-endian (Intel). The parser is LE-only; a big-endian
            // fixture would mean the generator changed underneath us.
            try testing.expectEqualStrings("I", line.fields[1]);
        } else if (std.mem.eql(u8, line.fields[0], "metadata_count")) {
            expected_meta = try std.fmt.parseInt(usize, line.fields[1], 10);
        } else if (std.mem.eql(u8, line.fields[0], "tensor_count")) {
            expected_tensors = try std.fmt.parseInt(usize, line.fields[1], 10);
            try testing.expectEqual(expected_tensors.?, g.tensors.len);
        } else if (std.mem.eql(u8, line.fields[0], "KV")) {
            const key = line.fields[1];
            const value = g.get(key) orelse {
                std.debug.print("\nmissing metadata key: {s}\n", .{key});
                return error.MissingKey;
            };
            // Rebuild the oracle payload (everything after "KV\t<key>\t") and
            // compare byte-for-byte.
            scratch.clearRetainingCapacity();
            try formatValue(&scratch, a, value);

            const prefix_len = "KV".len + 1 + key.len + 1;
            const want = raw[prefix_len..];
            testing.expectEqualStrings(want, scratch.items) catch |err| {
                std.debug.print("\nkey {s}\n  want: {s}\n  ours: {s}\n", .{ key, want, scratch.items });
                return err;
            };
            meta_checked += 1;
        } else if (std.mem.eql(u8, line.fields[0], "T")) {
            const name = line.fields[1];
            const t = g.tensorByName(name) orelse {
                std.debug.print("\nmissing tensor: {s}\n", .{name});
                return error.MissingTensor;
            };
            try testing.expectEqualStrings(line.fields[2], t.type_name);
            try testing.expectEqual(try std.fmt.parseInt(u32, line.fields[3], 10), t.type_id);

            // dims: comma-separated, file order.
            scratch.clearRetainingCapacity();
            for (t.dims, 0..) |d, i| {
                if (i != 0) try scratch.append(a, ',');
                try scratch.print(a, "{d}", .{d});
            }
            try testing.expectEqualStrings(line.fields[4], scratch.items);

            try testing.expectEqual(try std.fmt.parseInt(usize, line.fields[5], 10), t.file_offset);
            try testing.expectEqual(try std.fmt.parseInt(usize, line.fields[6], 10), t.byte_len);
            tensors_checked += 1;
        }
    }

    // The oracle must have actually been consumed -- a failed embed or a
    // format drift would otherwise pass vacuously.
    try testing.expect(saw_alignment);
    try testing.expectEqual(expected_meta.?, meta_checked);
    try testing.expectEqual(expected_tensors.?, tensors_checked);
    try testing.expect(meta_checked >= 15);
    try testing.expect(tensors_checked >= 5);
}

test "tensor data slices stay in bounds and have the right length" {
    const a = testing.allocator;
    var g = try Gguf.parse(a, fixture);
    defer g.deinit();

    for (g.tensors) |*t| {
        const data = g.tensorData(t);
        try testing.expectEqual(t.byte_len, data.len);
        // The slice lies inside the fixture buffer.
        const base = @intFromPtr(fixture.ptr);
        const start = @intFromPtr(data.ptr);
        try testing.expect(start >= base and start + data.len <= base + fixture.len);
    }
}
