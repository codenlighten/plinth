//! GPT-2 byte-level encoding.
//!
//! Byte-level BPE cannot put raw bytes in the vocabulary: whitespace and
//! control bytes would be unprintable in the vocab file, and byte 0x20 is
//! needed as a word delimiter. GPT-2 sidesteps this by mapping all 256 bytes
//! onto printable codepoints. Bytes that are already printable map to
//! themselves; the remaining 68 map to U+0100 and up.
//!
//! Vocabulary strings are therefore UTF-8 of these mapped codepoints, never
//! the original bytes. `Ġ` (U+0120) is byte 0x20 — the reason merge rules
//! look like "Ġ t".

const std = @import("std");

/// Byte -> codepoint. Identity over the printable ranges, U+0100+n otherwise.
pub const byte_to_code: [256]u21 = blk: {
    @setEvalBranchQuota(10_000);
    var table: [256]u21 = undefined;
    var assigned = [_]bool{false} ** 256;

    // The three ranges GPT-2 considers already-printable.
    for ([_][2]u8{ .{ '!', '~' }, .{ 0xA1, 0xAC }, .{ 0xAE, 0xFF } }) |range| {
        var b: u21 = range[0];
        while (b <= range[1]) : (b += 1) {
            table[b] = b;
            assigned[b] = true;
        }
    }

    var n: u21 = 0;
    for (0..256) |b| {
        if (!assigned[b]) {
            table[b] = 0x100 + n;
            n += 1;
        }
    }
    break :blk table;
};

/// Codepoint -> byte, the inverse of `byte_to_code`. Codepoints outside the
/// mapped set are absent; a vocabulary containing one is malformed.
pub const code_to_byte: std.StaticStringMap(u8) = blk: {
    @setEvalBranchQuota(100_000);
    var entries: [256]struct { []const u8, u8 } = undefined;
    for (0..256) |b| {
        var buf: [4]u8 = undefined;
        const len = std.unicode.utf8Encode(byte_to_code[b], &buf) catch unreachable;
        // Each entry needs its own backing storage that outlives this block.
        const owned = buf[0..len].*;
        entries[b] = .{ &owned, @intCast(b) };
    }
    break :blk std.StaticStringMap(u8).initComptime(entries);
};

/// Longest UTF-8 encoding of any mapped codepoint. U+0100..U+0143 encode to
/// two bytes, so a byte never expands past this.
pub const max_code_len = 2;

/// Encode raw bytes into their byte-level UTF-8 representation.
/// Caller owns the returned memory.
pub fn encode(allocator: std.mem.Allocator, bytes: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.ensureTotalCapacity(allocator, bytes.len);

    var buf: [4]u8 = undefined;
    for (bytes) |b| {
        const len = std.unicode.utf8Encode(byte_to_code[b], &buf) catch unreachable;
        try out.appendSlice(allocator, buf[0..len]);
    }
    return out.toOwnedSlice(allocator);
}

pub const DecodeError = error{InvalidByteLevelText};

/// Decode byte-level UTF-8 back into the original bytes.
/// Caller owns the returned memory.
pub fn decode(allocator: std.mem.Allocator, text: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);

    var view = std.unicode.Utf8View.init(text) catch return error.InvalidByteLevelText;
    var it = view.iterator();
    while (it.nextCodepointSlice()) |slice| {
        const b = code_to_byte.get(slice) orelse return error.InvalidByteLevelText;
        try out.append(allocator, b);
    }
    return out.toOwnedSlice(allocator);
}

test "printable bytes map to themselves" {
    try std.testing.expectEqual(@as(u21, 'a'), byte_to_code['a']);
    try std.testing.expectEqual(@as(u21, '!'), byte_to_code['!']);
    try std.testing.expectEqual(@as(u21, '~'), byte_to_code['~']);
}

test "space maps to U+0120, the Ġ in merge rules" {
    try std.testing.expectEqual(@as(u21, 0x120), byte_to_code[' ']);
}

test "byte_to_code is injective" {
    var seen = std.AutoHashMap(u21, void).init(std.testing.allocator);
    defer seen.deinit();
    for (byte_to_code) |code| {
        const gop = try seen.getOrPut(code);
        try std.testing.expect(!gop.found_existing);
    }
}

test "roundtrip over every byte" {
    const alloc = std.testing.allocator;
    var all: [256]u8 = undefined;
    for (0..256) |i| all[i] = @intCast(i);

    const encoded = try encode(alloc, &all);
    defer alloc.free(encoded);
    const decoded = try decode(alloc, encoded);
    defer alloc.free(decoded);

    try std.testing.expectEqualSlices(u8, &all, decoded);
}

test "encodes the known GPT-2 representation" {
    const alloc = std.testing.allocator;
    const encoded = try encode(alloc, " hello");
    defer alloc.free(encoded);
    try std.testing.expectEqualStrings("Ġhello", encoded);
}

test "rejects text outside the mapped codepoint set" {
    const alloc = std.testing.allocator;
    try std.testing.expectError(error.InvalidByteLevelText, decode(alloc, "日"));
}
