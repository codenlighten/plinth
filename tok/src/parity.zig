//! Differential tests against the reference implementations.
//!
//! The unit tests elsewhere prove each piece is self-consistent. They cannot
//! prove agreement with GPT-2 -- a hand-written branch order or merge loop can
//! be wrong in ways that still look reasonable, still roundtrip, and still
//! pass every test written by the same person who wrote the bug. These replay
//! output recorded from the reference implementations themselves.
//!
//! Two layers, deliberately separate. `pretok_cases` isolates pre-tokenization
//! against GPT-2's verbatim regex, so a split bug points at the state machine.
//! `encode_cases` covers the whole pipeline against HuggingFace `tokenizers`,
//! so a merge-order bug does not masquerade as a split bug.
//!
//! Regenerate:
//!   python3 tools/gen_pretok_cases.py > test/pretok_cases.txt
//!   python3 tools/gen_encode_cases.py > test/encode_cases.txt

const std = @import("std");
const pre_tokenizer = @import("pre_tokenizer.zig");
const Tokenizer = @import("tokenizer.zig");
const case_file = @import("case_file.zig");

const testing = std.testing;

/// Below the count each file actually holds. Guards against the embed or the
/// parser silently yielding nothing: a vacuously passing parity test is worse
/// than no parity test, because it reads as proof.
const min_pretok_cases = 3000;
const min_encode_cases = 3000;

fn dumpHex(label: []const u8, text: []const u8) void {
    std.debug.print("{s}", .{label});
    for (text) |b| std.debug.print("{x:0>2}", .{b});
    std.debug.print(" '{s}'\n", .{text});
}

test "pre-tokenizer matches the GPT-2 reference regex" {
    const allocator = testing.allocator;

    var parser = case_file.Parser.init(allocator, @embedFile("pretok_cases"));
    defer parser.deinit();

    var checked: usize = 0;
    while (try parser.next()) |case| : (checked += 1) {
        const words = try pre_tokenizer.split(allocator, case.text);
        defer allocator.free(words);

        var ok = words.len == case.nums.len;
        if (ok) for (words, case.nums) |w, want| {
            if (w.len != want) {
                ok = false;
                break;
            }
        };
        if (!ok) {
            // A bare count mismatch says nothing about which branch misfired.
            dumpHex("\ninput ", case.text);
            std.debug.print("  ours:  ", .{});
            for (words) |w| std.debug.print("{d}:'{s}' ", .{ w.len, w });
            std.debug.print("\n  gpt-2: ", .{});
            for (case.nums) |n| std.debug.print("{d} ", .{n});
            std.debug.print("\n", .{});
            return error.PreTokenizerDisagreesWithReference;
        }
    }
    try testing.expect(checked >= min_pretok_cases);
}

test "encode matches HuggingFace tokenizers on real gpt-2 vocabulary" {
    const allocator = testing.allocator;

    var tok = try Tokenizer.initFromJson(allocator, @embedFile("gpt2_tokenizer_json"));
    defer tok.deinit();

    var parser = case_file.Parser.init(allocator, @embedFile("encode_cases"));
    defer parser.deinit();

    var checked: usize = 0;
    while (try parser.next()) |case| : (checked += 1) {
        const ids = try tok.encode(allocator, case.text);
        defer allocator.free(ids);

        var ok = ids.len == case.nums.len;
        if (ok) for (ids, case.nums) |got, want| {
            if (got != want) {
                ok = false;
                break;
            }
        };
        if (!ok) {
            dumpHex("\ninput ", case.text);
            std.debug.print("  ours:  ", .{});
            for (ids) |id| std.debug.print("{d}:'{s}' ", .{ id, tok.tokenText(id) orelse "?" });
            std.debug.print("\n  hf:    ", .{});
            for (case.nums) |n| {
                const t = tok.tokenText(@intCast(n)) orelse "?";
                std.debug.print("{d}:'{s}' ", .{ n, t });
            }
            std.debug.print("\n", .{});
            return error.EncodeDisagreesWithReference;
        }
    }
    try testing.expect(checked >= min_encode_cases);
}

test "decode inverts the reference ids" {
    // Every oracle case roundtrips through HF (gen_encode_cases.py asserts
    // it), so decoding the *reference* ids must reproduce the input. This
    // checks decode against the reference rather than against our own encode,
    // which a shared bug could satisfy trivially.
    const allocator = testing.allocator;

    var tok = try Tokenizer.initFromJson(allocator, @embedFile("gpt2_tokenizer_json"));
    defer tok.deinit();

    var parser = case_file.Parser.init(allocator, @embedFile("encode_cases"));
    defer parser.deinit();

    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(allocator);

    var checked: usize = 0;
    while (try parser.next()) |case| : (checked += 1) {
        ids.clearRetainingCapacity();
        for (case.nums) |n| try ids.append(allocator, @intCast(n));

        const text = try tok.decode(allocator, ids.items);
        defer allocator.free(text);

        testing.expectEqualStrings(case.text, text) catch |err| {
            dumpHex("\ninput ", case.text);
            return err;
        };
    }
    try testing.expect(checked >= min_encode_cases);
}
