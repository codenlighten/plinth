//! Byte-pair encoding over token ids.
//!
//! Merge rules arrive as string pairs ("Ġ t"), but this resolves them to
//! `(u32, u32) -> {rank, id}` at construction. The merge loop then compares
//! integers and never concatenates or hashes a string, which is where a
//! native tokenizer earns its keep over the reference implementations.
//!
//! This operates on single pre-tokenized words. Splitting text into words is
//! the caller's job — see `pre_tokenizer.zig`.

const std = @import("std");
const byte_level = @import("byte_level.zig");

const Bpe = @This();

/// A resolved merge rule: `rank` is priority (lower applies first, matching
/// the order rules appear in the vocabulary file), `id` is the token the pair
/// collapses into.
const Merge = struct { rank: u32, id: u32 };

allocator: std.mem.Allocator,
/// id -> byte-level token text. Owned; index is the token id.
tokens: []const []const u8,
/// byte-level token text -> id. Keys borrow from `tokens`.
vocab: std.StringHashMapUnmanaged(u32),
/// Packed (left, right) id pair -> merge. See `pairKey`.
merges: std.AutoHashMapUnmanaged(u64, Merge),
/// Raw byte -> id of the single-character token it encodes to. A complete
/// byte-level vocabulary covers all 256, which is what makes this tokenizer
/// total: no input is unrepresentable, so there is no unknown-token path.
byte_token: [256]u32,

pub const InitError = error{
    /// A byte's single-character token is missing, so some inputs would be
    /// unencodable. The vocabulary is not byte-level complete.
    IncompleteByteVocab,
    /// A merge rule names a token outside the vocabulary.
    UnknownMergeToken,
    /// A merge rule's two halves do not concatenate to a real token.
    UnmergeableRule,
    /// Two vocabulary entries share the same text.
    DuplicateToken,
} || std.mem.Allocator.Error;

fn pairKey(left: u32, right: u32) u64 {
    return (@as(u64, left) << 32) | @as(u64, right);
}

/// `token_texts[i]` is the byte-level text of token id `i`. `merge_rules` are
/// byte-level halves in priority order, most preferred first.
///
/// Both are borrowed; this copies what it needs.
pub fn init(
    allocator: std.mem.Allocator,
    token_texts: []const []const u8,
    merge_rules: []const [2][]const u8,
) InitError!Bpe {
    var tokens = try allocator.alloc([]const u8, token_texts.len);
    var owned: usize = 0;
    errdefer {
        for (tokens[0..owned]) |t| allocator.free(t);
        allocator.free(tokens);
    }
    for (token_texts, 0..) |text, i| {
        tokens[i] = try allocator.dupe(u8, text);
        owned = i + 1;
    }

    var vocab: std.StringHashMapUnmanaged(u32) = .empty;
    errdefer vocab.deinit(allocator);
    try vocab.ensureTotalCapacity(allocator, @intCast(tokens.len));
    for (tokens, 0..) |text, id| {
        const gop = vocab.getOrPutAssumeCapacity(text);
        if (gop.found_existing) return error.DuplicateToken;
        gop.value_ptr.* = @intCast(id);
    }

    // Every byte must be individually representable.
    var byte_token: [256]u32 = undefined;
    var buf: [4]u8 = undefined;
    for (0..256) |b| {
        const len = std.unicode.utf8Encode(byte_level.byte_to_code[b], &buf) catch unreachable;
        byte_token[b] = vocab.get(buf[0..len]) orelse return error.IncompleteByteVocab;
    }

    var merges: std.AutoHashMapUnmanaged(u64, Merge) = .empty;
    errdefer merges.deinit(allocator);
    try merges.ensureTotalCapacity(allocator, @intCast(merge_rules.len));

    var concat: std.ArrayList(u8) = .empty;
    defer concat.deinit(allocator);

    for (merge_rules, 0..) |rule, rank| {
        const left = vocab.get(rule[0]) orelse return error.UnknownMergeToken;
        const right = vocab.get(rule[1]) orelse return error.UnknownMergeToken;

        concat.clearRetainingCapacity();
        try concat.appendSlice(allocator, rule[0]);
        try concat.appendSlice(allocator, rule[1]);
        const merged = vocab.get(concat.items) orelse return error.UnmergeableRule;

        // A duplicate rule keeps its first (higher-priority) rank.
        const gop = merges.getOrPutAssumeCapacity(pairKey(left, right));
        if (!gop.found_existing) {
            gop.value_ptr.* = .{ .rank = @intCast(rank), .id = merged };
        }
    }

    return .{
        .allocator = allocator,
        .tokens = tokens,
        .vocab = vocab,
        .merges = merges,
        .byte_token = byte_token,
    };
}

pub fn deinit(self: *Bpe) void {
    for (self.tokens) |t| self.allocator.free(t);
    self.allocator.free(self.tokens);
    self.vocab.deinit(self.allocator);
    self.merges.deinit(self.allocator);
    self.* = undefined;
}

pub fn tokenCount(self: *const Bpe) u32 {
    return @intCast(self.tokens.len);
}

/// Text of a token id, in byte-level form. Borrowed from `self`.
pub fn tokenText(self: *const Bpe, id: u32) ?[]const u8 {
    if (id >= self.tokens.len) return null;
    return self.tokens[id];
}

/// Encode one pre-tokenized word, appending its ids to `out`.
///
/// The word is raw bytes; byte-level mapping happens here. Never fails on
/// content — a complete byte vocabulary makes every input representable.
pub fn encodeWord(
    self: *const Bpe,
    allocator: std.mem.Allocator,
    word: []const u8,
    out: *std.ArrayList(u32),
) std.mem.Allocator.Error!void {
    if (word.len == 0) return;

    const start = out.items.len;
    try out.ensureUnusedCapacity(allocator, word.len);
    for (word) |b| out.appendAssumeCapacity(self.byte_token[b]);
    const symbols = out.items[start..];

    // Repeatedly apply the lowest-ranked merge until none applies.
    //
    // Rescanning the whole word per merge is O(n^2) in word length. Words are
    // short enough after pre-tokenization that this beats a heap in practice,
    // and it is transparently the reference semantics. Revisit only against a
    // benchmark.
    var len = symbols.len;
    while (len > 1) {
        var best: ?struct { at: usize, merge: Merge } = null;
        for (0..len - 1) |i| {
            const m = self.merges.get(pairKey(symbols[i], symbols[i + 1])) orelse continue;
            if (best == null or m.rank < best.?.merge.rank) {
                best = .{ .at = i, .merge = m };
            }
        }
        const winner = best orelse break;

        symbols[winner.at] = winner.merge.id;
        std.mem.copyForwards(u32, symbols[winner.at + 1 .. len - 1], symbols[winner.at + 2 .. len]);
        len -= 1;
    }

    out.shrinkRetainingCapacity(start + len);
}

pub const DecodeError = error{UnknownTokenId} || byte_level.DecodeError || std.mem.Allocator.Error;

/// Decode ids back to the original bytes. Caller owns the result.
pub fn decode(self: *const Bpe, allocator: std.mem.Allocator, ids: []const u32) DecodeError![]u8 {
    var staged: std.ArrayList(u8) = .empty;
    defer staged.deinit(allocator);

    for (ids) |id| {
        const text = self.tokenText(id) orelse return error.UnknownTokenId;
        try staged.appendSlice(allocator, text);
    }
    return byte_level.decode(allocator, staged.items);
}

// -- tests ------------------------------------------------------------------

/// A vocabulary covering all 256 bytes, plus whatever extra tokens a test
/// needs. Merge rules are given as "left right" for readability.
const Fixture = struct {
    bpe: Bpe,
    arena: std.heap.ArenaAllocator,

    fn init(extra: []const []const u8, rules: []const [2][]const u8) !Fixture {
        var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
        errdefer arena.deinit();
        const a = arena.allocator();

        var texts: std.ArrayList([]const u8) = .empty;
        var buf: [4]u8 = undefined;
        for (0..256) |b| {
            const len = std.unicode.utf8Encode(byte_level.byte_to_code[b], &buf) catch unreachable;
            try texts.append(a, try a.dupe(u8, buf[0..len]));
        }
        try texts.appendSlice(a, extra);

        return .{
            .bpe = try Bpe.init(std.testing.allocator, texts.items, rules),
            .arena = arena,
        };
    }

    fn deinit(self: *Fixture) void {
        self.bpe.deinit();
        self.arena.deinit();
    }

    fn encode(self: *const Fixture, word: []const u8) !std.ArrayList(u32) {
        var out: std.ArrayList(u32) = .empty;
        errdefer out.deinit(std.testing.allocator);
        try self.bpe.encodeWord(std.testing.allocator, word, &out);
        return out;
    }
};

test "no merge rules leaves one token per byte" {
    var f = try Fixture.init(&.{}, &.{});
    defer f.deinit();

    var ids = try f.encode("abc");
    defer ids.deinit(std.testing.allocator);
    try std.testing.expectEqual(@as(usize, 3), ids.items.len);
}

test "a merge rule collapses its pair" {
    var f = try Fixture.init(&.{"ab"}, &.{.{ "a", "b" }});
    defer f.deinit();

    var ids = try f.encode("ab");
    defer ids.deinit(std.testing.allocator);
    try std.testing.expectEqual(@as(usize, 1), ids.items.len);
    try std.testing.expectEqualStrings("ab", f.bpe.tokenText(ids.items[0]).?);
}

test "rank decides which merge applies first" {
    // "abc" could go (ab)c or a(bc). The lower rank must win, so the same
    // vocabulary with reordered rules must produce different results.
    {
        var f = try Fixture.init(&.{ "ab", "bc", "abc" }, &.{ .{ "a", "b" }, .{ "b", "c" } });
        defer f.deinit();
        var ids = try f.encode("abc");
        defer ids.deinit(std.testing.allocator);
        // (ab) first, then no rule for (ab, c) -> two tokens.
        try std.testing.expectEqual(@as(usize, 2), ids.items.len);
        try std.testing.expectEqualStrings("ab", f.bpe.tokenText(ids.items[0]).?);
        try std.testing.expectEqualStrings("c", f.bpe.tokenText(ids.items[1]).?);
    }
    {
        var f = try Fixture.init(&.{ "ab", "bc", "abc" }, &.{ .{ "b", "c" }, .{ "a", "b" } });
        defer f.deinit();
        var ids = try f.encode("abc");
        defer ids.deinit(std.testing.allocator);
        try std.testing.expectEqual(@as(usize, 2), ids.items.len);
        try std.testing.expectEqualStrings("a", f.bpe.tokenText(ids.items[0]).?);
        try std.testing.expectEqualStrings("bc", f.bpe.tokenText(ids.items[1]).?);
    }
}

test "merges apply transitively" {
    var f = try Fixture.init(&.{ "ab", "abc" }, &.{ .{ "a", "b" }, .{ "ab", "c" } });
    defer f.deinit();

    var ids = try f.encode("abc");
    defer ids.deinit(std.testing.allocator);
    try std.testing.expectEqual(@as(usize, 1), ids.items.len);
    try std.testing.expectEqualStrings("abc", f.bpe.tokenText(ids.items[0]).?);
}

test "repeated pairs all merge" {
    var f = try Fixture.init(&.{"aa"}, &.{.{ "a", "a" }});
    defer f.deinit();

    var ids = try f.encode("aaaa");
    defer ids.deinit(std.testing.allocator);
    try std.testing.expectEqual(@as(usize, 2), ids.items.len);
    for (ids.items) |id| try std.testing.expectEqualStrings("aa", f.bpe.tokenText(id).?);
}

test "space is encodable and merges like any other byte" {
    var f = try Fixture.init(&.{"Ġa"}, &.{.{ "Ġ", "a" }});
    defer f.deinit();

    var ids = try f.encode(" a");
    defer ids.deinit(std.testing.allocator);
    try std.testing.expectEqual(@as(usize, 1), ids.items.len);
    try std.testing.expectEqualStrings("Ġa", f.bpe.tokenText(ids.items[0]).?);
}

test "encodeWord appends rather than overwriting" {
    var f = try Fixture.init(&.{}, &.{});
    defer f.deinit();

    var out: std.ArrayList(u32) = .empty;
    defer out.deinit(std.testing.allocator);
    try f.bpe.encodeWord(std.testing.allocator, "ab", &out);
    try f.bpe.encodeWord(std.testing.allocator, "cd", &out);
    try std.testing.expectEqual(@as(usize, 4), out.items.len);
}

test "empty word yields nothing" {
    var f = try Fixture.init(&.{}, &.{});
    defer f.deinit();

    var ids = try f.encode("");
    defer ids.deinit(std.testing.allocator);
    try std.testing.expectEqual(@as(usize, 0), ids.items.len);
}

test "roundtrips arbitrary bytes including non-utf8" {
    var f = try Fixture.init(&.{"ab"}, &.{.{ "a", "b" }});
    defer f.deinit();

    const word = "ab\x00\xff\x80 \xc3";
    var ids = try f.encode(word);
    defer ids.deinit(std.testing.allocator);

    const back = try f.bpe.decode(std.testing.allocator, ids.items);
    defer std.testing.allocator.free(back);
    try std.testing.expectEqualSlices(u8, word, back);
}

test "decode rejects an out-of-range id" {
    var f = try Fixture.init(&.{}, &.{});
    defer f.deinit();
    try std.testing.expectError(error.UnknownTokenId, f.bpe.decode(std.testing.allocator, &.{99_999}));
}

test "init rejects a vocabulary missing byte coverage" {
    const partial = [_][]const u8{ "a", "b" };
    try std.testing.expectError(
        error.IncompleteByteVocab,
        Bpe.init(std.testing.allocator, &partial, &.{}),
    );
}

test "init rejects a merge rule naming an unknown token" {
    try std.testing.expectError(
        error.UnknownMergeToken,
        Fixture.init(&.{}, &.{.{ "zz", "a" }}),
    );
}

test "init rejects a merge rule with no resulting token" {
    try std.testing.expectError(
        error.UnmergeableRule,
        Fixture.init(&.{}, &.{.{ "a", "b" }}),
    );
}

test "init rejects duplicate vocabulary entries" {
    try std.testing.expectError(
        error.DuplicateToken,
        Fixture.init(&.{ "dup", "dup" }, &.{}),
    );
}
