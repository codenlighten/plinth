//! A complete tokenizer: `tokenizer.json` in, token ids out.
//!
//! Wires the three pieces together in the order HuggingFace applies them:
//! split off added tokens, pre-tokenize each remaining segment into words,
//! then byte-level BPE each word.
//!
//! Scope: byte-level BPE models (GPT-2 and its descendants). A file with a
//! normalizer, a non-ByteLevel pre-tokenizer, or a post-processor that
//! injects tokens is rejected rather than silently mis-tokenized -- see
//! `checkSupported`.

const std = @import("std");
const Bpe = @import("bpe.zig");
const pre_tokenizer = @import("pre_tokenizer.zig");

const Tokenizer = @This();

allocator: std.mem.Allocator,
bpe: Bpe,
/// Literal strings matched before pre-tokenization, longest first.
added: []const Added,

const Added = struct { content: []const u8, id: u32 };

pub const ParseError = error{
    /// The file is not JSON, or not shaped like a tokenizer.json.
    MalformedJson,
    /// `model.merges` is neither "a b" strings nor ["a","b"] pairs.
    MalformedMerges,
    /// Vocabulary ids are not a contiguous 0..n-1 range, so they cannot index
    /// a dense table.
    NonContiguousVocab,
    /// An added token's content is absent from the vocabulary, or present
    /// under a different id. Supporting ids outside the vocabulary would mean
    /// inventing decode behavior, so we refuse instead.
    AddedTokenNotInVocab,
    /// A component this library does not implement. Tokenizing anyway would
    /// produce plausible, wrong ids.
    UnsupportedNormalizer,
    UnsupportedPreTokenizer,
    UnsupportedPostProcessor,
} || Bpe.InitError || std.mem.Allocator.Error;

/// Only the fields we act on; everything else is ignored.
const Schema = struct {
    added_tokens: []const AddedJson = &.{},
    normalizer: ?std.json.Value = null,
    pre_tokenizer: ?std.json.Value = null,
    post_processor: ?std.json.Value = null,
    model: Model,

    const AddedJson = struct { id: u32, content: []const u8 };

    const Model = struct {
        vocab: std.json.ArrayHashMap(u32),
        merges: []const std.json.Value,
    };
};

/// Reject files whose semantics we do not implement.
///
/// GPT-2 has no normalizer, a ByteLevel pre-tokenizer, and a ByteLevel
/// post-processor (which only adjusts offsets -- it injects no tokens). Any
/// other combination changes the output, so failing loudly is the only honest
/// option: a wrong tokenizer produces valid-looking ids that quietly corrupt
/// whatever consumes them.
fn checkSupported(schema: Schema) ParseError!void {
    if (schema.normalizer) |n| {
        if (n != .null) return error.UnsupportedNormalizer;
    }
    if (schema.pre_tokenizer) |p| {
        if (!isType(p, "ByteLevel")) return error.UnsupportedPreTokenizer;
        // add_prefix_space would prepend a space before pre-tokenization,
        // shifting every token in the first word.
        if (boolField(p, "add_prefix_space") orelse false) return error.UnsupportedPreTokenizer;
    }
    if (schema.post_processor) |p| {
        if (p != .null and !isType(p, "ByteLevel")) return error.UnsupportedPostProcessor;
    }
}

fn isType(v: std.json.Value, name: []const u8) bool {
    const obj = if (v == .object) v.object else return false;
    const t = obj.get("type") orelse return false;
    return t == .string and std.mem.eql(u8, t.string, name);
}

fn boolField(v: std.json.Value, name: []const u8) ?bool {
    const obj = if (v == .object) v.object else return null;
    const f = obj.get(name) orelse return null;
    return if (f == .bool) f.bool else null;
}

/// Parse a `tokenizer.json`. `json` is borrowed; nothing retains it.
pub fn initFromJson(allocator: std.mem.Allocator, json: []const u8) ParseError!Tokenizer {
    // Everything the parser produces is scratch: Bpe.init copies what it
    // keeps, so the whole parse tree dies with this arena.
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const parsed = std.json.parseFromSliceLeaky(
        Schema,
        arena,
        json,
        .{ .ignore_unknown_fields = true },
    ) catch return error.MalformedJson;

    try checkSupported(parsed);

    const token_texts = try densifyVocab(arena, parsed.model.vocab);
    const merge_rules = try parseMerges(arena, parsed.model.merges);

    var bpe = try Bpe.init(allocator, token_texts, merge_rules);
    errdefer bpe.deinit();

    const added = try buildAdded(allocator, parsed.added_tokens, &bpe);
    return .{ .allocator = allocator, .bpe = bpe, .added = added };
}

/// vocab is {text: id}; Bpe wants a dense id-indexed table. Requires ids to
/// be exactly 0..n-1 -- a gap would leave an undefined entry, and a duplicate
/// would silently drop a token.
fn densifyVocab(
    arena: std.mem.Allocator,
    vocab: std.json.ArrayHashMap(u32),
) ParseError![]const []const u8 {
    const n = vocab.map.count();
    const texts = try arena.alloc([]const u8, n);
    const filled = try arena.alloc(bool, n);
    @memset(filled, false);

    var it = vocab.map.iterator();
    while (it.next()) |entry| {
        const id = entry.value_ptr.*;
        if (id >= n or filled[id]) return error.NonContiguousVocab;
        texts[id] = entry.key_ptr.*;
        filled[id] = true;
    }
    for (filled) |f| if (!f) return error.NonContiguousVocab;
    return texts;
}

/// Merges are "Ġ t" in files written by older `tokenizers`, and ["Ġ","t"] in
/// newer ones. Both appear in the wild, so accept both.
///
/// Splitting the string form on ' ' is unambiguous: byte-level vocabulary
/// text never contains a literal space (0x20 encodes to Ġ).
fn parseMerges(
    arena: std.mem.Allocator,
    merges: []const std.json.Value,
) ParseError![]const [2][]const u8 {
    const rules = try arena.alloc([2][]const u8, merges.len);
    for (merges, rules) |v, *rule| {
        switch (v) {
            .string => |s| {
                const sp = std.mem.indexOfScalar(u8, s, ' ') orelse return error.MalformedMerges;
                const left = s[0..sp];
                const right = s[sp + 1 ..];
                if (std.mem.indexOfScalar(u8, right, ' ') != null) return error.MalformedMerges;
                if (left.len == 0 or right.len == 0) return error.MalformedMerges;
                rule.* = .{ left, right };
            },
            .array => |a| {
                if (a.items.len != 2) return error.MalformedMerges;
                if (a.items[0] != .string or a.items[1] != .string) return error.MalformedMerges;
                rule.* = .{ a.items[0].string, a.items[1].string };
            },
            else => return error.MalformedMerges,
        }
    }
    return rules;
}

fn buildAdded(
    allocator: std.mem.Allocator,
    tokens: []const Schema.AddedJson,
    bpe: *const Bpe,
) ParseError![]const Added {
    var list = try allocator.alloc(Added, tokens.len);
    var owned: usize = 0;
    errdefer {
        for (list[0..owned]) |a| allocator.free(a.content);
        allocator.free(list);
    }

    for (tokens, 0..) |t, i| {
        // The content is byte-level text here, same as any vocab entry.
        const id = bpe.vocab.get(t.content) orelse return error.AddedTokenNotInVocab;
        if (id != t.id) return error.AddedTokenNotInVocab;
        list[i] = .{ .content = try allocator.dupe(u8, t.content), .id = t.id };
        owned = i + 1;
    }

    // Longest first so matching prefers the longer of two overlapping tokens.
    std.mem.sort(Added, list, {}, struct {
        fn lessThan(_: void, a: Added, b: Added) bool {
            return a.content.len > b.content.len;
        }
    }.lessThan);
    return list;
}

pub fn deinit(self: *Tokenizer) void {
    for (self.added) |a| self.allocator.free(a.content);
    self.allocator.free(self.added);
    self.bpe.deinit();
    self.* = undefined;
}

pub fn tokenCount(self: *const Tokenizer) u32 {
    return self.bpe.tokenCount();
}

pub fn tokenText(self: *const Tokenizer, id: u32) ?[]const u8 {
    return self.bpe.tokenText(id);
}

/// Id of `text` if it is a vocabulary entry verbatim. `text` is byte-level
/// form, so this finds "<|endoftext|>" but not " hello" (which is "Ġhello").
pub fn tokenId(self: *const Tokenizer, text: []const u8) ?u32 {
    return self.bpe.vocab.get(text);
}

pub const EncodeError = pre_tokenizer.Iterator.Error || std.mem.Allocator.Error;

/// Encode `text` to token ids. Caller owns the result.
pub fn encode(self: *const Tokenizer, allocator: std.mem.Allocator, text: []const u8) EncodeError![]u32 {
    var out: std.ArrayList(u32) = .empty;
    errdefer out.deinit(allocator);
    try self.encodeAppend(allocator, text, &out);
    return out.toOwnedSlice(allocator);
}

/// Encode `text`, appending ids to `out`.
pub fn encodeAppend(
    self: *const Tokenizer,
    allocator: std.mem.Allocator,
    text: []const u8,
    out: *std.ArrayList(u32),
) EncodeError!void {
    var segment_start: usize = 0;
    var i: usize = 0;
    while (i < text.len) {
        const hit = self.matchAdded(text, i) orelse {
            i += 1;
            continue;
        };
        // Segments around an added token are pre-tokenized independently, so
        // a space before the token cannot attach to text after it. This is
        // why "a <|endoftext|> b" yields 'a', 'Ġ', <eot>, 'Ġb'.
        try self.encodeSegment(allocator, text[segment_start..i], out);
        try out.append(allocator, hit.id);
        i += hit.content.len;
        segment_start = i;
    }
    try self.encodeSegment(allocator, text[segment_start..], out);
}

fn matchAdded(self: *const Tokenizer, text: []const u8, at: usize) ?Added {
    // Linear over added tokens, which number in the ones for GPT-2-family
    // files. A vocabulary with many would want Aho-Corasick here.
    for (self.added) |a| {
        if (std.mem.startsWith(u8, text[at..], a.content)) return a;
    }
    return null;
}

fn encodeSegment(
    self: *const Tokenizer,
    allocator: std.mem.Allocator,
    text: []const u8,
    out: *std.ArrayList(u32),
) EncodeError!void {
    if (text.len == 0) return;
    var it: pre_tokenizer.Iterator = .{ .text = text };
    while (try it.next()) |word| {
        try self.bpe.encodeWord(allocator, word, out);
    }
}

pub const DecodeError = Bpe.DecodeError;

/// Decode ids back to text. Added tokens decode to their literal content --
/// the equivalent of HuggingFace's `skip_special_tokens=False`.
pub fn decode(self: *const Tokenizer, allocator: std.mem.Allocator, ids: []const u32) DecodeError![]u8 {
    return self.bpe.decode(allocator, ids);
}

// -- tests ------------------------------------------------------------------

const testing = std.testing;

/// The real GPT-2 tokenizer.json, vendored so tests are hermetic.
const gpt2_json = @embedFile("gpt2_tokenizer_json");

fn gpt2() !Tokenizer {
    return initFromJson(testing.allocator, gpt2_json);
}

fn expectIds(t: *const Tokenizer, text: []const u8, want: []const u32) !void {
    const ids = try t.encode(testing.allocator, text);
    defer testing.allocator.free(ids);
    try testing.expectEqualSlices(u32, want, ids);
}

test "loads the real gpt-2 vocabulary" {
    var t = try gpt2();
    defer t.deinit();

    try testing.expectEqual(@as(u32, 50257), t.tokenCount());
    try testing.expectEqual(@as(?u32, 50256), t.tokenId("<|endoftext|>"));
    try testing.expectEqual(@as(usize, 1), t.added.len);
}

test "encodes known gpt-2 token ids" {
    var t = try gpt2();
    defer t.deinit();

    // Verified against HuggingFace tokenizers 0.23.1.
    try expectIds(&t, "hello world", &.{ 31373, 995 });
    try expectIds(&t, " hello", &.{23748});
    try expectIds(&t, "Hello, world! 123", &.{ 15496, 11, 995, 0, 17031 });
    try expectIds(&t, "don't", &.{ 9099, 470 });
}

test "empty input encodes to nothing" {
    var t = try gpt2();
    defer t.deinit();
    try expectIds(&t, "", &.{});
}

test "a lone space is its own token" {
    var t = try gpt2();
    defer t.deinit();
    try expectIds(&t, " ", &.{220});
}

test "added tokens are split out of surrounding text" {
    var t = try gpt2();
    defer t.deinit();

    try expectIds(&t, "<|endoftext|>", &.{50256});
    try expectIds(&t, "a<|endoftext|>b", &.{ 64, 50256, 65 });
}

test "segments around an added token pre-tokenize independently" {
    var t = try gpt2();
    defer t.deinit();

    // The space before <|endoftext|> cannot attach to the "b" after it, so it
    // stands alone as 220 rather than merging into "Ġb".
    try expectIds(&t, "a <|endoftext|> b", &.{ 64, 220, 50256, 275 });
}

test "decode inverts encode" {
    var t = try gpt2();
    defer t.deinit();

    for ([_][]const u8{
        "hello world",
        "Hello, world! 123",
        "a<|endoftext|>b",
        "  spaced  out  ",
        "日本語のテキスト",
        "don't stop believing",
    }) |text| {
        const ids = try t.encode(testing.allocator, text);
        defer testing.allocator.free(ids);
        const back = try t.decode(testing.allocator, ids);
        defer testing.allocator.free(back);
        try testing.expectEqualStrings(text, back);
    }
}

test "invalid utf-8 is rejected" {
    var t = try gpt2();
    defer t.deinit();
    try testing.expectError(error.InvalidUtf8, t.encode(testing.allocator, "\xff\xfe"));
}

test "accepts the newer array form of merges" {
    const json =
        \\{"model": {"vocab": {"a": 0, "b": 1, "ab": 2}, "merges": [["a", "b"]]}}
    ;
    // Fails on byte coverage, not on the merge syntax: reaching
    // IncompleteByteVocab means the array form parsed.
    try testing.expectError(error.IncompleteByteVocab, initFromJson(testing.allocator, json));
}

test "rejects malformed merges" {
    const cases = [_][]const u8{
        \\{"model": {"vocab": {"a": 0}, "merges": [123]}}
        ,
        \\{"model": {"vocab": {"a": 0}, "merges": [["a"]]}}
        ,
        \\{"model": {"vocab": {"a": 0}, "merges": ["nospacehere"]}}
        ,
        \\{"model": {"vocab": {"a": 0}, "merges": ["a b c"]}}
        ,
    };
    for (cases) |json| {
        try testing.expectError(error.MalformedMerges, initFromJson(testing.allocator, json));
    }
}

test "rejects a vocabulary with gaps or duplicate ids" {
    try testing.expectError(error.NonContiguousVocab, initFromJson(testing.allocator,
        \\{"model": {"vocab": {"a": 0, "b": 2}, "merges": []}}
    ));
    try testing.expectError(error.NonContiguousVocab, initFromJson(testing.allocator,
        \\{"model": {"vocab": {"a": 0, "b": 0}, "merges": []}}
    ));
}

test "rejects components that would change the output" {
    try testing.expectError(error.UnsupportedNormalizer, initFromJson(testing.allocator,
        \\{"normalizer": {"type": "NFC"}, "model": {"vocab": {"a": 0}, "merges": []}}
    ));
    try testing.expectError(error.UnsupportedPreTokenizer, initFromJson(testing.allocator,
        \\{"pre_tokenizer": {"type": "Whitespace"}, "model": {"vocab": {"a": 0}, "merges": []}}
    ));
    // add_prefix_space would shift every token in the first word.
    try testing.expectError(error.UnsupportedPreTokenizer, initFromJson(testing.allocator,
        \\{"pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": true}, "model": {"vocab": {"a": 0}, "merges": []}}
    ));
    try testing.expectError(error.UnsupportedPostProcessor, initFromJson(testing.allocator,
        \\{"post_processor": {"type": "TemplateProcessing"}, "model": {"vocab": {"a": 0}, "merges": []}}
    ));
}

/// A minimal but *valid* tokenizer.json: all 256 byte-level tokens at ids
/// 0..255, no merges. Lets a test reach checks that come after byte-coverage
/// validation. Caller owns the result.
fn minimalJson(allocator: std.mem.Allocator, added_tokens: []const u8, extra_vocab: []const u8) ![]u8 {
    const byte_level = @import("byte_level.zig");

    var buf: std.ArrayList(u8) = .empty;
    errdefer buf.deinit(allocator);

    try buf.print(allocator, "{{\"added_tokens\":{s},\"model\":{{\"vocab\":{{", .{added_tokens});
    var utf8: [4]u8 = undefined;
    for (0..256) |b| {
        const len = try std.unicode.utf8Encode(byte_level.byte_to_code[b], &utf8);
        if (b != 0) try buf.append(allocator, ',');
        try buf.append(allocator, '"');
        // Byte-level text is printable by construction, so `"` and `\` are
        // the only characters JSON needs escaped here.
        for (utf8[0..len]) |c| {
            if (c == '"' or c == '\\') try buf.append(allocator, '\\');
            try buf.append(allocator, c);
        }
        try buf.print(allocator, "\":{d}", .{b});
    }
    try buf.print(allocator, "{s}}},\"merges\":[]}}}}", .{extra_vocab});
    return buf.toOwnedSlice(allocator);
}

test "the minimal fixture is itself valid" {
    // Guards the tests below: if this stopped loading, they would pass for
    // the wrong reason.
    const json = try minimalJson(testing.allocator, "[]", "");
    defer testing.allocator.free(json);

    var t = try initFromJson(testing.allocator, json);
    defer t.deinit();
    try testing.expectEqual(@as(u32, 256), t.tokenCount());
    try expectIds(&t, "hi", &.{ 'h', 'i' });
}

test "rejects an added token that is not in the vocabulary" {
    const json = try minimalJson(testing.allocator,
        \\[{"id": 256, "content": "<|nope|>", "special": true}]
    , "");
    defer testing.allocator.free(json);

    try testing.expectError(error.AddedTokenNotInVocab, initFromJson(testing.allocator, json));
}

test "rejects an added token whose id contradicts the vocabulary" {
    // "<|eot|>" is in the vocabulary at 256, but added_tokens claims 99.
    const json = try minimalJson(testing.allocator,
        \\[{"id": 99, "content": "<|eot|>", "special": true}]
    ,
        \\,"<|eot|>":256
    );
    defer testing.allocator.free(json);

    try testing.expectError(error.AddedTokenNotInVocab, initFromJson(testing.allocator, json));
}

test "matches the longest added token when two overlap" {
    const json = try minimalJson(testing.allocator,
        \\[{"id": 256, "content": "<|eot|>"}, {"id": 257, "content": "<|eot|><|eot|>"}]
    ,
        \\,"<|eot|>":256,"<|eot|><|eot|>":257
    );
    defer testing.allocator.free(json);

    var t = try initFromJson(testing.allocator, json);
    defer t.deinit();

    // Not {256, 256}: the longer token wins.
    try expectIds(&t, "<|eot|><|eot|>", &.{257});
}

test "rejects non-json" {
    try testing.expectError(error.MalformedJson, initFromJson(testing.allocator, "not json"));
    try testing.expectError(error.MalformedJson, initFromJson(testing.allocator, "{}"));
}
