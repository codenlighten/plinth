//! GPT-2 pre-tokenization: splitting text into words before BPE runs.
//!
//! This is part of the tokenizer's definition, not an optimization. BPE never
//! merges across a split, so a wrong split produces wrong tokens even with a
//! perfect merge loop.
//!
//! The reference is this regex, applied repeatedly from left to right:
//!
//!     's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
//!
//! Alternation is ordered, so the *first* branch that matches wins -- not the
//! longest. Each branch below is hand-written in that order. Rather than
//! pulling in a regex engine, the structure is exploited directly: the two
//! ` ?x+` branches can't overlap (a space is never a letter, digit, or
//! "other"), so the optional space needs no backtracking, and each branch is
//! a straight-line scan.

const std = @import("std");
const tables = @import("unicode_tables.zig");

/// The `\s+(?!\S)` branch exists to leave a trailing space attached to the
/// *next* word rather than the whitespace run: "  hi" splits as
/// [" ", " hi"], not ["  ", "hi"]. Getting this wrong shifts every
/// space-prefixed token in the corpus.
pub const Iterator = struct {
    text: []const u8,
    pos: usize = 0,

    pub const Error = error{
        /// The reference tokenizers operate on Python `str` / Rust `str`,
        /// both of which guarantee valid UTF-8. There is no defined splitting
        /// behavior for invalid input, so we refuse it rather than invent one.
        InvalidUtf8,
    };

    /// Next word, as a slice borrowed from `text`. Null at end of input.
    pub fn next(self: *Iterator) Error!?[]const u8 {
        if (self.pos >= self.text.len) return null;
        const start = self.pos;

        if (self.matchContraction()) |end| return self.take(start, end);
        if (try self.matchRun(isLetter)) |end| return self.take(start, end);
        if (try self.matchRun(isNumber)) |end| return self.take(start, end);
        if (try self.matchRun(isOther)) |end| return self.take(start, end);
        if (try self.matchTrailingSpace()) |end| return self.take(start, end);
        if (try self.matchSpaceRun()) |end| return self.take(start, end);

        // Unreachable for valid UTF-8: every codepoint is whitespace, letter,
        // number, or other, and the last two branches cover whitespace.
        unreachable;
    }

    fn take(self: *Iterator, start: usize, end: usize) []const u8 {
        std.debug.assert(end > start);
        self.pos = end;
        return self.text[start..end];
    }

    /// `'s|'t|'re|'ve|'m|'ll|'d` -- case-sensitive, matching the reference.
    /// "DON'T" therefore splits differently from "don't", which is faithful
    /// rather than an oversight.
    fn matchContraction(self: *const Iterator) ?usize {
        const rest = self.text[self.pos..];
        if (rest.len < 2 or rest[0] != '\'') return null;
        for ([_][]const u8{ "'s", "'t", "'re", "'ve", "'m", "'ll", "'d" }) |c| {
            if (std.mem.startsWith(u8, rest, c)) return self.pos + c.len;
        }
        return null;
    }

    /// ` ?p+` -- an optional single space then one or more codepoints in `p`.
    ///
    /// No backtracking needed: a space satisfies none of the three predicates
    /// this is used with, so "space consumed" and "space not consumed" can
    /// never both apply at the same position.
    fn matchRun(self: *const Iterator, comptime pred: fn (u21) bool) Error!?usize {
        var i = self.pos;
        if (self.text[i] == ' ') i += 1;

        // Need at least one member of the class after the optional space.
        const first = try self.decodeAt(i) orelse return null;
        if (!pred(first.cp)) return null;
        i += first.len;

        while (try self.decodeAt(i)) |c| {
            if (!pred(c.cp)) break;
            i += c.len;
        }
        return i;
    }

    /// `\s+(?!\S)` -- a whitespace run not followed by a non-whitespace
    /// character.
    ///
    /// Greedy-with-backtracking reduces to two cases. If the run ends the
    /// input, take all of it. Otherwise a non-whitespace character follows,
    /// so the match must stop one short to satisfy the lookahead -- leaving
    /// that final space for the next word's ` ?` prefix. A run of length one
    /// can't stop short (`\s+` needs one character), so it fails here and
    /// falls through to the plain `\s+` branch.
    fn matchTrailingSpace(self: *const Iterator) Error!?usize {
        const end = try self.spaceRunEnd();
        if (end == self.pos) return null;
        if (end == self.text.len) return end;
        const short = end - self.lastCodepointLen(end);
        return if (short > self.pos) short else null;
    }

    /// `\s+` -- the fallback for whitespace the branch above rejected.
    fn matchSpaceRun(self: *const Iterator) Error!?usize {
        const end = try self.spaceRunEnd();
        return if (end > self.pos) end else null;
    }

    fn spaceRunEnd(self: *const Iterator) Error!usize {
        var i = self.pos;
        while (try self.decodeAt(i)) |c| {
            if (!isWhitespace(c.cp)) break;
            i += c.len;
        }
        return i;
    }

    /// Length of the codepoint ending at `end`. Only called on a whitespace
    /// run, whose codepoints we just decoded forward, so scanning back over
    /// continuation bytes is safe.
    fn lastCodepointLen(self: *const Iterator, end: usize) usize {
        var i = end - 1;
        while (i > self.pos and self.text[i] & 0xC0 == 0x80) i -= 1;
        return end - i;
    }

    const Decoded = struct { cp: u21, len: usize };

    fn decodeAt(self: *const Iterator, i: usize) Error!?Decoded {
        if (i >= self.text.len) return null;
        const len = std.unicode.utf8ByteSequenceLength(self.text[i]) catch return error.InvalidUtf8;
        if (i + len > self.text.len) return error.InvalidUtf8;
        const cp = std.unicode.utf8Decode(self.text[i .. i + len]) catch return error.InvalidUtf8;
        return .{ .cp = cp, .len = len };
    }
};

// ASCII dominates real input, so skip the binary search for it. Built from
// the same tables, so the two paths cannot drift.
fn asciiTable(comptime table: []const tables.Range) [128]bool {
    @setEvalBranchQuota(200_000);
    var t: [128]bool = undefined;
    for (0..128) |cp| t[cp] = tables.inRanges(table, @intCast(cp));
    return t;
}

const ascii_letter = asciiTable(&tables.letter);
const ascii_number = asciiTable(&tables.number);
const ascii_whitespace = asciiTable(&tables.whitespace);

pub fn isLetter(cp: u21) bool {
    return if (cp < 128) ascii_letter[cp] else tables.inRanges(&tables.letter, cp);
}

pub fn isNumber(cp: u21) bool {
    return if (cp < 128) ascii_number[cp] else tables.inRanges(&tables.number, cp);
}

pub fn isWhitespace(cp: u21) bool {
    return if (cp < 128) ascii_whitespace[cp] else tables.inRanges(&tables.whitespace, cp);
}

/// `[^\s\p{L}\p{N}]` -- punctuation, symbols, emoji, control characters.
pub fn isOther(cp: u21) bool {
    return !isWhitespace(cp) and !isLetter(cp) and !isNumber(cp);
}

/// Split `text` into words. Caller owns the returned slice; the words
/// themselves borrow from `text`.
pub fn split(allocator: std.mem.Allocator, text: []const u8) ![]const []const u8 {
    var out: std.ArrayList([]const u8) = .empty;
    errdefer out.deinit(allocator);

    var it: Iterator = .{ .text = text };
    while (try it.next()) |word| try out.append(allocator, word);
    return out.toOwnedSlice(allocator);
}

// -- tests ------------------------------------------------------------------

fn expectSplit(text: []const u8, want: []const []const u8) !void {
    const got = try split(std.testing.allocator, text);
    defer std.testing.allocator.free(got);

    try std.testing.expectEqual(want.len, got.len);
    for (want, got) |w, g| try std.testing.expectEqualStrings(w, g);
}

test "empty input yields nothing" {
    try expectSplit("", &.{});
}

test "a leading space attaches to its word" {
    try expectSplit("Hello world", &.{ "Hello", " world" });
}

test "no leading space on the first word" {
    try expectSplit("Hello", &.{"Hello"});
}

test "a run of spaces leaves one for the following word" {
    // The `(?!\S)` lookahead: two spaces split as [" ", " hi"] -- not
    // ["  ", "hi"], and not ["  hi"].
    try expectSplit("  hi", &.{ " ", " hi" });
    try expectSplit("   hi", &.{ "  ", " hi" });
}

test "a whitespace run at end of input is kept whole" {
    try expectSplit("hi  ", &.{ "hi", "  " });
    try expectSplit("hi ", &.{ "hi", " " });
    try expectSplit("\n\n", &.{"\n\n"});
}

test "contractions split off the stem" {
    try expectSplit("don't", &.{ "don", "'t" });
    try expectSplit("we're", &.{ "we", "'re" });
    try expectSplit("I'll", &.{ "I", "'ll" });
    try expectSplit("it's", &.{ "it", "'s" });
    try expectSplit("we've", &.{ "we", "'ve" });
    try expectSplit("I'm", &.{ "I", "'m" });
    try expectSplit("we'd", &.{ "we", "'d" });
}

test "contraction matching is case-sensitive, as the reference is" {
    // "'T" is not in the contraction list, so it falls to the `other` branch
    // and the apostrophe merges with... nothing: 'T is other-then-letter.
    try expectSplit("DON'T", &.{ "DON", "'", "T" });
}

test "an apostrophe not starting a contraction is punctuation" {
    try expectSplit("'x", &.{ "'", "x" });
    try expectSplit("'", &.{"'"});
}

test "letters and numbers never share a word" {
    try expectSplit("a1", &.{ "a", "1" });
    try expectSplit("abc123", &.{ "abc", "123" });
    try expectSplit("123abc", &.{ "123", "abc" });
}

test "punctuation runs group together" {
    try expectSplit("hi!!!", &.{ "hi", "!!!" });
    try expectSplit("a, b", &.{ "a", ",", " b" });
}

test "a space attaches to punctuation too" {
    try expectSplit("a !", &.{ "a", " !" });
}

test "non-ascii letters are letters" {
    try expectSplit("héllo", &.{"héllo"});
    try expectSplit("日本語", &.{"日本語"});
    try expectSplit("Привет мир", &.{ "Привет", " мир" });
}

test "non-ascii digits are numbers" {
    // U+0660 ARABIC-INDIC DIGIT ZERO, category Nd.
    try expectSplit("\u{0660}\u{0661}", &.{"\u{0660}\u{0661}"});
}

test "emoji are other" {
    try expectSplit("hi 👋", &.{ "hi", " 👋" });
}

test "non-ascii whitespace splits like ascii whitespace" {
    // U+3000 IDEOGRAPHIC SPACE is \s but not the literal ' ' the regex's
    // optional prefix matches, so it forms its own word rather than
    // attaching to the next one.
    try expectSplit("a\u{3000}b", &.{ "a", "\u{3000}", "b" });
}

test "the file separators are not whitespace" {
    // U+001C..U+001F are \s to stdlib `re` but not to the `regex` module,
    // which is what GPT-2 actually tokenizes with. So they are `other` and
    // merge with adjacent punctuation. Were they whitespace, this would split
    // as {"a", "\x1c", "!", "b"} -- the separator alone, then the bang.
    try expectSplit("a\x1c!b", &.{ "a", "\x1c!", "b" });
}

test "tabs never attach to the next word, unlike spaces" {
    // The regex's optional prefix is a literal ' ', not \s, so "\tb" is not a
    // possible word the way " b" is. Each tab stands alone: the first via
    // `\s+(?!\S)` stopping short, the second -- a length-1 run that cannot
    // stop short -- via the bare `\s+` fallback. That fallback exists for
    // exactly this case.
    try expectSplit("a\t\tb", &.{ "a", "\t", "\t", "b" });
    try expectSplit("a\tb", &.{ "a", "\t", "b" });
}

test "invalid utf-8 is rejected rather than guessed at" {
    var it: Iterator = .{ .text = "\xff" };
    try std.testing.expectError(error.InvalidUtf8, it.next());

    var truncated: Iterator = .{ .text = "\xc3" };
    try std.testing.expectError(error.InvalidUtf8, truncated.next());
}

test "words tile the input exactly" {
    // Nothing dropped, nothing duplicated: the words must concatenate back
    // into the original text.
    const samples = [_][]const u8{
        "Hello world",
        "  hi  there ",
        "don't stop!",
        "日本語 test 123",
        "\n\ta, b\t\n",
        "👋🏽 emoji 'x' \u{3000}end",
    };
    for (samples) |text| {
        const words = try split(std.testing.allocator, text);
        defer std.testing.allocator.free(words);

        var rebuilt: std.ArrayList(u8) = .empty;
        defer rebuilt.deinit(std.testing.allocator);
        for (words) |w| try rebuilt.appendSlice(std.testing.allocator, w);

        try std.testing.expectEqualStrings(text, rebuilt.items);
    }
}

test "the ascii fast path agrees with the tables" {
    for (0..128) |i| {
        const cp: u21 = @intCast(i);
        try std.testing.expectEqual(tables.inRanges(&tables.letter, cp), isLetter(cp));
        try std.testing.expectEqual(tables.inRanges(&tables.number, cp), isNumber(cp));
        try std.testing.expectEqual(tables.inRanges(&tables.whitespace, cp), isWhitespace(cp));
    }
}

test "every codepoint falls in exactly one class" {
    var cp: u21 = 0;
    while (cp < 0x110000) : (cp += 1) {
        if (cp >= 0xD800 and cp <= 0xDFFF) continue; // surrogates: not scalars
        const n = @as(u2, @intFromBool(isLetter(cp))) +
            @intFromBool(isNumber(cp)) +
            @intFromBool(isWhitespace(cp));
        try std.testing.expect(n <= 1);
        try std.testing.expectEqual(n == 0, isOther(cp));
    }
}
