//! C ABI for plinth-tok.
//!
//! The point of the library is that any language can link it, so this is the
//! surface that matters -- the Zig API is an implementation detail behind it.
//!
//! Conventions:
//!   * Every fallible call returns `plinth_tok_status`; out-params are only
//!     written on OK.
//!   * Anything the library allocates is released by a matching
//!     `plinth_tok_free_*`, never by the caller's `free()`. The allocator is
//!     ours and is not required to be libc's forever.
//!   * `plinth_tok_token_text` borrows: it lives as long as the tokenizer.
//!   * Null pointers return an error rather than trapping. A crash inside a
//!     shared library takes down a host process that cannot debug it.

const std = @import("std");
const Tokenizer = @import("tokenizer.zig");

/// The C API links libc, so use its allocator: host processes commonly have
/// interposed or arena'd mallocs and expect library allocations to honor them.
const allocator = std.heap.c_allocator;

pub const Status = enum(c_int) {
    ok = 0,
    /// A required pointer argument was null.
    null_argument = 1,
    out_of_memory = 2,
    /// Input to encode was not valid UTF-8.
    invalid_utf8 = 3,
    /// Input was not JSON, or not shaped like a tokenizer.json.
    malformed_json = 4,
    /// `model.merges` was not in a recognized form.
    malformed_merges = 5,
    /// Vocabulary ids are not a contiguous 0..n-1 range.
    non_contiguous_vocab = 6,
    /// An added token is missing from the vocabulary or has a conflicting id.
    added_token_not_in_vocab = 7,
    /// The vocabulary does not cover all 256 bytes.
    incomplete_byte_vocab = 8,
    /// A merge rule references an unknown token, or produces no token.
    bad_merge_rule = 9,
    /// Two vocabulary entries share the same text.
    duplicate_token = 10,
    /// The file uses a normalizer, pre-tokenizer, or post-processor this
    /// library does not implement. Tokenizing anyway would silently produce
    /// wrong ids.
    unsupported_component = 11,
    /// A token id was outside the vocabulary.
    unknown_token_id = 12,
    /// A token's text was not valid byte-level encoding.
    invalid_byte_level = 13,
    /// The caller's buffer was too small. Distinct from `out_of_memory`: the
    /// call is retryable at the size reported in `*out_len`, and nothing is
    /// actually exhausted.
    buffer_too_small = 14,
};

fn statusOf(err: anyerror) Status {
    return switch (err) {
        error.OutOfMemory => .out_of_memory,
        error.InvalidUtf8 => .invalid_utf8,
        error.MalformedJson => .malformed_json,
        error.MalformedMerges => .malformed_merges,
        error.NonContiguousVocab => .non_contiguous_vocab,
        error.AddedTokenNotInVocab => .added_token_not_in_vocab,
        error.IncompleteByteVocab => .incomplete_byte_vocab,
        error.UnknownMergeToken, error.UnmergeableRule => .bad_merge_rule,
        error.DuplicateToken => .duplicate_token,
        error.UnsupportedNormalizer,
        error.UnsupportedPreTokenizer,
        error.UnsupportedPostProcessor,
        => .unsupported_component,
        error.UnknownTokenId => .unknown_token_id,
        error.InvalidByteLevelText => .invalid_byte_level,
        else => .out_of_memory,
    };
}

/// Opaque handle. Only ever passed around as a pointer by C callers.
const Handle = Tokenizer;

/// Human-readable name for a status. Static storage; never freed.
export fn plinth_tok_status_message(status: Status) [*:0]const u8 {
    return switch (status) {
        .ok => "ok",
        .null_argument => "null argument",
        .out_of_memory => "out of memory",
        .invalid_utf8 => "input is not valid UTF-8",
        .malformed_json => "not a valid tokenizer.json",
        .malformed_merges => "malformed merges table",
        .non_contiguous_vocab => "vocabulary ids are not contiguous from 0",
        .added_token_not_in_vocab => "added token missing from vocabulary or id conflict",
        .incomplete_byte_vocab => "vocabulary does not cover all 256 bytes",
        .bad_merge_rule => "merge rule references an unknown or unmergeable token",
        .duplicate_token => "duplicate vocabulary entry",
        .unsupported_component => "tokenizer.json uses an unsupported component",
        .unknown_token_id => "token id out of range",
        .invalid_byte_level => "token text is not valid byte-level encoding",
        .buffer_too_small => "output buffer too small; required length was reported",
    };
}

/// Parse a tokenizer.json. `json` need not be NUL-terminated and is not
/// retained. On OK, `*out` owns memory until `plinth_tok_free`.
export fn plinth_tok_from_json(
    json: ?[*]const u8,
    json_len: usize,
    out: ?**Handle,
) Status {
    const json_ptr = json orelse return .null_argument;
    const out_ptr = out orelse return .null_argument;

    const handle = allocator.create(Handle) catch return .out_of_memory;
    errdefer allocator.destroy(handle);

    handle.* = Tokenizer.initFromJson(allocator, json_ptr[0..json_len]) catch |err| {
        allocator.destroy(handle);
        return statusOf(err);
    };
    out_ptr.* = handle;
    return .ok;
}

/// Release a tokenizer. Null is a no-op, so this is safe in cleanup paths.
export fn plinth_tok_free(handle: ?*Handle) void {
    const h = handle orelse return;
    h.deinit();
    allocator.destroy(h);
}

/// Number of tokens in the vocabulary. Zero if `handle` is null.
export fn plinth_tok_vocab_size(handle: ?*const Handle) u32 {
    const h = handle orelse return 0;
    return h.tokenCount();
}

/// Byte-level text of a token id, borrowed from `handle` and valid until it
/// is freed. Not NUL-terminated: `*out_len` gives the length. This is
/// byte-level form ("Ġhello"), not decoded text -- use `plinth_tok_decode`
/// for that.
export fn plinth_tok_token_text(
    handle: ?*const Handle,
    id: u32,
    out_text: ?*[*]const u8,
    out_len: ?*usize,
) Status {
    const h = handle orelse return .null_argument;
    const tp = out_text orelse return .null_argument;
    const lp = out_len orelse return .null_argument;

    const text = h.tokenText(id) orelse return .unknown_token_id;
    tp.* = text.ptr;
    lp.* = text.len;
    return .ok;
}

/// Encode `text` to token ids. On OK, `*out_ids` holds `*out_len` ids and
/// must be released with `plinth_tok_free_ids`.
///
/// An empty input yields OK with `*out_len == 0`; `*out_ids` is then a valid
/// non-null pointer that must still be freed.
export fn plinth_tok_encode(
    handle: ?*const Handle,
    text: ?[*]const u8,
    text_len: usize,
    out_ids: ?*[*]u32,
    out_len: ?*usize,
) Status {
    const h = handle orelse return .null_argument;
    const t = text orelse return .null_argument;
    const ip = out_ids orelse return .null_argument;
    const lp = out_len orelse return .null_argument;

    const ids = h.encode(allocator, t[0..text_len]) catch |err| return statusOf(err);
    ip.* = ids.ptr;
    lp.* = ids.len;
    return .ok;
}

/// Encode into a caller-provided buffer, for callers that cannot tolerate an
/// allocation per call.
///
/// `*out_len` is always set to the number of ids the input produces, even
/// when that exceeds `cap` -- so a `buffer_too_small` result tells the caller
/// exactly what to allocate and retry with.
///
/// Sizing rule: ids never outnumber input bytes, because BPE only merges. A
/// buffer of `text_len` therefore always suffices in one call.
export fn plinth_tok_encode_into(
    handle: ?*const Handle,
    text: ?[*]const u8,
    text_len: usize,
    out_ids: ?[*]u32,
    cap: usize,
    out_len: ?*usize,
) Status {
    const h = handle orelse return .null_argument;
    const t = text orelse return .null_argument;
    const lp = out_len orelse return .null_argument;

    const ids = h.encode(allocator, t[0..text_len]) catch |err| return statusOf(err);
    defer allocator.free(ids);

    lp.* = ids.len;
    if (ids.len > cap) return .buffer_too_small;
    if (ids.len > 0) {
        const dest = out_ids orelse return .null_argument;
        @memcpy(dest[0..ids.len], ids);
    }
    return .ok;
}

/// Release ids from `plinth_tok_encode`. `len` must be the value that call
/// produced -- the allocator needs the size back.
export fn plinth_tok_free_ids(ids: ?[*]u32, len: usize) void {
    const p = ids orelse return;
    allocator.free(p[0..len]);
}

/// Decode ids to text. On OK, `*out_text` holds `*out_len` bytes and must be
/// released with `plinth_tok_free_text`. The result is not NUL-terminated and
/// may contain NUL bytes: token text is arbitrary bytes.
export fn plinth_tok_decode(
    handle: ?*const Handle,
    ids: ?[*]const u32,
    ids_len: usize,
    out_text: ?*[*]u8,
    out_len: ?*usize,
) Status {
    const h = handle orelse return .null_argument;
    const i = ids orelse return .null_argument;
    const tp = out_text orelse return .null_argument;
    const lp = out_len orelse return .null_argument;

    const text = h.decode(allocator, i[0..ids_len]) catch |err| return statusOf(err);
    tp.* = text.ptr;
    lp.* = text.len;
    return .ok;
}

/// Release text from `plinth_tok_decode`.
export fn plinth_tok_free_text(text: ?[*]u8, len: usize) void {
    const p = text orelse return;
    allocator.free(p[0..len]);
}

// -- tests ------------------------------------------------------------------

const testing = std.testing;
const gpt2_json = @embedFile("gpt2_tokenizer_json");

test "the C surface round-trips through the real vocabulary" {
    var handle: *Handle = undefined;
    try testing.expectEqual(Status.ok, plinth_tok_from_json(gpt2_json.ptr, gpt2_json.len, &handle));
    defer plinth_tok_free(handle);

    try testing.expectEqual(@as(u32, 50257), plinth_tok_vocab_size(handle));

    const text = "hello world";
    var ids: [*]u32 = undefined;
    var n: usize = undefined;
    try testing.expectEqual(Status.ok, plinth_tok_encode(handle, text.ptr, text.len, &ids, &n));
    defer plinth_tok_free_ids(ids, n);
    try testing.expectEqualSlices(u32, &.{ 31373, 995 }, ids[0..n]);

    var back: [*]u8 = undefined;
    var back_len: usize = undefined;
    try testing.expectEqual(Status.ok, plinth_tok_decode(handle, ids, n, &back, &back_len));
    defer plinth_tok_free_text(back, back_len);
    try testing.expectEqualStrings(text, back[0..back_len]);
}

test "encode_into reports the required length even when the buffer is short" {
    var handle: *Handle = undefined;
    try testing.expectEqual(Status.ok, plinth_tok_from_json(gpt2_json.ptr, gpt2_json.len, &handle));
    defer plinth_tok_free(handle);

    const text = "hello world";
    var buf: [1]u32 = undefined;
    var n: usize = undefined;
    // Too small: reports what it needed rather than truncating silently.
    try testing.expectEqual(
        Status.buffer_too_small,
        plinth_tok_encode_into(handle, text.ptr, text.len, &buf, buf.len, &n),
    );
    try testing.expectEqual(@as(usize, 2), n);

    var big: [8]u32 = undefined;
    try testing.expectEqual(
        Status.ok,
        plinth_tok_encode_into(handle, text.ptr, text.len, &big, big.len, &n),
    );
    try testing.expectEqualSlices(u32, &.{ 31373, 995 }, big[0..n]);
}

test "one id per input byte is always enough" {
    // The sizing rule the header promises. BPE only ever merges, so ids can
    // never outnumber the bytes they came from.
    var handle: *Handle = undefined;
    try testing.expectEqual(Status.ok, plinth_tok_from_json(gpt2_json.ptr, gpt2_json.len, &handle));
    defer plinth_tok_free(handle);

    for ([_][]const u8{ "hello world", "", " ", "日本語", "a<|endoftext|>b", "!!!???" }) |text| {
        var n: usize = undefined;
        const buf = try testing.allocator.alloc(u32, text.len + 1);
        defer testing.allocator.free(buf);
        try testing.expectEqual(
            Status.ok,
            plinth_tok_encode_into(handle, text.ptr, text.len, buf.ptr, buf.len, &n),
        );
        try testing.expect(n <= text.len);
    }
}

test "empty input encodes to zero ids, still freeable" {
    var handle: *Handle = undefined;
    try testing.expectEqual(Status.ok, plinth_tok_from_json(gpt2_json.ptr, gpt2_json.len, &handle));
    defer plinth_tok_free(handle);

    var ids: [*]u32 = undefined;
    var n: usize = undefined;
    try testing.expectEqual(Status.ok, plinth_tok_encode(handle, "", 0, &ids, &n));
    defer plinth_tok_free_ids(ids, n);
    try testing.expectEqual(@as(usize, 0), n);
}

test "token_text borrows byte-level form" {
    var handle: *Handle = undefined;
    try testing.expectEqual(Status.ok, plinth_tok_from_json(gpt2_json.ptr, gpt2_json.len, &handle));
    defer plinth_tok_free(handle);

    var text: [*]const u8 = undefined;
    var len: usize = undefined;
    try testing.expectEqual(Status.ok, plinth_tok_token_text(handle, 995, &text, &len));
    try testing.expectEqualStrings("Ġworld", text[0..len]);

    try testing.expectEqual(
        Status.unknown_token_id,
        plinth_tok_token_text(handle, 999_999, &text, &len),
    );
}

test "errors map to distinct statuses rather than a generic failure" {
    var handle: *Handle = undefined;
    const bad = "not json";
    try testing.expectEqual(
        Status.malformed_json,
        plinth_tok_from_json(bad.ptr, bad.len, &handle),
    );

    const unsupported =
        \\{"normalizer": {"type": "NFC"}, "model": {"vocab": {"a": 0}, "merges": []}}
    ;
    try testing.expectEqual(
        Status.unsupported_component,
        plinth_tok_from_json(unsupported.ptr, unsupported.len, &handle),
    );

    const gappy =
        \\{"model": {"vocab": {"a": 0, "b": 5}, "merges": []}}
    ;
    try testing.expectEqual(
        Status.non_contiguous_vocab,
        plinth_tok_from_json(gappy.ptr, gappy.len, &handle),
    );
}

test "invalid utf-8 is reported, not tokenized" {
    var handle: *Handle = undefined;
    try testing.expectEqual(Status.ok, plinth_tok_from_json(gpt2_json.ptr, gpt2_json.len, &handle));
    defer plinth_tok_free(handle);

    const bad = "\xff\xfe";
    var ids: [*]u32 = undefined;
    var n: usize = undefined;
    try testing.expectEqual(
        Status.invalid_utf8,
        plinth_tok_encode(handle, bad.ptr, bad.len, &ids, &n),
    );
}

test "decode rejects an out-of-range id" {
    var handle: *Handle = undefined;
    try testing.expectEqual(Status.ok, plinth_tok_from_json(gpt2_json.ptr, gpt2_json.len, &handle));
    defer plinth_tok_free(handle);

    const bad = [_]u32{999_999};
    var text: [*]u8 = undefined;
    var len: usize = undefined;
    try testing.expectEqual(
        Status.unknown_token_id,
        plinth_tok_decode(handle, &bad, bad.len, &text, &len),
    );
}

test "null arguments are errors, not crashes" {
    // A segfault inside a shared library is undebuggable from the host
    // language; a status code is not.
    var out: *Handle = undefined;
    try testing.expectEqual(Status.null_argument, plinth_tok_from_json(null, 0, &out));
    try testing.expectEqual(Status.null_argument, plinth_tok_from_json("{}", 2, null));
    try testing.expectEqual(@as(u32, 0), plinth_tok_vocab_size(null));

    var ids: [*]u32 = undefined;
    var n: usize = undefined;
    try testing.expectEqual(Status.null_argument, plinth_tok_encode(null, "a", 1, &ids, &n));

    // Free functions tolerate null so cleanup paths need no guards.
    plinth_tok_free(null);
    plinth_tok_free_ids(null, 0);
    plinth_tok_free_text(null, 0);
}

test "every status has a message" {
    inline for (@typeInfo(Status).@"enum".fields) |f| {
        const msg = plinth_tok_status_message(@enumFromInt(f.value));
        try testing.expect(std.mem.len(msg) > 0);
    }
}
