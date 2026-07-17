//! Throughput benchmark.
//!
//! Exists to keep the performance claims honest, and specifically to check the
//! bet made in bpe.zig: the merge loop rescans a word on every merge, which is
//! quadratic in word length. Words are short after pre-tokenization, so the
//! scan should beat a heap's bookkeeping -- but that is an assumption, and
//! this is where it gets measured instead of asserted.
//!
//! Usage: bench <tokenizer.json> <corpus.txt> [iterations]

const std = @import("std");
const Tokenizer = @import("tokenizer.zig");

/// Monotonic stopwatch over the 0.16 Io clock.
const Stopwatch = struct {
    io: std.Io,
    start: std.Io.Timestamp,

    fn begin(io: std.Io) Stopwatch {
        return .{ .io = io, .start = .now(io, .awake) };
    }

    fn elapsedNs(self: Stopwatch) u64 {
        const now: std.Io.Timestamp = .now(self.io, .awake);
        return @intCast(now.nanoseconds - self.start.nanoseconds);
    }
};

fn mibPerSec(bytes: usize, ns: u64) f64 {
    const mib = @as(f64, @floatFromInt(bytes)) / (1 << 20);
    return mib / (@as(f64, @floatFromInt(ns)) / 1e9);
}

pub fn main(init: std.process.Init) !u8 {
    // In ReleaseFast this resolves to a production allocator, not a debug one
    // whose bookkeeping would land in the measurement.
    const gpa = init.gpa;
    const io = init.io;

    var arg_it = try std.process.Args.Iterator.initAllocator(init.minimal.args, gpa);
    defer arg_it.deinit();

    const exe = arg_it.next() orelse "bench";
    const json_path = arg_it.next() orelse {
        std.debug.print("usage: {s} <tokenizer.json> <corpus.txt> [iterations]\n", .{exe});
        return 2;
    };
    const corpus_path = arg_it.next() orelse {
        std.debug.print("usage: {s} <tokenizer.json> <corpus.txt> [iterations]\n", .{exe});
        return 2;
    };
    const iterations = if (arg_it.next()) |n| try std.fmt.parseInt(u32, n, 10) else 5;

    const cwd: std.Io.Dir = .cwd();
    const json = try cwd.readFileAlloc(io, json_path, gpa, .limited(64 << 20));
    defer gpa.free(json);
    const corpus = try cwd.readFileAlloc(io, corpus_path, gpa, .limited(512 << 20));
    defer gpa.free(corpus);

    const load_sw = Stopwatch.begin(io);
    var tok = try Tokenizer.initFromJson(gpa, json);
    defer tok.deinit();
    const load_ns = load_sw.elapsedNs();

    std.debug.print("vocab {d} tokens, loaded in {d:.1} ms\n", .{
        tok.tokenCount(),
        @as(f64, @floatFromInt(load_ns)) / 1e6,
    });
    std.debug.print("corpus {d:.2} MiB, {d} iterations\n\n", .{
        @as(f64, @floatFromInt(corpus.len)) / (1 << 20),
        iterations,
    });

    // Reuse one buffer across iterations: a server would, and it isolates
    // tokenizer cost from allocator churn.
    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(gpa);

    var best_ns: u64 = std.math.maxInt(u64);
    var token_count: usize = 0;

    for (0..iterations) |i| {
        ids.clearRetainingCapacity();
        const sw = Stopwatch.begin(io);
        try tok.encodeAppend(gpa, corpus, &ids);
        const ns = sw.elapsedNs();

        token_count = ids.items.len;
        best_ns = @min(best_ns, ns);

        std.debug.print("  iter {d}: {d:>7.1} ms  {d:>7.1} MiB/s  {d} tokens\n", .{
            i, @as(f64, @floatFromInt(ns)) / 1e6, mibPerSec(corpus.len, ns), ids.items.len,
        });
    }

    const secs = @as(f64, @floatFromInt(best_ns)) / 1e9;
    const tok_s = @as(f64, @floatFromInt(token_count)) / secs;
    std.debug.print("\nbest: {d:.1} MiB/s, {d:.2} M tokens/s\n", .{
        mibPerSec(corpus.len, best_ns), tok_s / 1e6,
    });

    // Decode throughput, measured separately: a serving loop decodes one token
    // at a time, but bulk decode is what a training pipeline does.
    const dec_sw = Stopwatch.begin(io);
    const text = try tok.decode(gpa, ids.items);
    defer gpa.free(text);
    const dec_ns = dec_sw.elapsedNs();
    std.debug.print("decode: {d:.1} MiB/s\n", .{mibPerSec(text.len, dec_ns)});

    // Cheap correctness guard: a benchmark that silently stopped tokenizing
    // would otherwise report a spectacular number.
    if (!std.mem.eql(u8, text, corpus)) {
        std.debug.print("\nERROR: decode did not reproduce the corpus\n", .{});
        return 1;
    }
    return 0;
}
