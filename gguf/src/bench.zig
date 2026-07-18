//! Parse-throughput benchmark. Opens a real GGUF file (mmap where available)
//! and times how long parsing its metadata and tensor table takes -- the work
//! that happens before any weights are touched.
//!
//! Usage: bench <model.gguf> [iterations]

const std = @import("std");
const Gguf = @import("gguf.zig");
const Mapping = @import("mapping.zig");

pub fn main(init: std.process.Init) !u8 {
    const gpa = init.gpa;
    const io = init.io;

    var it = try std.process.Args.Iterator.initAllocator(init.minimal.args, gpa);
    defer it.deinit();
    const exe = it.next() orelse "bench";
    const path = it.next() orelse {
        std.debug.print("usage: {s} <model.gguf> [iterations]\n", .{exe});
        return 2;
    };
    const iterations = if (it.next()) |n| try std.fmt.parseInt(u32, n, 10) else 20;

    var mapping = try Mapping.open(gpa, io, path);
    defer mapping.deinit();
    const bytes = mapping.bytes;

    std.debug.print("file {d:.2} MiB\n", .{@as(f64, @floatFromInt(bytes.len)) / (1 << 20)});

    var best_ns: u64 = std.math.maxInt(u64);
    var n_tensors: usize = 0;
    var n_meta: usize = 0;

    for (0..iterations) |_| {
        const start: std.Io.Timestamp = .now(io, .awake);
        var g = try Gguf.parse(gpa, bytes);
        const end: std.Io.Timestamp = .now(io, .awake);
        n_tensors = g.tensors.len;
        n_meta = g.metadata.len;
        g.deinit();
        best_ns = @min(best_ns, @as(u64, @intCast(end.nanoseconds - start.nanoseconds)));
    }

    std.debug.print("{d} metadata keys, {d} tensors\n", .{ n_meta, n_tensors });
    std.debug.print("best parse: {d:.3} ms\n", .{@as(f64, @floatFromInt(best_ns)) / 1e6});
    return 0;
}
