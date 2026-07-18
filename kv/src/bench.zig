//! Throughput benchmark for the block manager under a steady-state serving
//! workload: a bounded set of active sequences, each growing token by token to
//! a target length then completing and freeing, with occasional forks. Blocks
//! recycle as requests finish, so this measures the cost of the core
//! append/fork/free bookkeeping rather than pool-exhaustion churn.
//!
//! Usage: bench [num_blocks] [block_size] [total_appends]

const std = @import("std");
const BlockManager = @import("block_manager.zig");

const Active = struct { id: BlockManager.SeqId, remaining: u32 };

pub fn main(init: std.process.Init) !u8 {
    const gpa = init.gpa;
    const io = init.io;

    var it = try std.process.Args.Iterator.initAllocator(init.minimal.args, gpa);
    defer it.deinit();
    _ = it.next();
    const num_blocks = if (it.next()) |a| try std.fmt.parseInt(usize, a, 10) else 16384;
    const block_size = if (it.next()) |a| try std.fmt.parseInt(u32, a, 10) else 16;
    const total_appends = if (it.next()) |a| try std.fmt.parseInt(usize, a, 10) else 20_000_000;

    // Keep the active set well under capacity so appends rarely block; when
    // one does, the request "completes early" and frees, like an evictor.
    const max_active = @max(1, num_blocks / 64);

    var m = try BlockManager.init(gpa, num_blocks, block_size);
    defer m.deinit();

    var active: std.ArrayList(Active) = .empty;
    defer active.deinit(gpa);
    var cows: std.ArrayList(BlockManager.Cow) = .empty;
    defer cows.deinit(gpa);

    // Deterministic pseudo-random schedule (no Math.random in this runtime).
    var state: u64 = 0x9E3779B97F4A7C15;
    const rng = struct {
        fn next(s: *u64) u64 {
            s.* ^= s.* << 13;
            s.* ^= s.* >> 7;
            s.* ^= s.* << 17;
            return s.*;
        }
    };

    var appends: usize = 0;
    var forks: usize = 0;
    const start: std.Io.Timestamp = .now(io, .awake);

    while (appends < total_appends) {
        const r = rng.next(&state);

        // Admit a new request when there is room, targeting 32..544 tokens.
        if (active.items.len < max_active) {
            const id = try m.createSequence();
            try active.append(gpa, .{ .id = id, .remaining = 32 + @as(u32, @intCast(r % 512)) });
        }

        const idx = (r >> 20) % active.items.len;
        var a = &active.items[idx];

        // 1% of the time, fork the request (parallel sampling).
        if (r % 128 == 0 and active.items.len < max_active) {
            const child = m.fork(a.id) catch a.id;
            if (child != a.id) {
                forks += 1;
                try active.append(gpa, .{ .id = child, .remaining = a.remaining });
                a = &active.items[idx]; // append may have moved the slice
            }
        }

        cows.clearRetainingCapacity();
        m.appendTokens(a.id, 1, &cows) catch {
            // Pool momentarily full: complete this request to recycle blocks.
            try m.freeSequence(a.id);
            _ = active.swapRemove(idx);
            continue;
        };
        appends += 1;
        a.remaining -= 1;

        if (a.remaining == 0) {
            try m.freeSequence(a.id);
            _ = active.swapRemove(idx);
        }
    }

    // Drain.
    for (active.items) |x| try m.freeSequence(x.id);

    const end: std.Io.Timestamp = .now(io, .awake);
    const ns: u64 = @intCast(end.nanoseconds - start.nanoseconds);
    const secs = @as(f64, @floatFromInt(ns)) / 1e9;

    std.debug.print("{d} blocks x {d} tokens/block, up to {d} concurrent sequences\n", .{
        num_blocks, block_size, max_active,
    });
    std.debug.print("{d} appends ({d} forks) in {d:.3} s -> {d:.1} M appends/s\n", .{
        appends, forks, secs, @as(f64, @floatFromInt(appends)) / secs / 1e6,
    });
    return 0;
}
