//! Map a model file into memory for zero-copy parsing.
//!
//! On POSIX this mmaps read-only, so opening a multi-gigabyte model touches
//! only the pages actually read. Elsewhere it falls back to reading the whole
//! file into a heap buffer -- correct, just not lazy. Either way the caller
//! gets a byte slice and a matching `deinit`.

const std = @import("std");
const builtin = @import("builtin");

const Mapping = @This();

bytes: []const u8,
backing: Backing,

const Backing = union(enum) {
    /// mmap'd region; released with munmap.
    mapped: []align(std.heap.page_size_min) const u8,
    /// heap buffer; released with the allocator.
    owned: struct { buf: []const u8, allocator: std.mem.Allocator },
};

/// Largest model this will read into memory on the fallback path. mmap has no
/// such limit. 128 GiB is well past any real GGUF while still bounding a
/// corrupt size -- but never more than the address space allows, so this
/// stays valid on 32-bit targets (where the fallback is what runs).
const max_fallback_bytes: usize = @min(128 * (1 << 30), std.math.maxInt(usize));

pub const OpenError = error{
    Empty,
    FileTooBig,
} || std.Io.Dir.OpenError || std.Io.File.StatError || std.posix.MMapError ||
    std.mem.Allocator.Error || std.Io.Dir.ReadFileAllocError;

const use_mmap = builtin.os.tag != .windows and builtin.os.tag != .wasi;

/// Open and map `path`. `allocator` is used only on the non-POSIX fallback,
/// but is always required so the signature is platform-independent.
pub fn open(allocator: std.mem.Allocator, io: std.Io, path: []const u8) OpenError!Mapping {
    const cwd: std.Io.Dir = .cwd();

    if (use_mmap) {
        const file = try cwd.openFile(io, path, .{});
        // The mapping outlives the descriptor, so the file can close now.
        defer file.close(io);

        const stat = try file.stat(io);
        if (stat.size == 0) return error.Empty; // mmap rejects a zero length
        const size = std.math.cast(usize, stat.size) orelse return error.FileTooBig;

        const mem = try std.posix.mmap(
            null,
            size,
            .{ .READ = true },
            .{ .TYPE = .PRIVATE },
            file.handle,
            0,
        );
        return .{ .bytes = mem, .backing = .{ .mapped = mem } };
    }

    const buf = try cwd.readFileAlloc(io, path, allocator, .limited(max_fallback_bytes));
    if (buf.len == 0) {
        allocator.free(buf);
        return error.Empty;
    }
    return .{ .bytes = buf, .backing = .{ .owned = .{ .buf = buf, .allocator = allocator } } };
}

pub fn deinit(self: *Mapping) void {
    switch (self.backing) {
        // Guarded so `munmap` is never referenced on platforms that don't map
        // (Windows/wasi): there the `.mapped` variant is never constructed, and
        // the comptime-false branch is not analyzed, so the symbol stays out of
        // the link.
        .mapped => |m| if (use_mmap) std.posix.munmap(m) else unreachable,
        .owned => |o| o.allocator.free(@constCast(o.buf)),
    }
    self.* = undefined;
}
