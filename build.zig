//! plinth -- foundational libraries for AI infrastructure.
//!
//! One Zig package exposing one module per library. Zig's package manager
//! cannot fetch a subdirectory of a repository, so splitting these into
//! separate packages would leave consumers unable to depend on any single
//! one. Instead: fetch `plinth` once, import only the modules you use. Zig
//! compiles lazily, so an unused module costs nothing.
//!
//! Each library owns its wiring in `<lib>/build.zig` and is added here.
//!
//! Modules:
//!   plinth_tok -- byte-level BPE tokenization
//!
//! Steps:
//!   zig build test              all libraries
//!   zig build bench-tok -- ...  plinth-tok throughput

const std = @import("std");

const tok = @import("tok/build.zig");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const test_step = b.step("test", "Run all tests");

    _ = tok.add(b, .{
        .target = target,
        .optimize = optimize,
        .test_step = test_step,
    });
}
