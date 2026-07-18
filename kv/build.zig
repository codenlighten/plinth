//! Build logic for plinth-kv. Same shape as the other libraries, minus test
//! fixtures -- this one is pure logic with no vendored data. Called by the
//! root build.zig.

const std = @import("std");

const dir = "kv/";

pub const Options = struct {
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    test_step: *std.Build.Step,
};

pub fn add(b: *std.Build, opts: Options) *std.Build.Module {
    const target = opts.target;
    const optimize = opts.optimize;
    const t = target.result;

    // -- Public Zig module ----------------------------------------------

    const mod = b.addModule("plinth_kv", .{
        .root_source_file = b.path(dir ++ "src/root.zig"),
        .target = target,
        .optimize = optimize,
    });

    // -- C library ------------------------------------------------------

    const c_mod = b.createModule(.{
        .root_source_file = b.path(dir ++ "src/c_api.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });

    const static_name = if (t.os.tag == .windows) "plinth_kv_static" else "plinth_kv";
    const static_lib = b.addLibrary(.{
        .name = static_name,
        .linkage = .static,
        .root_module = c_mod,
    });
    static_lib.installHeader(b.path(dir ++ "include/plinth_kv.h"), "plinth_kv.h");
    b.installArtifact(static_lib);

    const shared_supported = !t.cpu.arch.isWasm();
    const want_shared = b.option(
        bool,
        "kv-shared",
        "Build the plinth-kv shared library (default: on where supported)",
    ) orelse shared_supported;
    if (want_shared and shared_supported) {
        const shared_lib = b.addLibrary(.{
            .name = "plinth_kv",
            .linkage = .dynamic,
            .root_module = c_mod,
            .version = .{ .major = 0, .minor = 1, .patch = 0 },
        });
        shared_lib.installHeader(b.path(dir ++ "include/plinth_kv.h"), "plinth_kv.h");
        b.installArtifact(shared_lib);
    }

    // -- Benchmark ------------------------------------------------------

    const bench_mod = b.createModule(.{
        .root_source_file = b.path(dir ++ "src/bench.zig"),
        .target = target,
        .optimize = if (optimize == .Debug) .ReleaseFast else optimize,
    });
    const bench = b.addExecutable(.{ .name = "bench-kv", .root_module = bench_mod });
    const run_bench = b.addRunArtifact(bench);
    if (b.args) |args| run_bench.addArgs(args);
    b.step("bench-kv", "plinth-kv throughput benchmark (args: [num_blocks] [block_size] [ops])")
        .dependOn(&run_bench.step);

    // -- Tests ----------------------------------------------------------

    const test_mod = b.createModule(.{
        .root_source_file = b.path(dir ++ "src/root.zig"),
        .target = target,
        .optimize = optimize,
    });
    opts.test_step.dependOn(&b.addRunArtifact(b.addTest(.{
        .name = "test-kv",
        .root_module = test_mod,
    })).step);

    const c_test_mod = b.createModule(.{
        .root_source_file = b.path(dir ++ "src/c_api.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    opts.test_step.dependOn(&b.addRunArtifact(b.addTest(.{
        .name = "test-kv-c-api",
        .root_module = c_test_mod,
    })).step);

    // Real C consumer: a beam-search-shaped workload plus geometry checks.
    const c_smoke_mod = b.createModule(.{
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    c_smoke_mod.addCSourceFile(.{
        .file = b.path(dir ++ "test/c_smoke.c"),
        .flags = &.{ "-std=c99", "-Wall", "-Wextra", "-Werror" },
    });
    c_smoke_mod.addIncludePath(b.path(dir ++ "include"));
    c_smoke_mod.linkLibrary(static_lib);

    const c_smoke = b.addExecutable(.{ .name = "c-smoke-kv", .root_module = c_smoke_mod });
    const run_c_smoke = b.addRunArtifact(c_smoke);
    run_c_smoke.expectExitCode(0);
    opts.test_step.dependOn(&run_c_smoke.step);

    // Guard: the public module compiles standalone (it has no fixtures, but
    // keep the check parallel to the other libraries).
    const check = b.addLibrary(.{
        .name = "plinth_kv_check",
        .linkage = .static,
        .root_module = mod,
    });
    opts.test_step.dependOn(&check.step);

    return mod;
}
