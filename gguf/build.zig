//! Build logic for plinth-gguf. Mirrors tok/build.zig: one public Zig module,
//! a C library (static + shared) behind a stable header, a benchmark, and
//! tests including a real C consumer. Called by the root build.zig.

const std = @import("std");

const dir = "gguf/";

pub const Options = struct {
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    test_step: *std.Build.Step,
};

pub fn add(b: *std.Build, opts: Options) *std.Build.Module {
    const target = opts.target;
    const optimize = opts.optimize;
    const t = target.result;

    // -- Public Zig module (no test fixtures) ---------------------------

    const mod = b.addModule("plinth_gguf", .{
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

    const static_name = if (t.os.tag == .windows) "plinth_gguf_static" else "plinth_gguf";
    const static_lib = b.addLibrary(.{
        .name = static_name,
        .linkage = .static,
        .root_module = c_mod,
    });
    static_lib.installHeader(b.path(dir ++ "include/plinth_gguf.h"), "plinth_gguf.h");
    b.installArtifact(static_lib);

    const shared_supported = !t.cpu.arch.isWasm();
    const want_shared = b.option(
        bool,
        "gguf-shared",
        "Build the plinth-gguf shared library (default: on where supported)",
    ) orelse shared_supported;
    if (want_shared and shared_supported) {
        const shared_lib = b.addLibrary(.{
            .name = "plinth_gguf",
            .linkage = .dynamic,
            .root_module = c_mod,
            .version = .{ .major = 0, .minor = 1, .patch = 0 },
        });
        shared_lib.installHeader(b.path(dir ++ "include/plinth_gguf.h"), "plinth_gguf.h");
        b.installArtifact(shared_lib);
    }

    // -- Benchmark ------------------------------------------------------

    const bench_mod = b.createModule(.{
        .root_source_file = b.path(dir ++ "src/bench.zig"),
        .target = target,
        .optimize = if (optimize == .Debug) .ReleaseFast else optimize,
    });
    const bench = b.addExecutable(.{ .name = "bench-gguf", .root_module = bench_mod });
    const run_bench = b.addRunArtifact(bench);
    if (b.args) |args| run_bench.addArgs(args);
    b.step("bench-gguf", "plinth-gguf parse benchmark (args: <model.gguf> [iterations])")
        .dependOn(&run_bench.step);

    // -- Tests ----------------------------------------------------------

    const test_mod = b.createModule(.{
        .root_source_file = b.path(dir ++ "src/root.zig"),
        .target = target,
        .optimize = optimize,
    });
    attachFixtures(b, test_mod);
    opts.test_step.dependOn(&b.addRunArtifact(b.addTest(.{
        .name = "test-gguf",
        .root_module = test_mod,
    })).step);

    const c_test_mod = b.createModule(.{
        .root_source_file = b.path(dir ++ "src/c_api.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    attachFixtures(b, c_test_mod);
    opts.test_step.dependOn(&b.addRunArtifact(b.addTest(.{
        .name = "test-gguf-c-api",
        .root_module = c_test_mod,
    })).step);

    // Real C consumer, exercising the mmap file path against the fixture.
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

    const c_smoke = b.addExecutable(.{ .name = "c-smoke-gguf", .root_module = c_smoke_mod });
    const run_c_smoke = b.addRunArtifact(c_smoke);
    run_c_smoke.addFileArg(b.path(dir ++ "test/fixtures/parity.gguf"));
    run_c_smoke.expectExitCode(0);
    opts.test_step.dependOn(&run_c_smoke.step);

    // Guard: the public module must compile without any fixtures present.
    const check = b.addLibrary(.{
        .name = "plinth_gguf_check",
        .linkage = .static,
        .root_module = mod,
    });
    opts.test_step.dependOn(&check.step);

    return mod;
}

/// The reference fixture and its oracle dump, from tools/gen_gguf_fixture.py.
/// Imported only by the test modules, so they never ship in the package.
fn attachFixtures(b: *std.Build, mod: *std.Build.Module) void {
    mod.addAnonymousImport("parity_gguf", .{
        .root_source_file = b.path(dir ++ "test/fixtures/parity.gguf"),
    });
    mod.addAnonymousImport("parity_txt", .{
        .root_source_file = b.path(dir ++ "test/fixtures/parity.txt"),
    });
}
