//! Build logic for plinth-tok, kept beside the library rather than in the
//! root build.zig so that each plinth library owns its own wiring as more of
//! them land.
//!
//! This is not a package root: `plinth` is a single Zig package exposing one
//! module per library, because Zig's package manager cannot fetch a
//! subdirectory of a repository. The root build.zig calls `add` below.

const std = @import("std");

/// Paths are relative to the *build root* -- the repository root -- because
/// `b.path` always resolves from the root package directory regardless of
/// which file calls it.
const dir = "tok/";

pub const Options = struct {
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    /// Library tests are attached here.
    test_step: *std.Build.Step,
};

/// Wires up the module, C libraries, tests, and benchmark.
/// Returns the public Zig module.
pub fn add(b: *std.Build, opts: Options) *std.Build.Module {
    const target = opts.target;
    const optimize = opts.optimize;
    const t = target.result;

    // -- Public Zig module ----------------------------------------------
    //
    // Deliberately carries no fixture imports. Test data is attached only to
    // the test-only modules below, so depending on this package pulls in
    // source and nothing else -- no vocabulary, no oracle files.

    const mod = b.addModule("plinth_tok", .{
        .root_source_file = b.path(dir ++ "src/root.zig"),
        .target = target,
        .optimize = optimize,
    });

    // -- C library ------------------------------------------------------

    const c_mod = b.createModule(.{
        .root_source_file = b.path(dir ++ "src/c_api.zig"),
        .target = target,
        .optimize = optimize,
        // The C API allocates through libc so host processes with interposed
        // or arena'd mallocs behave predictably.
        .link_libc = true,
    });

    // On Windows a DLL's import library is also `<name>.lib`, so a static lib
    // sharing the name silently overwrites it.
    const static_name = if (t.os.tag == .windows) "plinth_tok_static" else "plinth_tok";

    const static_lib = b.addLibrary(.{
        .name = static_name,
        .linkage = .static,
        .root_module = c_mod,
    });
    static_lib.installHeader(b.path(dir ++ "include/plinth_tok.h"), "plinth_tok.h");
    b.installArtifact(static_lib);

    // Wasm has no shared libraries in the ELF sense; asking for one makes
    // wasm-ld try to link a `_start` command module and fail.
    const shared_supported = !t.cpu.arch.isWasm();
    const want_shared = b.option(
        bool,
        "shared",
        "Build shared libraries (default: on where the target supports it)",
    ) orelse shared_supported;

    if (want_shared and shared_supported) {
        const shared_lib = b.addLibrary(.{
            .name = "plinth_tok",
            .linkage = .dynamic,
            .root_module = c_mod,
            .version = .{ .major = 0, .minor = 1, .patch = 0 },
        });
        shared_lib.installHeader(b.path(dir ++ "include/plinth_tok.h"), "plinth_tok.h");
        b.installArtifact(shared_lib);
    }

    // -- Benchmark ------------------------------------------------------

    const bench_mod = b.createModule(.{
        .root_source_file = b.path(dir ++ "src/bench.zig"),
        .target = target,
        // Benchmarking a debug build measures the wrong thing.
        .optimize = if (optimize == .Debug) .ReleaseFast else optimize,
    });
    const bench = b.addExecutable(.{ .name = "bench-tok", .root_module = bench_mod });

    const run_bench = b.addRunArtifact(bench);
    run_bench.addFileArg(b.path(dir ++ "test/fixtures/gpt2_tokenizer.json"));
    if (b.args) |args| run_bench.addArgs(args);
    b.step("bench-tok", "plinth-tok throughput benchmark (args: <corpus.txt> [iterations])")
        .dependOn(&run_bench.step);

    // -- Tests ----------------------------------------------------------

    // A parallel copy of the public module, differing only in having the
    // fixtures attached.
    const test_mod = b.createModule(.{
        .root_source_file = b.path(dir ++ "src/root.zig"),
        .target = target,
        .optimize = optimize,
    });
    attachFixtures(b, test_mod);
    opts.test_step.dependOn(&b.addRunArtifact(b.addTest(.{
        .name = "test-tok",
        .root_module = test_mod,
    })).step);

    // The C API's tests live on their own module so that libc stays confined
    // to the C surface and never reaches Zig consumers of `mod`.
    const c_test_mod = b.createModule(.{
        .root_source_file = b.path(dir ++ "src/c_api.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    attachFixtures(b, c_test_mod);
    opts.test_step.dependOn(&b.addRunArtifact(b.addTest(.{
        .name = "test-tok-c-api",
        .root_module = c_test_mod,
    })).step);

    // Compiles against the public header and links the real library -- the
    // only check that the header and the exports agree.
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

    const c_smoke = b.addExecutable(.{ .name = "c-smoke-tok", .root_module = c_smoke_mod });
    const run_c_smoke = b.addRunArtifact(c_smoke);
    run_c_smoke.addFileArg(b.path(dir ++ "test/fixtures/gpt2_tokenizer.json"));
    run_c_smoke.expectExitCode(0);
    opts.test_step.dependOn(&run_c_smoke.step);

    // Keep the module that consumers actually get compiling, even though no
    // test binds it: a fixture import accidentally added to `mod` would make
    // this fail to build without test data present.
    const check = b.addLibrary(.{
        .name = "plinth_tok_check",
        .linkage = .static,
        .root_module = mod,
    });
    opts.test_step.dependOn(&check.step);

    return mod;
}

/// Oracle output and vendored vocabulary, imported rather than kept under
/// src/ so they stay out of the published package.
fn attachFixtures(b: *std.Build, mod: *std.Build.Module) void {
    // From tools/gen_pretok_cases.py and tools/gen_encode_cases.py.
    mod.addAnonymousImport("pretok_cases", .{
        .root_source_file = b.path(dir ++ "test/pretok_cases.txt"),
    });
    mod.addAnonymousImport("encode_cases", .{
        .root_source_file = b.path(dir ++ "test/encode_cases.txt"),
    });
    // The real GPT-2 tokenizer.json (MIT, from huggingface.co/gpt2), vendored
    // so end-to-end tests need no network.
    mod.addAnonymousImport("gpt2_tokenizer_json", .{
        .root_source_file = b.path(dir ++ "test/fixtures/gpt2_tokenizer.json"),
    });
}
