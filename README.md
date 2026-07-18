# plinth

Foundational libraries for AI infrastructure, in Zig. Small, finishable pieces
that any language can link — the parts of an inference stack that have stopped
moving and can simply be made correct and fast.

One Zig package exposes one module per library. Fetch `plinth` once and import
only what you use; Zig compiles lazily, so unused modules cost nothing. (Zig's
package manager can't fetch a subdirectory of a repo, which is why these are
modules of one package rather than separate packages.)

## Libraries

| | | |
|---|---|---|
| **[tok](tok/)** | byte-level BPE tokenization | ✅ working — module `plinth_tok`, plus a C ABI |
| **[gguf](gguf/)** | GGUF model-file parsing (zero-copy, bounds-checked) | ✅ working — module `plinth_gguf`, plus a C ABI |
| **[kv](kv/)** | paged KV-cache block management (PagedAttention-style) | ✅ working — module `plinth_kv`, plus a C ABI |

More may follow (continuous batching, sampling). Each lands as its own module
under its own directory.

Every library is verified against an independent standard — the reference
implementation where one exists (HuggingFace `tokenizers`; the `gguf` reader),
or, for `kv`, a shadow model plus structural invariants under randomized
operations. All three cross-compile to 11 targets.

## Build

```sh
zig build test               # every library's tests
zig build bench-tok  -- corpus.txt 5
zig build bench-gguf -- model.gguf 50
zig build bench-kv   -- 16384 16 20000000
```

Per-library detail lives in each library's README — see **[tok/README.md](tok/README.md)**.

## License

MIT — see [LICENSE](LICENSE). Copyright (c) 2026 Gregory Ward,
SmartLedger.technology. Bundled third-party test data is attributed in
[NOTICE](NOTICE) and ships in neither the package nor any artifact.
