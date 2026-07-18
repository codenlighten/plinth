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

More are planned (KV-cache management, continuous batching). Each lands as its
own module under its own directory.

Both libraries are verified against their reference implementations
(HuggingFace `tokenizers`; the `gguf` reader) rather than against their own
output, and both cross-compile to 11 targets.

## Build

```sh
zig build test               # every library's tests
zig build bench-tok  -- corpus.txt 5
zig build bench-gguf -- model.gguf 50
```

Per-library detail lives in each library's README — see **[tok/README.md](tok/README.md)**.

## License

MIT — see [LICENSE](LICENSE). Copyright (c) 2026 Gregory Ward,
SmartLedger.technology. Bundled third-party test data is attributed in
[NOTICE](NOTICE) and ships in neither the package nor any artifact.
