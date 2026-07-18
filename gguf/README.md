# plinth-gguf

Parse GGUF model files — the format llama.cpp, Ollama, and the wider
local-inference ecosystem use — in Zig, with zero-copy, bounds-checked access
to tensor data. Usable from Zig or from any language with a C FFI.

Verified field-for-field against the reference `gguf` reader, including a real
19 MB Llama model: every metadata key and all 57 tensors match exactly.

## Status

Works, and is tested against the reference implementation. Scope is a
**reader**: header, metadata (all 13 value types, including nested arrays),
and tensor descriptors, plus safe access to each tensor's bytes. It does not
write GGUF, dequantize, or interpret weights — it hands you correct,
in-bounds slices and the metadata to make sense of them.

Little-endian GGUF v2 and v3. A big-endian file (rare, and carrying no in-file
flag) is rejected rather than misread.

## The guarantee

The reason to use this instead of casting structs over an mmap: **every
tensor's byte extent is validated at open time** — offset alignment, and that
`[offset, offset+size)` lies within the file. A truncated or corrupt file
fails at `parse`, never in a caller dereferencing a bad pointer. Sizes come
from the ggml block-layout table (`src/ggml_types.zig`, generated from the
`gguf` package), so an unknown or retired tensor type is a clean error, not a
mis-size.

## From Zig

```zig
const plinth_gguf = @import("plinth_gguf");

var model = try plinth_gguf.Gguf.parse(allocator, file_bytes);
defer model.deinit();

const arch = model.getString("general.architecture");
const n_layers = model.getU64("llama.block_count");

if (model.tensorByName("token_embd.weight")) |t| {
    std.debug.print("{s} {any}\n", .{ t.type_name, t.dims });
    const bytes = model.tensorData(t); // borrows file_bytes, always in bounds
}
```

`file_bytes` is borrowed for the model's lifetime — typically an mmap, so
nothing is copied. Add the dependency once and import the module:

```zig
const dep = b.dependency("plinth", .{ .target = target, .optimize = optimize });
exe.root_module.addImport("plinth_gguf", dep.module("plinth_gguf"));
```

## From C

```sh
zig build -Doptimize=ReleaseFast   # -> zig-out/lib, zig-out/include
```

```c
#include "plinth_gguf.h"

plinth_gguf *g;
if (plinth_gguf_open_file("model.gguf", &g) != PLINTH_GGUF_OK) { /* ... */ }

plinth_gguf_tensor_info info;
plinth_gguf_tensor_by_name(g, "token_embd.weight", &info);
// info.type_name, info.dims[0..n_dims], info.byte_len, info.file_offset

const uint8_t *data; size_t len;
plinth_gguf_tensor_data(g, 0, &data, &len);  // bounds-validated slice

plinth_gguf_free(g);
```

`plinth_gguf_open_file` mmaps the file (where supported) and the handle owns
the mapping; `plinth_gguf_open` parses bytes you already hold. Static and
shared libraries are both built. A handle is immutable once opened, so
concurrent reads are safe. See `include/plinth_gguf.h` for the full contract
and `test/c_smoke.c` for a working consumer.

### Cross-compilation

Builds for all of `x86_64`/`aarch64` Linux (gnu/musl), macOS, Windows,
`wasm32-wasi`, `riscv64`, and `arm` from a single command. On POSIX the file
path uses `mmap`; on Windows and wasm it falls back to reading the file into
memory (correct, just not lazy).

## Correctness

The parser's own tests use an in-memory GGUF writer (`src/builder.zig`) to
construct exactly the file each case needs — including deliberately broken
ones: truncated tensor data, misaligned offsets, non-power-of-two alignment,
unknown tensor types, quantized shapes that aren't block multiples, byte-
swapped headers. Each is checked to fail at `parse`.

But a parser that only agrees with its own writer proves little. The real
check is differential, against the `gguf` reference library:

- **`src/parity.zig`** parses the exact bytes the reference *writer* produced
  and checks every field against what the reference *reader* sees — alignment,
  each metadata key's type and value, and each tensor's type, shape, absolute
  offset, and byte length.
- Beyond the committed fixture, a real 19 MB `stories15M` Llama model (Q4_0/
  Q8_0/F32, 20 metadata keys, 57 tensors) parses **identically** to the
  reference — every type, dimension, offset, and length.

The parity test was validated by deliberately corrupting the byte-length
computation and confirming it fails.

```sh
zig build test    # unit + parity + C API + C consumer smoke test
```

## Benchmark

```sh
zig build bench-gguf -- model.gguf 50
```

Parsing the 19 MB `stories15M` model (metadata + full tensor table, the work
before any weights are read):

| | plinth-gguf | `gguf` (Python) |
|---|---|---|
| Parse | **~2 ms** | ~1090 ms |

The reference does more — it builds numpy views over every tensor — so this is
not a like-for-like inner-loop comparison. It reflects the cost of getting a
usable model handle: descriptors and metadata, ready to read.

## Layout

```
include/plinth_gguf.h   public C API
src/cursor.zig          bounds-checked little-endian byte cursor
src/ggml_types.zig      generated ggml block-layout table
src/gguf.zig            the parser + public types
src/builder.zig         in-memory writer (tests only)
src/mapping.zig         mmap / read-into-memory file backing
src/c_api.zig           C ABI
src/parity.zig          differential test vs the gguf reference
test/fixtures/          reference-written fixture + oracle dump
tools/                  table + fixture generators
```

## Regenerating

Needs `pip install gguf numpy`:

```sh
python3 tools/gen_ggml_types.py   > src/ggml_types.zig
python3 tools/gen_gguf_fixture.py   test/fixtures
```
