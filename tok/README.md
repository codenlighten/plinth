# plinth-tok

Byte-level BPE tokenization in Zig. Loads a HuggingFace `tokenizer.json` for
GPT-2-family models and encodes text to token ids, from Zig or from any
language that can call C.

Roughly **10x faster than HuggingFace `tokenizers`** on single-document
encoding, with **byte-identical output** — verified against the reference
implementations rather than asserted.

## Status

Works, and is tested hard. The scope is deliberately narrow: byte-level BPE
(GPT-2, RoBERTa, GPT-NeoX, and similar). A `tokenizer.json` using a
normalizer, a non-ByteLevel pre-tokenizer, or `add_prefix_space` is **rejected
at load** rather than tokenized incorrectly — wrong ids are worse than no ids,
because they fail silently downstream.

Not yet: WordPiece, Unigram/SentencePiece, offset tracking, truncation,
padding, batch encoding.

## Using it from Zig

```zig
const plinth_tok = @import("plinth_tok");

var tok = try plinth_tok.Tokenizer.initFromJson(allocator, tokenizer_json);
defer tok.deinit();

const ids = try tok.encode(allocator, "hello world");
defer allocator.free(ids);
// ids == { 31373, 995 }

const text = try tok.decode(allocator, ids);
defer allocator.free(text);
```

Add it as a dependency:

```sh
zig fetch --save <url-or-path>
```

```zig
// `plinth` is one package exposing one module per library; import just this one.
const dep = b.dependency("plinth", .{ .target = target, .optimize = optimize });
exe.root_module.addImport("plinth_tok", dep.module("plinth_tok"));
```

## Using it from C (or anything with a C FFI)

```sh
zig build -Doptimize=ReleaseFast   # -> zig-out/lib, zig-out/include
```

```c
#include "plinth_tok.h"

plinth_tok *tok;
if (plinth_tok_from_json(json, json_len, &tok) != PLINTH_TOK_OK) { /* ... */ }

uint32_t *ids; size_t n;
plinth_tok_encode(tok, "hello world", 11, &ids, &n);
/* ... */
plinth_tok_free_ids(ids, n);
plinth_tok_free(tok);
```

Static and shared libraries are both built. `plinth_tok_encode_into` writes to
a caller-owned buffer for hot paths that can't allocate per call; ids never
outnumber input bytes, so a buffer of `text_len` always suffices.

A tokenizer handle is immutable once loaded — any number of threads may encode
through one concurrently.

See `include/plinth_tok.h` for the full contract and `test/c_smoke.c` for a
working consumer.

### Cross-compilation

Every target below builds from a single command with no toolchain setup, which
is most of why this is written in Zig:

```sh
zig build -Doptimize=ReleaseSmall -Dtarget=aarch64-macos
```

Verified: `x86_64-linux-gnu`, `x86_64-linux-musl`, `aarch64-linux-gnu`,
`aarch64-linux-musl`, `aarch64-macos`, `x86_64-macos`, `x86_64-windows-gnu`,
`aarch64-windows-gnu`, `wasm32-wasi`, `riscv64-linux-musl`,
`arm-linux-musleabihf`. Static libraries land around 130–170 KB.

## How it works

Three layers, each usable on its own:

| | |
|---|---|
| `byte_level` | Maps all 256 bytes onto printable codepoints, GPT-2 style. This is why space is `Ġ` and merge rules read `Ġ t`. |
| `pre_tokenizer` | Splits text into words using GPT-2's regex, hand-written as a state machine. |
| `Bpe` | Merges one word. Rules resolve to `(u32, u32) -> {rank, id}` at load, so the merge loop compares integers and never touches a string. |

`Tokenizer` composes them: split off added tokens, pre-tokenize each segment
independently, byte-level BPE each word.

Encoding is *total*. A byte-level vocabulary covers all 256 bytes, which
`init` verifies, so no input is unrepresentable and there is no unknown-token
path. Invalid UTF-8 is the one refusal, because the reference implementations
work on `str` types that cannot represent it, so there is no correct answer to
copy.

## Correctness

The unit tests prove the pieces are self-consistent. They cannot prove
agreement with GPT-2 — a merge loop can be wrong in ways that look reasonable,
still roundtrip, and still pass every test written by whoever wrote the bug.
So the real checks are differential, against the reference implementations:

- **Pre-tokenization** — 3932 cases replayed from GPT-2's *verbatim* regex
  (handpicked edge cases plus seeded fuzz).
- **Full pipeline** — 4014 cases against HuggingFace `tokenizers` on the real
  GPT-2 vocabulary.
- **Decode** — checked against the reference ids, not against our own encoder,
  which a shared bug could satisfy trivially.

Both parity tests assert a minimum case count, so a failed embed fails loudly
instead of passing vacuously. Both were validated by deliberately breaking the
code and confirming they catch it.

Beyond the committed suite, all **327,129** tokens of *Moby Dick* encode
identically to HuggingFace and decode back byte-for-byte.

One subtlety worth recording, since it silently defeated an earlier version of
this library: GPT-2's `encoder.py` begins `import regex as re`. It uses the
third-party `regex` module, **not** stdlib `re`. They disagree about whether
U+001C–U+001F are `\s`, and `unicodedata`'s tables lag `regex`'s on recently
assigned codepoints. Tables generated from `re` or `unicodedata` produce a
tokenizer that passes its own tests and still disagrees with GPT-2 on real
text. `src/unicode_tables.zig` is generated from the `regex` module for
exactly this reason.

```sh
zig build test    # unit + parity + C API + C consumer smoke test
```

## Benchmark

```sh
zig build bench-tok -- corpus.txt 5
```

*Moby Dick* (1.18 MiB of English prose), single-threaded, one x86_64 core:

| | plinth-tok | HF `tokenizers` 0.23.1 |
|---|---|---|
| Encode | **18.7 MiB/s** | 1.9 MiB/s |
| Tokens/s | **5.21 M** | 0.52 M |
| Load `tokenizer.json` | **29.9 ms** | 75.8 ms |

Caveat worth stating plainly: HuggingFace also computes offsets, attention
masks, and word ids, which this does not. Some of that gap is work we simply
don't do. The comparison reflects what you get from `.encode(text).ids`, not a
claim that the BPE inner loop is 10x better.

The merge loop is `O(n²)` in word length — it rescans a word after each merge
rather than maintaining a heap. That's a deliberate bet that words are short
after pre-tokenization and the scan beats the bookkeeping. The benchmark is
where that bet gets checked; revisit it with numbers, not intuition.

## Regenerating the tables and oracles

Needs `pip install regex tokenizers`:

```sh
python3 tools/gen_unicode_tables.py > src/unicode_tables.zig
python3 tools/gen_pretok_cases.py   > test/pretok_cases.txt
python3 tools/gen_encode_cases.py   > test/encode_cases.txt
```

The generators are checked in so the tables are reproducible rather than a
mystery blob.

## Layout

```
include/plinth_tok.h   public C API
src/byte_level.zig     byte <-> codepoint mapping
src/pre_tokenizer.zig  GPT-2 regex as a state machine
src/unicode_tables.zig generated \p{L}, \p{N}, \s ranges
src/bpe.zig            merge algorithm over token ids
src/tokenizer.zig      tokenizer.json loading, full pipeline
src/c_api.zig          C ABI
src/parity.zig         differential tests vs the references
test/fixtures/         vendored GPT-2 tokenizer.json (MIT, see NOTICE)
tools/                 oracle + table generators
```

## License

MIT — see [LICENSE](LICENSE). Copyright (c) 2026 Gregory Ward,
SmartLedger.technology.

Bundled third-party data is attributed in [NOTICE](NOTICE); it is used only by
the test suite and is not part of the published package or any compiled
artifact.
