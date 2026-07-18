# plinth-kv

Paged KV-cache block management in Zig — the bookkeeping under an LLM serving
stack, modeled on vLLM's PagedAttention. Fixed-size cache blocks,
reference-counted for cheap prefix sharing and forking, with copy-on-write when
a shared block is written. Usable from Zig or through a C ABI.

This tracks block **indices**, not the KV bytes. The key/value tensors live
wherever you keep them (GPU, host arena); the library tells you which physical
block each token maps to, and its `Geometry` helper turns that into a byte
range. Keeping the policy (which block goes where, when to copy) separate from
the memory (the actual tensors) is what makes it portable and testable.

## Status

Works, and tested hard. Scope is the block-management core:

- **`BlockPool`** — reference-counted physical block allocator with a free
  list.
- **`BlockManager`** — sequences and their block tables; `appendTokens`,
  `fork` (share by reference), `freeSequence`, and copy-on-write on shared
  blocks. Append is atomic: if the pool is short, nothing changes.
- **`Geometry`** — byte-offset arithmetic for the standard paged layout,
  `cache[layer][kv][block][slot][head][dim]`, in overflow-checked u64.

Not in scope: attention kernels, dtype-aware copying, eviction/scheduling
policy, cross-thread locking. Those sit above this — it gives them a correct,
fast substrate to build on.

## From Zig

```zig
const kv = @import("plinth_kv");

var mgr = try kv.BlockManager.init(allocator, num_blocks, block_size);
defer mgr.deinit();

const seq = try mgr.createSequence();
try mgr.appendTokens(seq, prompt_len, null);   // allocate blocks for the prompt

const beam = try mgr.fork(seq);                // shares every block, no copy

var cows: std.ArrayList(kv.Cow) = .empty;
defer cows.deinit(allocator);
try mgr.appendTokens(beam, 1, &cows);          // writing a shared block copies it
for (cows.items) |cow| copyKvBlock(cow.from, cow.to);  // you move the bytes

const slot = try mgr.slotOf(beam, 0);          // {block, offset} for token 0
```

Add the dependency once and import the module:

```zig
const dep = b.dependency("plinth", .{ .target = target, .optimize = optimize });
exe.root_module.addImport("plinth_kv", dep.module("plinth_kv"));
```

## From C

```sh
zig build -Doptimize=ReleaseFast   # -> zig-out/lib, zig-out/include
```

```c
#include "plinth_kv.h"

plinth_kv *m;
plinth_kv_open(/*num_blocks=*/4096, /*block_size=*/16, &m);

uint32_t seq;
plinth_kv_create_sequence(m, &seq);

plinth_kv_cow cow[1];
size_t n_cow;
plinth_kv_append_tokens(m, seq, prompt_len, cow, 1, &n_cow);

uint32_t beam;
plinth_kv_fork(m, seq, &beam);
plinth_kv_append_tokens(m, beam, 1, cow, 1, &n_cow);   // n_cow may be 1
for (size_t i = 0; i < n_cow; i++) copy_kv_block(cow[i].from, cow[i].to);

plinth_kv_free(m);
```

`plinth_kv_append_tokens` is atomic: out-of-blocks or a too-small COW buffer
leaves the sequence untouched. See `include/plinth_kv.h` for the full contract
and `test/c_smoke.c` for a beam-search-shaped consumer. Static and shared
libraries are both built; cross-compiles to 11 targets.

## Correctness

There is no external reference implementation to diff against, so correctness
rests on two things checked under randomized operation sequences:

1. **A structural invariant, after every mutation** (`assertConsistent`):
   every physical block's refcount equals the number of block-table slots
   across all live sequences that point at it, the free list is a duplicate-
   free set of exactly the zero-refcount blocks, and each table's length
   matches its token count. A missed incRef on fork, a missed decRef on free
   or COW, a double-count — any of them breaks this immediately. Driven by
   4000+ random create/append/fork/free operations.

2. **A behavioral differential** (`model_test.zig`): a shadow model tracks the
   content written to every physical slot and what each sequence expects to
   read there. Driving 6000 random operations — faithfully applying the
   manager's copy-on-write instructions to the shadow cells, as a real caller
   would — it asserts after every step that **no sequence ever reads content
   another sequence wrote.** That is the property a serving system depends on,
   and copy-on-write exists to guarantee it.

The behavioral test was validated by disabling copy-on-write and confirming it
catches the resulting cross-sequence corruption (a sequence reading a sibling's
token).

```sh
zig build test    # unit + invariant + behavioral + C API + C consumer
```

## Benchmark

```sh
zig build bench-kv -- 16384 16 20000000
```

A steady-state serving workload (a bounded active set of sequences growing to
random target lengths, then completing and recycling their blocks) sustains
roughly **35–40 M append operations per second** single-threaded — each append
being the block-table and refcount bookkeeping for one token. The intent is a
regression signal for the core path, not a serving-system number.

## Layout

```
include/plinth_kv.h    public C API
src/block_pool.zig     reference-counted physical block allocator
src/block_manager.zig  sequences, forking, copy-on-write
src/geometry.zig       block/slot -> byte offset arithmetic
src/model_test.zig     behavioral differential (content isolation)
src/c_api.zig          C ABI
test/c_smoke.c         beam-search-shaped C consumer
```
