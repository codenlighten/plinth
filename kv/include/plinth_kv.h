/*
 * plinth-kv -- paged KV-cache block management.
 *
 * The bookkeeping under an LLM serving stack: fixed-size cache blocks,
 * reference-counted for cheap prefix sharing and forking, with copy-on-write
 * when a shared block is written. This tracks block *indices*; the KV tensors
 * live wherever you keep them, and the geometry helpers below map a block to a
 * byte range there.
 *
 * Errors: every fallible call returns plinth_kv_status; out-params are written
 * only on PLINTH_KV_OK. Null pointers return PLINTH_KV_NULL_ARGUMENT rather
 * than crashing. PLINTH_KV_OUT_OF_BLOCKS is backpressure, not a failure --
 * evict a sequence and retry.
 *
 * Threading: a manager is not internally synchronized; serialize calls that
 * mutate it.
 */

#ifndef PLINTH_KV_H
#define PLINTH_KV_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct plinth_kv plinth_kv;

typedef enum {
    PLINTH_KV_OK = 0,
    PLINTH_KV_NULL_ARGUMENT = 1,
    PLINTH_KV_OUT_OF_MEMORY = 2,
    PLINTH_KV_OUT_OF_BLOCKS = 3,     /* no free blocks; evict and retry */
    PLINTH_KV_UNKNOWN_SEQUENCE = 4,
    PLINTH_KV_OUT_OF_RANGE = 5,
    PLINTH_KV_INVALID_GEOMETRY = 6,
    PLINTH_KV_COW_BUFFER_TOO_SMALL = 7,
    PLINTH_KV_INTERNAL = 8
} plinth_kv_status;

/* Copy-on-write instruction: copy the KV bytes of block `from` into `to`. */
typedef struct {
    uint32_t from;
    uint32_t to;
} plinth_kv_cow;

/* Physical location of a token: which block and the offset within it. */
typedef struct {
    uint32_t block;
    uint32_t offset;
} plinth_kv_slot;

const char *plinth_kv_status_message(plinth_kv_status status);

/* Create a manager over `num_blocks` blocks of `block_size` tokens each. */
plinth_kv_status plinth_kv_open(size_t num_blocks, uint32_t block_size,
                                plinth_kv **out);

/* Release a manager and all its sequences. Null is a no-op. */
void plinth_kv_free(plinth_kv *handle);

size_t plinth_kv_capacity(const plinth_kv *handle);
size_t plinth_kv_free_blocks(const plinth_kv *handle);

/* Create an empty sequence; its id is written to *out_seq. */
plinth_kv_status plinth_kv_create_sequence(plinth_kv *handle, uint32_t *out_seq);

plinth_kv_status plinth_kv_sequence_length(plinth_kv *handle, uint32_t seq,
                                           size_t *out_len);

/* Blocks that appending `n` tokens would consume (including a copy-on-write
 * of a shared partial block). For scheduling headroom checks. */
plinth_kv_status plinth_kv_blocks_to_append(plinth_kv *handle, uint32_t seq,
                                            size_t n, size_t *out_blocks);

/*
 * Append `n` tokens to `seq`. Copy-on-write instructions are written to
 * `cow_buf` (capacity `cow_cap`), count in *cow_len. At most one COW occurs
 * per call, so cow_cap >= 1 always suffices; pass NULL/0 only if you know no
 * shared block is being written.
 *
 * Atomic: PLINTH_KV_OUT_OF_BLOCKS or PLINTH_KV_COW_BUFFER_TOO_SMALL leaves the
 * sequence unchanged (with the required COW count in *cow_len for the latter).
 */
plinth_kv_status plinth_kv_append_tokens(plinth_kv *handle, uint32_t seq,
                                         size_t n, plinth_kv_cow *cow_buf,
                                         size_t cow_cap, size_t *cow_len);

/* Fork `parent` into a new sequence sharing all its blocks by reference. */
plinth_kv_status plinth_kv_fork(plinth_kv *handle, uint32_t parent,
                                uint32_t *out_child);

/* Free a sequence, dropping a reference to each of its blocks. */
plinth_kv_status plinth_kv_free_sequence(plinth_kv *handle, uint32_t seq);

/* Physical slot for logical token position `pos`. */
plinth_kv_status plinth_kv_get_slot(plinth_kv *handle, uint32_t seq, size_t pos,
                                plinth_kv_slot *out_slot);

/*
 * Geometry: stateless byte-offset arithmetic for the standard paged layout
 *   cache[layer][kv][block][slot][head][dim]
 * with kv = 0 for keys, 1 for values. Dimensions are passed per call.
 */

/* Total bytes a cache of this geometry needs. */
plinth_kv_status plinth_kv_cache_bytes(uint32_t num_layers, uint32_t num_blocks,
                                       uint32_t block_size, uint32_t num_kv_heads,
                                       uint32_t head_dim, uint32_t dtype_size,
                                       uint64_t *out_bytes);

/*
 * Byte offset of block `block` for (layer, kv) within the cache buffer, plus
 * the block's byte length in *out_len.
 */
plinth_kv_status plinth_kv_block_offset(uint32_t num_layers, uint32_t num_blocks,
                                        uint32_t block_size, uint32_t num_kv_heads,
                                        uint32_t head_dim, uint32_t dtype_size,
                                        uint32_t layer, uint32_t kv, uint32_t block,
                                        uint64_t *out_offset, uint64_t *out_len);

#ifdef __cplusplus
}
#endif

#endif /* PLINTH_KV_H */
