/*
 * Links plinth-kv as a real consumer would: through the installed header and
 * the compiled library, no Zig involved. Walks a realistic beam-search shape
 * -- prompt, fork, diverging writes with copy-on-write -- and checks the
 * geometry helpers. A header/export mismatch is a compile error.
 */

#include "plinth_kv.h"

#include <stdio.h>

static int failures = 0;

#define CHECK(cond, ...)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);               \
            fprintf(stderr, __VA_ARGS__);                                      \
            fprintf(stderr, "\n");                                             \
            failures++;                                                        \
        }                                                                      \
    } while (0)

int main(void) {
    plinth_kv *m = NULL;
    plinth_kv_status st = plinth_kv_open(64, 16, &m);
    CHECK(st == PLINTH_KV_OK, "open: %s", plinth_kv_status_message(st));
    if (st != PLINTH_KV_OK) return 1;

    CHECK(plinth_kv_capacity(m) == 64, "capacity %zu", plinth_kv_capacity(m));

    /* A prompt of 20 tokens: two blocks (16 + 4). */
    uint32_t seq;
    CHECK(plinth_kv_create_sequence(m, &seq) == PLINTH_KV_OK, "create");

    plinth_kv_cow cow[1];
    size_t cow_len = 0;
    st = plinth_kv_append_tokens(m, seq, 20, cow, 1, &cow_len);
    CHECK(st == PLINTH_KV_OK, "append: %s", plinth_kv_status_message(st));
    CHECK(cow_len == 0, "unexpected COW on a private sequence: %zu", cow_len);

    size_t len = 0;
    plinth_kv_sequence_length(m, seq, &len);
    CHECK(len == 20, "length %zu", len);

    size_t free_before = plinth_kv_free_blocks(m);

    /* Fork two beams; sharing means no new blocks yet. */
    uint32_t beam_a, beam_b;
    CHECK(plinth_kv_fork(m, seq, &beam_a) == PLINTH_KV_OK, "fork a");
    CHECK(plinth_kv_fork(m, seq, &beam_b) == PLINTH_KV_OK, "fork b");
    CHECK(plinth_kv_free_blocks(m) == free_before, "fork consumed blocks");

    /* Each beam writes one token into the shared partial block: two COWs, two
     * private blocks, and the beams must land on different blocks. */
    plinth_kv_slot sa, sb;
    st = plinth_kv_append_tokens(m, beam_a, 1, cow, 1, &cow_len);
    CHECK(st == PLINTH_KV_OK && cow_len == 1, "beam a COW %zu", cow_len);
    plinth_kv_get_slot(m, beam_a, 20, &sa);

    st = plinth_kv_append_tokens(m, beam_b, 1, cow, 1, &cow_len);
    CHECK(st == PLINTH_KV_OK && cow_len == 1, "beam b COW %zu", cow_len);
    plinth_kv_get_slot(m, beam_b, 20, &sb);

    CHECK(sa.block != sb.block, "beams alias block %u", sa.block);

    /* Freeing beams returns their private blocks; the shared prompt remains. */
    plinth_kv_free_sequence(m, beam_a);
    plinth_kv_free_sequence(m, beam_b);
    plinth_kv_free_sequence(m, seq);
    CHECK(plinth_kv_free_blocks(m) == plinth_kv_capacity(m), "leaked blocks: %zu free of %zu",
          plinth_kv_free_blocks(m), plinth_kv_capacity(m));

    /* Geometry: total size and a block offset, with a >4 GiB cache to prove
     * 64-bit arithmetic. */
    uint64_t total = 0;
    st = plinth_kv_cache_bytes(80, 8192, 16, 8, 128, 2, &total);
    CHECK(st == PLINTH_KV_OK, "cache_bytes: %s", plinth_kv_status_message(st));
    CHECK(total > (4ULL << 30), "expected > 4 GiB, got %llu", (unsigned long long)total);

    uint64_t off = 0, blen = 0;
    st = plinth_kv_block_offset(80, 8192, 16, 8, 128, 2, 79, 1, 8191, &off, &blen);
    CHECK(st == PLINTH_KV_OK, "block_offset: %s", plinth_kv_status_message(st));
    CHECK(off + blen <= total, "block runs past the cache");

    plinth_kv_free(m);
    plinth_kv_free(NULL); /* documented no-op */

    if (failures == 0) {
        printf("c_smoke: all checks passed\n");
        return 0;
    }
    fprintf(stderr, "c_smoke: %d check(s) failed\n", failures);
    return 1;
}
