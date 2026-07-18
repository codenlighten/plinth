/*
 * Links plinth-gguf as a real consumer would: through the installed header
 * and the compiled library, no Zig involved. Exercises the mmap file path,
 * which the Zig tests do not, and catches any drift between the header and
 * the exports as a compile error.
 *
 * Usage: c_smoke <path-to.gguf>
 */

#include "plinth_gguf.h"

#include <stdio.h>
#include <string.h>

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

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <file.gguf>\n", argv[0]);
        return 2;
    }

    /* The mmap path: the handle owns the mapping. */
    plinth_gguf *g = NULL;
    plinth_gguf_status st = plinth_gguf_open_file(argv[1], &g);
    CHECK(st == PLINTH_GGUF_OK, "open_file: %s", plinth_gguf_status_message(st));
    if (st != PLINTH_GGUF_OK) return 1;

    CHECK(plinth_gguf_version(g) == 3, "version %u", plinth_gguf_version(g));
    CHECK(plinth_gguf_alignment(g) == 32, "alignment %u", plinth_gguf_alignment(g));
    CHECK(plinth_gguf_tensor_count(g) == 6, "tensor_count %llu",
          (unsigned long long)plinth_gguf_tensor_count(g));

    const char *name = NULL;
    size_t name_len = 0;
    st = plinth_gguf_get_string(g, "general.name", &name, &name_len);
    CHECK(st == PLINTH_GGUF_OK, "get_string: %s", plinth_gguf_status_message(st));
    CHECK(name_len == strlen("parity-fixture") &&
              memcmp(name, "parity-fixture", name_len) == 0,
          "general.name = '%.*s'", (int)name_len, name);

    uint64_t u = 0;
    st = plinth_gguf_get_u64(g, "test.u32", &u);
    CHECK(st == PLINTH_GGUF_OK && u == 4000000000ULL, "test.u32 = %llu",
          (unsigned long long)u);

    plinth_gguf_value_type vt;
    st = plinth_gguf_metadata_type(g, "test.tokens", &vt);
    CHECK(st == PLINTH_GGUF_OK && vt == PLINTH_GGUF_TYPE_ARRAY, "tokens type %d",
          (int)vt);

    /* Tensor descriptor + zero-copy data. */
    plinth_gguf_tensor_info info;
    st = plinth_gguf_tensor_by_name(g, "blk.0.attn_k.weight", &info);
    CHECK(st == PLINTH_GGUF_OK, "tensor_by_name: %s",
          plinth_gguf_status_message(st));
    CHECK(strcmp(info.type_name, "Q4_K") == 0, "type_name %s", info.type_name);
    CHECK(info.n_dims == 2 && info.dims[0] == 256 && info.dims[1] == 64,
          "dims %u [%llu,%llu]", info.n_dims, (unsigned long long)info.dims[0],
          (unsigned long long)info.dims[1]);

    /* Find the same tensor by index and confirm its data length matches. */
    int found = 0;
    for (uint64_t i = 0; i < plinth_gguf_tensor_count(g); i++) {
        plinth_gguf_tensor_info ti;
        if (plinth_gguf_tensor_at(g, i, &ti) != PLINTH_GGUF_OK) continue;
        if (ti.name_len == strlen("blk.0.attn_k.weight") &&
            memcmp(ti.name, "blk.0.attn_k.weight", ti.name_len) == 0) {
            const uint8_t *data = NULL;
            size_t dlen = 0;
            st = plinth_gguf_tensor_data(g, i, &data, &dlen);
            CHECK(st == PLINTH_GGUF_OK, "tensor_data: %s",
                  plinth_gguf_status_message(st));
            CHECK(dlen == info.byte_len, "data len %zu vs %zu", dlen,
                  info.byte_len);
            found = 1;
        }
    }
    CHECK(found, "did not find the tensor by index");

    /* Errors are statuses, not crashes. */
    st = plinth_gguf_tensor_at(g, 999, &info);
    CHECK(st == PLINTH_GGUF_NOT_FOUND, "expected NOT_FOUND, got %d", (int)st);
    st = plinth_gguf_get_string(g, "does.not.exist", &name, &name_len);
    CHECK(st == PLINTH_GGUF_NOT_FOUND, "expected NOT_FOUND, got %d", (int)st);

    plinth_gguf_free(g);
    plinth_gguf_free(NULL); /* documented no-op */

    /* Opening a non-GGUF file is a clean error. */
    plinth_gguf *bad = NULL;
    st = plinth_gguf_open((const uint8_t *)"nope", 4, &bad);
    CHECK(st == PLINTH_GGUF_NOT_GGUF, "expected NOT_GGUF, got %d", (int)st);

    if (failures == 0) {
        printf("c_smoke: all checks passed\n");
        return 0;
    }
    fprintf(stderr, "c_smoke: %d check(s) failed\n", failures);
    return 1;
}
