/*
 * Links plinth-tok the way a real consumer would: through the installed
 * header and the compiled library, with no Zig involved.
 *
 * The Zig tests exercise the same functions, but from inside the module --
 * they cannot catch a header that disagrees with the exports. A signature
 * mismatch here is a compile error, which is the point.
 *
 * Usage: c_smoke <path-to-tokenizer.json>
 */

#include "plinth_tok.h"

#include <stdio.h>
#include <stdlib.h>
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

static char *read_file(const char *path, size_t *out_len) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *buf = malloc((size_t)n);
    if (!buf) { fclose(f); return NULL; }
    if (fread(buf, 1, (size_t)n, f) != (size_t)n) { free(buf); fclose(f); return NULL; }
    fclose(f);
    *out_len = (size_t)n;
    return buf;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <tokenizer.json>\n", argv[0]);
        return 2;
    }

    size_t json_len = 0;
    char *json = read_file(argv[1], &json_len);
    CHECK(json != NULL, "could not read %s", argv[1]);
    if (!json) return 2;

    plinth_tok *tok = NULL;
    plinth_tok_status st = plinth_tok_from_json(json, json_len, &tok);
    CHECK(st == PLINTH_TOK_OK, "from_json: %s", plinth_tok_status_message(st));
    if (st != PLINTH_TOK_OK) { free(json); return 1; }

    /* The json buffer is documented as not retained -- prove it. Everything
     * below must keep working after the source bytes are gone. */
    free(json);

    CHECK(plinth_tok_vocab_size(tok) == 50257, "vocab size %u", plinth_tok_vocab_size(tok));

    /* Ids verified against HuggingFace tokenizers. */
    const char *text = "hello world";
    uint32_t *ids = NULL;
    size_t n = 0;
    st = plinth_tok_encode(tok, text, strlen(text), &ids, &n);
    CHECK(st == PLINTH_TOK_OK, "encode: %s", plinth_tok_status_message(st));
    CHECK(n == 2, "expected 2 ids, got %zu", n);
    if (n == 2) {
        CHECK(ids[0] == 31373 && ids[1] == 995, "got %u,%u", ids[0], ids[1]);
    }

    char *back = NULL;
    size_t back_len = 0;
    st = plinth_tok_decode(tok, ids, n, &back, &back_len);
    CHECK(st == PLINTH_TOK_OK, "decode: %s", plinth_tok_status_message(st));
    CHECK(back_len == strlen(text) && memcmp(back, text, back_len) == 0,
          "roundtrip gave '%.*s'", (int)back_len, back);
    plinth_tok_free_text(back, back_len);
    plinth_tok_free_ids(ids, n);

    /* Borrowed token text is byte-level: token 995 is "Ġworld". */
    const char *tt = NULL;
    size_t tt_len = 0;
    st = plinth_tok_token_text(tok, 995, &tt, &tt_len);
    CHECK(st == PLINTH_TOK_OK, "token_text: %s", plinth_tok_status_message(st));
    CHECK(tt_len == strlen("\xc4\xa0world") && memcmp(tt, "\xc4\xa0world", tt_len) == 0,
          "token 995 text '%.*s'", (int)tt_len, tt);

    /* The header's sizing promise: text_len elements always suffice. */
    uint32_t buf[64];
    size_t need = 0;
    st = plinth_tok_encode_into(tok, text, strlen(text), buf, 64, &need);
    CHECK(st == PLINTH_TOK_OK, "encode_into: %s", plinth_tok_status_message(st));
    CHECK(need == 2 && buf[0] == 31373 && buf[1] == 995, "encode_into gave %zu ids", need);

    /* A short buffer reports the requirement instead of truncating. */
    st = plinth_tok_encode_into(tok, text, strlen(text), buf, 1, &need);
    CHECK(st == PLINTH_TOK_BUFFER_TOO_SMALL, "expected BUFFER_TOO_SMALL, got %d", (int)st);
    CHECK(need == 2, "expected required length 2, got %zu", need);

    /* Errors surface as statuses, not crashes. */
    st = plinth_tok_encode(tok, "\xff\xfe", 2, &ids, &n);
    CHECK(st == PLINTH_TOK_INVALID_UTF8, "expected INVALID_UTF8, got %d", (int)st);

    uint32_t bogus = 999999;
    st = plinth_tok_decode(tok, &bogus, 1, &back, &back_len);
    CHECK(st == PLINTH_TOK_UNKNOWN_TOKEN_ID, "expected UNKNOWN_TOKEN_ID, got %d", (int)st);

    plinth_tok_free(tok);
    plinth_tok_free(NULL); /* documented no-op */

    if (failures == 0) {
        printf("c_smoke: all checks passed\n");
        return 0;
    }
    fprintf(stderr, "c_smoke: %d check(s) failed\n", failures);
    return 1;
}
