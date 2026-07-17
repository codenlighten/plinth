/*
 * plinth-tok -- byte-level BPE tokenization.
 *
 * Loads a HuggingFace `tokenizer.json` for a byte-level BPE model (GPT-2 and
 * its descendants) and encodes text to token ids.
 *
 * Memory: anything the library hands back is released with the matching
 * plinth_tok_free_* call, never with free(). Sizes must be passed back in --
 * the allocator needs them.
 *
 * Errors: every fallible call returns plinth_tok_status. Out-parameters are
 * written only on PLINTH_TOK_OK, except plinth_tok_encode_into, which always
 * reports the required length. Null pointers produce
 * PLINTH_TOK_NULL_ARGUMENT rather than a crash.
 *
 * Threading: a plinth_tok is immutable once created. Any number of threads
 * may encode and decode through the same handle concurrently. Creating and
 * freeing are not synchronized.
 *
 * Unsupported files are rejected at load rather than tokenized incorrectly:
 * a tokenizer.json with a normalizer, a non-ByteLevel pre-tokenizer, or
 * add_prefix_space returns PLINTH_TOK_UNSUPPORTED_COMPONENT. Wrong ids are
 * worse than no ids.
 */

#ifndef PLINTH_TOK_H
#define PLINTH_TOK_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Opaque tokenizer handle. */
typedef struct plinth_tok plinth_tok;

typedef enum {
    PLINTH_TOK_OK = 0,
    PLINTH_TOK_NULL_ARGUMENT = 1,
    PLINTH_TOK_OUT_OF_MEMORY = 2,
    /* Text passed to encode was not valid UTF-8. */
    PLINTH_TOK_INVALID_UTF8 = 3,
    PLINTH_TOK_MALFORMED_JSON = 4,
    PLINTH_TOK_MALFORMED_MERGES = 5,
    /* Vocabulary ids are not a contiguous 0..n-1 range. */
    PLINTH_TOK_NON_CONTIGUOUS_VOCAB = 6,
    PLINTH_TOK_ADDED_TOKEN_NOT_IN_VOCAB = 7,
    /* Vocabulary does not cover all 256 bytes. */
    PLINTH_TOK_INCOMPLETE_BYTE_VOCAB = 8,
    PLINTH_TOK_BAD_MERGE_RULE = 9,
    PLINTH_TOK_DUPLICATE_TOKEN = 10,
    /* File uses a component this library does not implement. */
    PLINTH_TOK_UNSUPPORTED_COMPONENT = 11,
    PLINTH_TOK_UNKNOWN_TOKEN_ID = 12,
    PLINTH_TOK_INVALID_BYTE_LEVEL = 13,
    /* Caller buffer too small; retry at the reported length. */
    PLINTH_TOK_BUFFER_TOO_SMALL = 14
} plinth_tok_status;

/* Static, NUL-terminated description of a status. Never freed. */
const char *plinth_tok_status_message(plinth_tok_status status);

/*
 * Parse a tokenizer.json. `json` need not be NUL-terminated and is not
 * retained -- the caller may free it immediately after this returns.
 *
 * On PLINTH_TOK_OK, *out must be released with plinth_tok_free.
 */
plinth_tok_status plinth_tok_from_json(const char *json, size_t json_len,
                                       plinth_tok **out);

/* Release a tokenizer. Null is a no-op. */
void plinth_tok_free(plinth_tok *tok);

/* Vocabulary size. Returns 0 if `tok` is null. */
uint32_t plinth_tok_vocab_size(const plinth_tok *tok);

/*
 * Byte-level text of a token id.
 *
 * Borrowed: *out_text points into `tok` and is valid until plinth_tok_free.
 * Not NUL-terminated. This is byte-level form -- token 995 is "Ġworld", not
 * " world". Use plinth_tok_decode to recover real text.
 */
plinth_tok_status plinth_tok_token_text(const plinth_tok *tok, uint32_t id,
                                        const char **out_text, size_t *out_len);

/*
 * Encode text to token ids.
 *
 * On PLINTH_TOK_OK, *out_ids holds *out_len ids and must be released with
 * plinth_tok_free_ids(*out_ids, *out_len). Empty input yields *out_len == 0
 * with a valid pointer that still requires freeing.
 */
plinth_tok_status plinth_tok_encode(const plinth_tok *tok, const char *text,
                                    size_t text_len, uint32_t **out_ids,
                                    size_t *out_len);

/*
 * Encode into a caller-owned buffer, avoiding an allocation per call.
 *
 * *out_len always receives the number of ids the input produces, even when
 * that exceeds `cap` -- in which case this returns
 * PLINTH_TOK_BUFFER_TOO_SMALL and writes nothing to out_ids.
 *
 * Sizing: ids never outnumber input bytes, because BPE only merges. A buffer
 * of text_len elements always succeeds in a single call.
 */
plinth_tok_status plinth_tok_encode_into(const plinth_tok *tok, const char *text,
                                         size_t text_len, uint32_t *out_ids,
                                         size_t cap, size_t *out_len);

/* Release ids from plinth_tok_encode. `len` must be that call's *out_len. */
void plinth_tok_free_ids(uint32_t *ids, size_t len);

/*
 * Decode ids back to text.
 *
 * On PLINTH_TOK_OK, *out_text holds *out_len bytes, released with
 * plinth_tok_free_text(*out_text, *out_len). The result is NOT NUL-terminated
 * and may contain NUL bytes -- token text is arbitrary bytes. Do not use
 * strlen on it.
 *
 * Special tokens decode to their literal content, equivalent to
 * HuggingFace's skip_special_tokens=False.
 */
plinth_tok_status plinth_tok_decode(const plinth_tok *tok, const uint32_t *ids,
                                    size_t ids_len, char **out_text,
                                    size_t *out_len);

/* Release text from plinth_tok_decode. `len` must be that call's *out_len. */
void plinth_tok_free_text(char *text, size_t len);

#ifdef __cplusplus
}
#endif

#endif /* PLINTH_TOK_H */
