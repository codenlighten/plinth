/*
 * plinth-gguf -- parse GGUF model files with zero-copy, bounds-checked access.
 *
 * Reads the header, metadata, and tensor descriptors of a GGUF file (the
 * format llama.cpp and friends use) and hands back read-only views into the
 * file. Tensor byte extents are validated at open time, so any slice this
 * returns is safe to read.
 *
 * Two ways to open:
 *   plinth_gguf_open       -- parse bytes you already hold (borrowed)
 *   plinth_gguf_open_file  -- map the file yourself; the handle owns the map
 *
 * Memory: nothing returned is separately freed. Borrowed slices (strings,
 * tensor names, tensor data, dims) live until plinth_gguf_free. For
 * plinth_gguf_open, the bytes you pass must outlive the handle.
 *
 * Errors: every fallible call returns plinth_gguf_status; out-params are
 * written only on PLINTH_GGUF_OK. Null pointers return
 * PLINTH_GGUF_NULL_ARGUMENT rather than crashing.
 *
 * Threading: a handle is immutable once opened; concurrent reads are safe.
 *
 * Scope: little-endian GGUF v2 and v3. A big-endian file is rejected, not
 * misread.
 */

#ifndef PLINTH_GGUF_H
#define PLINTH_GGUF_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct plinth_gguf plinth_gguf;

typedef enum {
    PLINTH_GGUF_OK = 0,
    PLINTH_GGUF_NULL_ARGUMENT = 1,
    PLINTH_GGUF_OUT_OF_MEMORY = 2,
    PLINTH_GGUF_NOT_GGUF = 3,
    PLINTH_GGUF_UNSUPPORTED_VERSION = 4,
    PLINTH_GGUF_BIG_ENDIAN = 5,
    PLINTH_GGUF_UNKNOWN_VALUE_TYPE = 6,
    PLINTH_GGUF_MALFORMED_VALUE = 7,
    PLINTH_GGUF_BAD_ALIGNMENT = 8,
    PLINTH_GGUF_UNSUPPORTED_TENSOR_TYPE = 9,
    PLINTH_GGUF_MISALIGNED_TENSOR_SHAPE = 10,
    PLINTH_GGUF_TENSOR_OUT_OF_RANGE = 11,
    PLINTH_GGUF_BAD_SIZE = 12,
    PLINTH_GGUF_IO_ERROR = 13,
    PLINTH_GGUF_NOT_FOUND = 14
} plinth_gguf_status;

/* Metadata value type tags; integer values match the GGUF wire format. */
typedef enum {
    PLINTH_GGUF_TYPE_UINT8 = 0,
    PLINTH_GGUF_TYPE_INT8 = 1,
    PLINTH_GGUF_TYPE_UINT16 = 2,
    PLINTH_GGUF_TYPE_INT16 = 3,
    PLINTH_GGUF_TYPE_UINT32 = 4,
    PLINTH_GGUF_TYPE_INT32 = 5,
    PLINTH_GGUF_TYPE_FLOAT32 = 6,
    PLINTH_GGUF_TYPE_BOOL = 7,
    PLINTH_GGUF_TYPE_STRING = 8,
    PLINTH_GGUF_TYPE_ARRAY = 9,
    PLINTH_GGUF_TYPE_UINT64 = 10,
    PLINTH_GGUF_TYPE_INT64 = 11,
    PLINTH_GGUF_TYPE_FLOAT64 = 12
} plinth_gguf_value_type;

/*
 * A tensor descriptor. All pointers borrow from the handle and are valid
 * until plinth_gguf_free. `name` is not NUL-terminated -- use `name_len`.
 * `dims` has `n_dims` entries, fastest-varying dimension first.
 */
typedef struct {
    const char *name;
    size_t name_len;
    uint32_t n_dims;
    uint32_t type_id;         /* ggml type id */
    const char *type_name;    /* NUL-terminated, e.g. "Q4_K" */
    uint64_t n_elements;
    size_t byte_len;
    size_t file_offset;       /* absolute offset into the file image */
    const uint64_t *dims;
} plinth_gguf_tensor_info;

const char *plinth_gguf_status_message(plinth_gguf_status status);

/*
 * Parse GGUF bytes the caller holds. `bytes` is borrowed and must stay valid
 * and unmodified until plinth_gguf_free. On OK, *out owns resources freed by
 * plinth_gguf_free.
 */
plinth_gguf_status plinth_gguf_open(const uint8_t *bytes, size_t len,
                                    plinth_gguf **out);

/*
 * Open and map a GGUF file (mmap where supported). The handle owns the
 * mapping. `path` is a NUL-terminated native path.
 */
plinth_gguf_status plinth_gguf_open_file(const char *path, plinth_gguf **out);

/* Release a handle and any mapping it owns. Null is a no-op. */
void plinth_gguf_free(plinth_gguf *handle);

/* Header fields. Return 0 if handle is null. */
uint32_t plinth_gguf_version(const plinth_gguf *handle);
uint32_t plinth_gguf_alignment(const plinth_gguf *handle);
uint64_t plinth_gguf_metadata_count(const plinth_gguf *handle);
uint64_t plinth_gguf_tensor_count(const plinth_gguf *handle);

/* Type tag of metadata `key`. PLINTH_GGUF_NOT_FOUND if absent. */
plinth_gguf_status plinth_gguf_metadata_type(const plinth_gguf *handle,
                                          const char *key,
                                          plinth_gguf_value_type *out_type);

/*
 * Borrowed string metadata. *out_text is NOT NUL-terminated; *out_len gives
 * the length. NOT_FOUND if absent or not a string.
 */
plinth_gguf_status plinth_gguf_get_string(const plinth_gguf *handle,
                                          const char *key,
                                          const char **out_text,
                                          size_t *out_len);

/*
 * Any integer metadata coerced to u64. NOT_FOUND if absent or non-integer.
 */
plinth_gguf_status plinth_gguf_get_u64(const plinth_gguf *handle,
                                       const char *key, uint64_t *out_value);

/* Tensor descriptor by index [0, tensor_count). NOT_FOUND if out of range. */
plinth_gguf_status plinth_gguf_tensor_at(const plinth_gguf *handle,
                                         uint64_t index,
                                         plinth_gguf_tensor_info *out_info);

/* Tensor descriptor by name. NOT_FOUND if no such tensor. */
plinth_gguf_status plinth_gguf_tensor_by_name(const plinth_gguf *handle,
                                              const char *name,
                                              plinth_gguf_tensor_info *out_info);

/*
 * Borrowed tensor data for the tensor at `index`. Validated in-bounds at open
 * time. *out_data is not NUL-terminated and may contain any bytes.
 */
plinth_gguf_status plinth_gguf_tensor_data(const plinth_gguf *handle,
                                           uint64_t index,
                                           const uint8_t **out_data,
                                           size_t *out_len);

/*
 * NUL-terminated ggml type name for a type id ("UNKNOWN" if unsized). Static
 * storage; never freed.
 */
const char *plinth_gguf_type_name(uint32_t type_id);

#ifdef __cplusplus
}
#endif

#endif /* PLINTH_GGUF_H */
