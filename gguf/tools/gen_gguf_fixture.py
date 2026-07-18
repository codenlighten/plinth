#!/usr/bin/env python3
"""Regenerate the parity fixture and its oracle dump.

Writes a realistic GGUF file with the `gguf` reference writer -- varied
metadata types, a couple of arrays, and tensors spanning several ggml types
and shapes -- then reads it back with the reference *reader* and records what
that reader sees. The Zig parity test parses the identical bytes and must
agree field for field.

This is what separates a parser that looks right from one that reads real
llama.cpp files correctly: the writer and reader are the same code that
produced every GGUF model in circulation.

Two outputs:
  test/fixtures/parity.gguf   the file, parsed byte-for-byte by both sides
  test/fixtures/parity.txt    the oracle dump the Zig test checks against

Requires: pip install gguf numpy
Usage: python3 tools/gen_gguf_fixture.py <out-dir>
"""

import os
import sys

try:
    import numpy as np
    import gguf
    from gguf import GGUFValueType as VT, GGMLQuantizationType as QT
except ImportError:
    sys.exit("error: needs `gguf` and `numpy` (pip install gguf numpy)")

# Deterministic: no RNG, so regenerating produces identical bytes.
GGUF = QT  # alias for readability


def build(path):
    w = gguf.GGUFWriter(path, arch="plinth-test")

    # -- metadata: one of every scalar type, plus arrays -----------------
    w.add_key_value("general.name", "parity-fixture", VT.STRING)
    w.add_key_value("test.u8", 200, VT.UINT8)
    w.add_key_value("test.i8", -50, VT.INT8)
    w.add_key_value("test.u16", 60000, VT.UINT16)
    w.add_key_value("test.i16", -12345, VT.INT16)
    w.add_key_value("test.u32", 4000000000, VT.UINT32)
    w.add_key_value("test.i32", -2000000000, VT.INT32)
    w.add_key_value("test.u64", 18000000000000000000, VT.UINT64)
    w.add_key_value("test.i64", -9000000000000000000, VT.INT64)
    w.add_key_value("test.f32", 3.5, VT.FLOAT32)  # exact in binary
    w.add_key_value("test.f64", -2.71875, VT.FLOAT64)  # exact in binary
    w.add_key_value("test.bool_t", True, VT.BOOL)
    w.add_key_value("test.bool_f", False, VT.BOOL)
    w.add_key_value("test.empty_str", "", VT.STRING)
    w.add_key_value("test.unicode", "héllo 日本語 👋", VT.STRING)

    # Arrays: strings (like a tokenizer vocab) and numbers.
    w.add_array("test.tokens", ["<s>", "hello", "", "▁the", "日"])
    w.add_array("test.ints", [1, 2, 3, 100, 65535])
    w.add_array("test.floats", [0.5, -0.25, 1.75])

    # -- tensors: a spread of ggml types and shapes ----------------------
    # Quantization runs along the last (fastest) dimension, so that dimension
    # must be a multiple of the type's block size.
    tensors = [
        ("tok_embd.weight", (256, 32), QT.F32),
        ("output.weight", (64, 32), QT.F16),
        ("blk.0.attn_q.weight", (64, 64), QT.Q4_0),    # block 32
        ("blk.0.attn_k.weight", (64, 256), QT.Q4_K),   # block 256
        ("blk.0.ffn_up.weight", (128, 256), QT.Q8_0),  # block 32
        ("blk.0.attn_norm.weight", (32,), QT.F32),
    ]
    for name, shape, qt in tensors:
        if qt == QT.F32:
            w.add_tensor(name, np.zeros(shape, dtype=np.float32))
        elif qt == QT.F16:
            w.add_tensor(name, np.zeros(shape, dtype=np.float16))
        else:
            # For pre-quantized data the writer takes the uint8 byte shape
            # (rows, bytes_per_row) and derives the logical shape itself.
            be, ts = gguf.GGML_QUANT_SIZES[qt]
            rows = 1
            for d in shape[:-1]:
                rows *= d
            bytes_per_row = shape[-1] // be * ts
            data = np.zeros((rows, bytes_per_row), dtype=np.uint8)
            w.add_tensor(name, data, raw_dtype=qt)

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def fmt_value(field):
    """Render a reference field as `type\\tvalue`, matching the Zig dump."""
    import gguf
    t = field.types[0]
    name = t.name  # e.g. UINT32, STRING, ARRAY

    def scalar(ftype, part):
        if ftype == gguf.GGUFValueType.STRING:
            return bytes(part).decode("utf-8")
        v = part
        # numpy scalar -> python scalar
        v = v.item() if hasattr(v, "item") else v
        if ftype == gguf.GGUFValueType.BOOL:
            return "1" if v else "0"
        if ftype in (gguf.GGUFValueType.FLOAT32, gguf.GGUFValueType.FLOAT64):
            return repr(float(v))
        return str(v)

    if t == gguf.GGUFValueType.ARRAY:
        elem_t = field.types[1]
        # field.data indexes into field.parts for each element.
        vals = []
        for di in field.data:
            vals.append(scalar(elem_t, field.parts[di]))
        return f"ARRAY:{elem_t.name}\t{len(vals)}\t{chr(31).join(vals)}"
    else:
        # scalar / string: value is the last part
        return f"{name}\t{scalar(t, field.parts[field.data[0]])}"


def dump(path, out):
    r = gguf.GGUFReader(path)
    lines = []
    lines.append(f"alignment\t{r.alignment}")
    lines.append(f"byte_order\t{r.byte_order}")

    # Metadata, in file order. r.fields is an ordered dict, but the reader
    # synthesizes three pseudo-fields from the header (GGUF.version,
    # GGUF.tensor_count, GGUF.kv_count) that are not real metadata KVs in the
    # file. The Zig parser exposes those as `version` and the tensor/kv counts,
    # not as metadata, so exclude them here.
    pseudo = {"GGUF.version", "GGUF.tensor_count", "GGUF.kv_count"}
    real = [(k, f) for k, f in r.fields.items() if k not in pseudo]
    lines.append(f"metadata_count\t{len(real)}")
    for key, field in real:
        lines.append(f"KV\t{key}\t{fmt_value(field)}")

    lines.append(f"tensor_count\t{len(r.tensors)}")
    for t in r.tensors:
        # GGUFReader.shape is already in file order (fastest-varying first),
        # the same order the raw uint64 dimensions appear in the file, which
        # is what the Zig parser reads. Do not reverse.
        dims = list(int(x) for x in t.shape)
        lines.append(
            f"T\t{t.name}\t{t.tensor_type.name}\t{t.tensor_type.value}\t"
            f"{','.join(map(str, dims))}\t{int(t.data_offset)}\t{int(t.n_bytes)}"
        )

    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote {len(r.fields)} metadata keys, {len(r.tensors)} tensors", file=sys.stderr)


def main():
    if len(sys.argv) < 2:
        sys.exit("usage: gen_gguf_fixture.py <out-dir>")
    out_dir = sys.argv[1]
    gguf_path = os.path.join(out_dir, "parity.gguf")
    txt_path = os.path.join(out_dir, "parity.txt")
    build(gguf_path)
    dump(gguf_path, txt_path)


if __name__ == "__main__":
    main()
