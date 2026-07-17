//! plinth-tok — byte-level BPE tokenization.
//!
//! Load a `tokenizer.json` and encode:
//!
//!     var tok = try plinth_tok.Tokenizer.initFromJson(allocator, json);
//!     defer tok.deinit();
//!     const ids = try tok.encode(allocator, "hello world");
//!     defer allocator.free(ids);
//!
//! The layers underneath are public too, for callers that need one without
//! the others: `pre_tokenizer` splits text into words, `Bpe` merges a single
//! word, and `byte_level` maps bytes to GPT-2's printable codepoints.

const std = @import("std");

pub const Tokenizer = @import("tokenizer.zig");
pub const Bpe = @import("bpe.zig");
pub const pre_tokenizer = @import("pre_tokenizer.zig");
pub const byte_level = @import("byte_level.zig");
pub const unicode_tables = @import("unicode_tables.zig");

test {
    _ = byte_level;
    _ = Bpe;
    _ = pre_tokenizer;
    _ = Tokenizer;
    _ = @import("case_file.zig");
    _ = @import("parity.zig");
    // c_api.zig is deliberately absent: it allocates through libc, and the
    // Zig module must not drag a libc dependency onto Zig consumers. Its
    // tests run against the C module -- see the `test` step in build.zig.
}
