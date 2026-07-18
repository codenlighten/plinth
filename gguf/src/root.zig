//! plinth-gguf — parse GGUF model files with zero-copy, bounds-checked access.
//!
//! ```zig
//! var model = try plinth_gguf.Gguf.parse(allocator, file_bytes);
//! defer model.deinit();
//!
//! const name = model.getString("general.name");
//! if (model.tensorByName("token_embd.weight")) |t| {
//!     const bytes = model.tensorData(t); // borrows file_bytes, always in bounds
//! }
//! ```
//!
//! `file_bytes` is borrowed for the lifetime of the `Gguf` — typically an mmap
//! of the model file, so nothing is copied.

const std = @import("std");

pub const Gguf = @import("gguf.zig");
pub const ggml_types = @import("ggml_types.zig");
pub const Cursor = @import("cursor.zig");

/// Convenience re-exports.
pub const Value = Gguf.Value;
pub const Type = Gguf.Type;
pub const Tensor = Gguf.Tensor;

test {
    _ = Gguf;
    _ = ggml_types;
    _ = Cursor;
    _ = @import("builder.zig");
    _ = @import("parity.zig");
    // c_api.zig is absent on purpose: it links libc, and the public module
    // must not drag libc onto Zig consumers. Its tests run on the C module in
    // build.zig.
}
