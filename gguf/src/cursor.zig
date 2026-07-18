//! A bounds-checked forward cursor over a byte buffer.
//!
//! GGUF is parsed straight from bytes the caller mmap'd, so a malformed or
//! truncated file must never read out of bounds -- that safety is the reason
//! to use this library instead of casting structs over the mapping. Every
//! read here is bounds-checked, and integers are decoded little-endian
//! regardless of host byte order.
//!
//! Little-endian only. GGUF v3 permits big-endian files for big-endian
//! hardware, but they are vanishingly rare and carry no in-file flag to
//! detect them by; see gguf.zig, which rejects files whose version field
//! looks byte-swapped rather than guess.

const std = @import("std");

const Cursor = @This();

buf: []const u8,
pos: usize = 0,

pub const Error = error{
    /// A read ran past the end of the buffer.
    UnexpectedEof,
    /// A length or count field exceeds what remains, so the structure cannot
    /// fit in the file. Caught before allocating, so a corrupt count can't
    /// request gigabytes.
    LengthOutOfRange,
};

pub fn init(buf: []const u8) Cursor {
    return .{ .buf = buf };
}

pub fn remaining(self: *const Cursor) usize {
    return self.buf.len - self.pos;
}

/// Borrow `n` bytes and advance. The slice points into the underlying buffer.
pub fn take(self: *Cursor, n: usize) Error![]const u8 {
    if (n > self.remaining()) return error.UnexpectedEof;
    const out = self.buf[self.pos .. self.pos + n];
    self.pos += n;
    return out;
}

pub fn skip(self: *Cursor, n: usize) Error!void {
    if (n > self.remaining()) return error.UnexpectedEof;
    self.pos += n;
}

/// Seek to an absolute position. Permits the buffer end (an empty region),
/// but not past it.
pub fn seekTo(self: *Cursor, pos: usize) Error!void {
    if (pos > self.buf.len) return error.UnexpectedEof;
    self.pos = pos;
}

fn Int(comptime T: type) type {
    return struct {
        fn read(self: *Cursor) Error!T {
            const n = @divExact(@typeInfo(T).int.bits, 8);
            const bytes = try self.take(n);
            return std.mem.readInt(T, bytes[0..n], .little);
        }
    };
}

pub fn u8_(self: *Cursor) Error!u8 {
    return Int(u8).read(self);
}
pub fn i8_(self: *Cursor) Error!i8 {
    return Int(i8).read(self);
}
pub fn u16_(self: *Cursor) Error!u16 {
    return Int(u16).read(self);
}
pub fn i16_(self: *Cursor) Error!i16 {
    return Int(i16).read(self);
}
pub fn u32_(self: *Cursor) Error!u32 {
    return Int(u32).read(self);
}
pub fn i32_(self: *Cursor) Error!i32 {
    return Int(i32).read(self);
}
pub fn u64_(self: *Cursor) Error!u64 {
    return Int(u64).read(self);
}
pub fn i64_(self: *Cursor) Error!i64 {
    return Int(i64).read(self);
}

pub fn f32_(self: *Cursor) Error!f32 {
    return @bitCast(try self.u32_());
}
pub fn f64_(self: *Cursor) Error!f64 {
    return @bitCast(try self.u64_());
}

/// A GGUF bool is a single byte; any nonzero value is true, matching how the
/// reference reader coerces it.
pub fn bool_(self: *Cursor) Error!bool {
    return (try self.u8_()) != 0;
}

/// A GGUF string: u64 length then that many UTF-8 bytes, not NUL-terminated.
/// The returned slice borrows from the buffer.
///
/// The length is validated against the remaining buffer before the read, so a
/// corrupt 2^63 length is rejected rather than triggering a huge allocation
/// or overflow downstream.
pub fn string(self: *Cursor) Error![]const u8 {
    const len = try self.u64_();
    if (len > self.remaining()) return error.LengthOutOfRange;
    return self.take(@intCast(len));
}

// -- tests ------------------------------------------------------------------

const testing = std.testing;

test "reads little-endian integers regardless of host" {
    var c = Cursor.init(&.{ 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80 });
    try testing.expectEqual(@as(u64, 0x8000000000000001), try c.u64_());
    try testing.expectEqual(@as(usize, 0), c.remaining());
}

test "reading past the end errors instead of wrapping" {
    var c = Cursor.init(&.{ 0x01, 0x02 });
    try testing.expectError(error.UnexpectedEof, c.u32_());
    // The failed read did not advance past what it could not consume.
    try testing.expectEqual(@as(u16, 0x0201), try c.u16_());
}

test "string borrows from the buffer" {
    // len=5, "hello"
    const buf = [_]u8{ 5, 0, 0, 0, 0, 0, 0, 0 } ++ "hello".*;
    var c = Cursor.init(&buf);
    const s = try c.string();
    try testing.expectEqualStrings("hello", s);
    // Borrowed, not copied: it points inside buf.
    try testing.expect(s.ptr == buf[8..].ptr);
}

test "a length larger than the buffer is rejected before allocation" {
    const buf = [_]u8{ 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x7f } ++ "hi".*;
    var c = Cursor.init(&buf);
    try testing.expectError(error.LengthOutOfRange, c.string());
}

test "bool is one byte, nonzero is true" {
    var c = Cursor.init(&.{ 0, 1, 2 });
    try testing.expectEqual(false, try c.bool_());
    try testing.expectEqual(true, try c.bool_());
    try testing.expectEqual(true, try c.bool_());
}

test "floats round-trip their bit patterns" {
    var buf: [12]u8 = undefined;
    std.mem.writeInt(u32, buf[0..4], @bitCast(@as(f32, 3.14)), .little);
    std.mem.writeInt(u64, buf[4..12], @bitCast(@as(f64, 2.718281828)), .little);
    var c = Cursor.init(&buf);
    try testing.expectEqual(@as(f32, 3.14), try c.f32_());
    try testing.expectEqual(@as(f64, 2.718281828), try c.f64_());
}

test "seek validates bounds" {
    var c = Cursor.init(&.{ 1, 2, 3, 4 });
    try c.seekTo(4); // end is allowed
    try testing.expectEqual(@as(usize, 0), c.remaining());
    try testing.expectError(error.UnexpectedEof, c.seekTo(5));
}
