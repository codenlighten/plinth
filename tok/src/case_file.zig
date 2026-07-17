//! Parser for the oracle case files under test/.
//!
//! Both files share a format: `<input-hex> TAB <comma-separated numbers>`,
//! with `#` comment lines. Hex sidesteps escaping entirely -- cases include
//! raw control bytes, and any text encoding would need its own escaping rules
//! (and its own bugs) on both the Python and Zig sides.
//!
//! The numbers mean word byte-lengths in pretok_cases.txt and token ids in
//! encode_cases.txt.

const std = @import("std");

pub const Case = struct {
    /// Decoded input. Borrows from the parser; valid until the next `next()`.
    text: []const u8,
    nums: []const u64,
};

pub const Error = error{MalformedCase} || std.mem.Allocator.Error;

pub const Parser = struct {
    lines: std.mem.SplitIterator(u8, .scalar),
    allocator: std.mem.Allocator,
    text_buf: std.ArrayList(u8) = .empty,
    num_buf: std.ArrayList(u64) = .empty,

    pub fn init(allocator: std.mem.Allocator, contents: []const u8) Parser {
        return .{
            .lines = std.mem.splitScalar(u8, contents, '\n'),
            .allocator = allocator,
        };
    }

    pub fn deinit(self: *Parser) void {
        self.text_buf.deinit(self.allocator);
        self.num_buf.deinit(self.allocator);
    }

    pub fn next(self: *Parser) Error!?Case {
        while (self.lines.next()) |line| {
            if (line.len == 0 or line[0] == '#') continue;

            const tab = std.mem.indexOfScalar(u8, line, '\t') orelse return error.MalformedCase;
            const hex = line[0..tab];
            const nums = line[tab + 1 ..];

            if (hex.len % 2 != 0) return error.MalformedCase;
            self.text_buf.clearRetainingCapacity();
            try self.text_buf.resize(self.allocator, hex.len / 2);
            _ = std.fmt.hexToBytes(self.text_buf.items, hex) catch return error.MalformedCase;

            self.num_buf.clearRetainingCapacity();
            if (nums.len > 0) {
                var it = std.mem.splitScalar(u8, nums, ',');
                while (it.next()) |n| {
                    const parsed = std.fmt.parseInt(u64, n, 10) catch return error.MalformedCase;
                    try self.num_buf.append(self.allocator, parsed);
                }
            }

            return .{ .text = self.text_buf.items, .nums = self.num_buf.items };
        }
        return null;
    }
};

test "parses a case" {
    var p = Parser.init(std.testing.allocator, "# note\n68690a\t1,2,3\n");
    defer p.deinit();

    const c = (try p.next()).?;
    try std.testing.expectEqualStrings("hi\n", c.text);
    try std.testing.expectEqualSlices(u64, &.{ 1, 2, 3 }, c.nums);
    try std.testing.expectEqual(@as(?Case, null), try p.next());
}

test "parses an empty case" {
    // The empty-input case is a bare tab: no hex, no numbers.
    var p = Parser.init(std.testing.allocator, "\t\n");
    defer p.deinit();

    const c = (try p.next()).?;
    try std.testing.expectEqualStrings("", c.text);
    try std.testing.expectEqual(@as(usize, 0), c.nums.len);
}

test "rejects malformed lines" {
    for ([_][]const u8{ "no-tab-here\n", "abc\t1\n", "6869\tx\n" }) |bad| {
        var p = Parser.init(std.testing.allocator, bad);
        defer p.deinit();
        try std.testing.expectError(error.MalformedCase, p.next());
    }
}
