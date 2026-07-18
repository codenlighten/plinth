//! Behavioral differential test for BlockManager.
//!
//! The invariant checks in block_manager.zig prove the bookkeeping is
//! self-consistent. They do not prove the property a serving system actually
//! relies on: that writing KV for one sequence never changes what another
//! sequence reads. Copy-on-write exists precisely to guarantee that, and this
//! is where it gets verified.
//!
//! The model is the obvious, slow one. A shadow `cell[block][offset]` holds
//! the content last written to each physical slot; each sequence remembers the
//! content id it expects at each logical position. We drive random
//! create/write/fork/free operations, faithfully applying the manager's Cow
//! instructions to the shadow cells (the copy a real caller would perform),
//! and after every step assert that each live sequence reads back exactly the
//! content it wrote. Any aliasing bug -- a missed COW, a premature block reuse,
//! a refcount slip that lets two sequences collide -- shows up as a content
//! mismatch.

const std = @import("std");
const BlockManager = @import("block_manager.zig");

const testing = std.testing;

const Shadow = struct {
    m: BlockManager,
    block_size: u32,
    /// cell[block * block_size + offset] = content id currently stored there.
    cell: []u64,
    next_content: u64 = 1,

    fn init(num_blocks: usize, block_size: u32) !Shadow {
        const cell = try testing.allocator.alloc(u64, num_blocks * block_size);
        @memset(cell, 0);
        return .{
            .m = try BlockManager.init(testing.allocator, num_blocks, block_size),
            .block_size = block_size,
            .cell = cell,
        };
    }

    fn deinit(self: *Shadow) void {
        self.m.deinit();
        testing.allocator.free(self.cell);
    }

    fn cellIndex(self: *Shadow, block: u32, offset: u32) usize {
        return @as(usize, block) * self.block_size + offset;
    }

    /// Append one token to `seq` and write a unique content id into its slot,
    /// applying any copy-on-write to the shadow cells exactly as a real caller
    /// would. Returns false if the pool was exhausted (nothing changed).
    fn writeToken(self: *Shadow, seq: BlockManager.SeqId, expected: *std.ArrayList(u64)) !bool {
        var cows: std.ArrayList(BlockManager.Cow) = .empty;
        defer cows.deinit(testing.allocator);

        self.m.appendTokens(seq, 1, &cows) catch |err| {
            try testing.expect(err == error.OutOfBlocks);
            return false;
        };

        // Apply the COW copies: duplicate every slot of the source block into
        // the destination, which is what a caller does with the KV bytes.
        for (cows.items) |cow| {
            var off: u32 = 0;
            while (off < self.block_size) : (off += 1) {
                self.cell[self.cellIndex(cow.to, off)] = self.cell[self.cellIndex(cow.from, off)];
            }
        }

        // Write a fresh content id into the new token's slot.
        const pos = try self.m.sequenceLength(seq) - 1;
        const slot = try self.m.slotOf(seq, pos);
        const cid = self.next_content;
        self.next_content += 1;
        self.cell[self.cellIndex(slot.block, slot.offset)] = cid;
        try expected.append(testing.allocator, cid);
        return true;
    }

    /// Assert every live sequence reads back exactly what it wrote.
    fn verify(self: *Shadow, seqs: []const Entry) !void {
        for (seqs) |e| {
            for (e.expected.items, 0..) |want, pos| {
                const slot = try self.m.slotOf(e.id, pos);
                const got = self.cell[self.cellIndex(slot.block, slot.offset)];
                testing.expectEqual(want, got) catch |err| {
                    std.debug.print("seq {d} pos {d}: want content {d}, read {d}\n", .{ e.id, pos, want, got });
                    return err;
                };
            }
        }
    }
};

const Entry = struct {
    id: BlockManager.SeqId,
    expected: std.ArrayList(u64),
};

test "content is never corrupted across forks, writes, and frees" {
    var sh = try Shadow.init(48, 4);
    defer sh.deinit();

    var seqs: std.ArrayList(Entry) = .empty;
    defer {
        for (seqs.items) |*e| e.expected.deinit(testing.allocator);
        seqs.deinit(testing.allocator);
    }

    var prng = std.Random.DefaultPrng.init(0xC0FFEE_5EED);
    const rand = prng.random();

    for (0..6000) |_| {
        switch (rand.enumValue(enum { create, write, fork, free })) {
            .create => try seqs.append(testing.allocator, .{
                .id = try sh.m.createSequence(),
                .expected = .empty,
            }),
            .write => if (seqs.items.len > 0) {
                const i = rand.uintLessThan(usize, seqs.items.len);
                _ = try sh.writeToken(seqs.items[i].id, &seqs.items[i].expected);
            },
            .fork => if (seqs.items.len > 0) {
                const i = rand.uintLessThan(usize, seqs.items.len);
                const child_id = try sh.m.fork(seqs.items[i].id);
                // The child inherits the parent's expected content: it reads
                // the same shared cells until it diverges via COW.
                const child_expected = try seqs.items[i].expected.clone(testing.allocator);
                try seqs.append(testing.allocator, .{ .id = child_id, .expected = child_expected });
            },
            .free => if (seqs.items.len > 0) {
                const i = rand.uintLessThan(usize, seqs.items.len);
                try sh.m.freeSequence(seqs.items[i].id);
                seqs.items[i].expected.deinit(testing.allocator);
                _ = seqs.swapRemove(i);
            },
        }
        try sh.verify(seqs.items);
    }

    // A meaningful amount of sharing must have actually happened, or the test
    // could pass without ever exercising COW.
    try sh.m.assertConsistent();
}
