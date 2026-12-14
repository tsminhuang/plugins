//! The load measurement for the bill: one process loads the named weight files of a pack, touches every tensor, and
//! prints the wall time, the peak resident set and the tensor count. One process per module, so `maxrss` is that
//! load's own peak.
//!
//!     zig build measure-load -- <pack dir> <file> [<file> ...]
//!
//! `maxrss` is `getrusage(RUSAGE_SELF).ru_maxrss`, bytes on Darwin: it bounds the whole process, allocator and the
//! MLX runtime included, so it is an upper bound for the file's bill term, not the tensor payload.

const std = @import("std");
const kit = @import("mlx_serve");
const ops = @import("ops.zig");

pub fn main(init: std.process.Init.Minimal) !void {
    const a = std.heap.c_allocator;
    const argv = init.args.vector;
    if (argv.len < 3) {
        std.debug.print("usage: measure-load <pack dir> <file> [<file> ...]\n", .{});
        return error.BadArgs;
    }
    const dir = std.mem.span(argv[1]);
    const first = std.mem.span(argv[2]);

    const io = std.Io.Threaded.global_single_threaded.io();
    const t0 = std.Io.Clock.Timestamp.now(io, .awake);
    var map = try ops.loadFile(a, dir, first);
    defer map.deinit();
    for (argv[3..]) |arg| {
        var w = try ops.loadFile(a, dir, std.mem.span(arg));
        defer w.deinit();
        while (w.map.count() != 0) {
            var it = w.map.iterator();
            const e = it.next().?;
            const key = e.key_ptr.*;
            const arr = w.map.fetchRemove(key).?.value;
            if (map.map.contains(key)) return error.DuplicateTensor;
            try map.map.put(key, arr);
        }
    }
    try ops.touch(&map);
    const t1 = std.Io.Clock.Timestamp.now(io, .awake);
    const rss = std.posix.getrusage(std.posix.rusage.SELF).maxrss;

    var values: usize = 0;
    var it = map.map.iterator();
    while (it.next()) |e| values += @intCast(kit.mlx.mlx_array_size(e.value_ptr.*));
    std.debug.print(
        "{{\"files\":{s},\"tensors\":{d},\"values\":{d},\"load_ms\":{d:.3},\"peak_rss_bytes\":{d}}}\n",
        .{ first, map.map.count(), values, @as(f64, @floatFromInt(t0.durationTo(t1).raw.nanoseconds)) / 1e6, rss },
    );
}
