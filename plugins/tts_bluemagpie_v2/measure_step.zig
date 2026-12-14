//! One body through the plugin's own entry points (`table.load`, `table.step`, `table.encode`), as the host does: the
//! load's wall and bill, the verdict, the samples, the step's wall, the MLX peak above the loaded model, the bill the
//! scheduler would reserve and the grant it is judged against.
//!
//!     zig build measure-step -Doptimize=ReleaseFast
//!     zig-out/bin/measure-step <pack dir> <body json> [grant MiB]

const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const abi = kit.abi.media;
const plugin = @import("plugin.zig");
const request = @import("request.zig");

fn nowMs(io: std.Io) f64 {
    const t = std.Io.Clock.Timestamp.now(io, .awake);
    return @as(f64, @floatFromInt(t.raw.nanoseconds)) / 1e6;
}

fn noReport(_: ?*anyopaque, _: abi.Str, _: u32, _: u32) callconv(.c) void {}
fn neverLeft(_: ?*anyopaque) callconv(.c) bool {
    return false;
}

/// Apple M1 Max, 64 GiB: Metal's recommended working set, the number the host hands in `Machine.gpu_working_set`.
const default_grant: u64 = 62_259 << 20;

pub fn main(init: std.process.Init.Minimal) !void {
    const a = std.heap.c_allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const argv = init.args.vector;
    if (argv.len < 3) {
        std.debug.print("usage: measure-step <pack dir> <body json> [grant MiB]\n", .{});
        return error.BadArgs;
    }
    const root = std.mem.span(argv[1]);
    const body_path = std.mem.span(argv[2]);
    const grant: u64 = if (argv.len > 3)
        (std.fmt.parseInt(u64, std.mem.span(argv[3]), 10) catch return error.BadArgs) << 20
    else
        default_grant;
    const f = try std.Io.Dir.openFileAbsolute(io, body_path, .{});
    defer f.close(io);
    var buf: [1 << 20]u8 = undefined;
    var rs = f.reader(io, &buf);
    const body = rs.interface.allocRemaining(a, .limited(1 << 20)) catch return error.BadBody;
    defer a.free(body);

    var machine = abi.Machine{ .gpu_working_set = grant, .ram_total = 64 << 30 };
    var fs = plugin.FsDir{ .root = root };
    const dir = fs.packDir();
    const gpu = mlx.mlx_default_gpu_stream_new();
    var ctx = abi.LoadCtx{ .model_dir = abi.Str.of(root), .dir = &dir, .machine = &machine, .stream = .{ .ctx = gpu.ctx } };
    var verdict: abi.Verdict = .{};
    const t_load = nowMs(io);
    const e = plugin.table.load(&ctx, &verdict) orelse {
        std.debug.print("LOAD REFUSED {s}: {s}\n", .{ @tagName(verdict.code), verdict.why.slice() });
        return;
    };
    const load_ms = nowMs(io) - t_load;
    const load_bill = plugin.table.bill_load(&dir, &machine);
    defer plugin.table.unload(e);

    var base: usize = 0;
    _ = mlx.mlx_get_active_memory(&base);
    _ = mlx.mlx_clear_cache();
    _ = mlx.mlx_reset_peak_memory();

    const bill = plugin.table.bill_request(&dir, &machine, abi.Str.of(body));
    // The chunks the front end aims for: one per `max_chars` code points (`control.zig` splits where an unprotected
    // text exceeds it; a protected span makes fewer). The engine keeps its own count; this row states the aim.
    var chunks_est: u64 = 0;
    {
        var pbuf: [64 << 10]u8 = undefined;
        const parsed = request.parse(&pbuf, body, .{});
        if (parsed.case == .ok) {
            const cps = std.unicode.utf8CountCodepoints(parsed.body.text) catch 0;
            chunks_est = (cps + parsed.body.max_chars - 1) / parsed.body.max_chars;
        }
    }
    var req = abi.Request{ .body = abi.Str.of(body), .machine = &machine, .dir = &dir, .model_id = abi.Str.of("bluemagpie_tts_v2") };
    const progress = abi.Progress{ .ctx = null, .report = noReport, .boundary = neverLeft };
    const t0 = nowMs(io);
    const v = plugin.table.step(e, &req, &progress);
    const wall = nowMs(io) - t0;
    var peak: usize = 0;
    _ = mlx.mlx_get_peak_memory(&peak);
    var out: abi.Str = .{};
    var samples: usize = 0;
    if (v.isOk()) {
        _ = plugin.table.encode(e, &out);
        // a WAV's data chunk: 16 kHz mono 16-bit, so two bytes a sample past the 44-byte header
        samples = if (out.len > 44) (out.len - 44) / 2 else 0;
    }
    std.debug.print("STEP {{\"load_ms\":{d:.0},\"load_bill\":{d},\"body\":\"{s}\",\"verdict\":\"{s}\",\"why\":\"{s}\",\"samples\":{d},\"audio_s\":{d:.2},\"wall_ms\":{d:.0},\"peak_above_base\":{d},\"base\":{d},\"bill\":{d},\"grant\":{d},\"chunks_est\":{d},\"under_bill\":\"{s}\"}}\n", .{
        load_ms,                                    load_bill,
        body_path,                                  @tagName(v.code),
        v.why.slice(),                              samples,
        @as(f64, @floatFromInt(samples)) / 16000.0, wall,
        peak -| base,                               base,
        bill,                                       grant,
        chunks_est,                                 if (peak -| base <= bill) "yes" else "NO",
    });
}
