//! The root of the tests on the device: importing a file here runs its `test "tts_bluemagpie_v2 <module>: ..."`
//! blocks in zig-out/bin/live-test, each one reading the fixture its `BLUEMAGPIE_V2_<MODULE>_FIXTURE` names.
//! MLX-free tests live in files that do not reach MLX (the reader in `fixture.zig`, `request.zig`, the plans in
//! `*_plan.zig`) and run with `zig build test`; this binary runs those too.

comptime {
    _ = @import("ops.zig");
    _ = @import("decode.zig");
    _ = @import("score.zig");
    _ = @import("voice.zig");
    _ = @import("barbet.zig");
    _ = @import("flow.zig");
    _ = @import("timing.zig");
    _ = @import("watermark.zig");
    _ = @import("heads.zig");
    _ = @import("campplus.zig");
    _ = @import("engine.zig");
    _ = @import("plugin.zig");
    _ = @import("frontend.zig");
}
