//! The root of the live tests: importing a file here runs its `test "tts_bluemagpie_v2 <module>: ..."` blocks
//! in zig-out/bin/live-test. MLX-free tests stay in the files themselves and run with `zig build test`.

comptime {
    _ = @import("../plugin.zig");
}
