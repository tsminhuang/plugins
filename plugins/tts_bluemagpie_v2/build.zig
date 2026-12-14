//! Builds this plugin with the mlx-serve plugin kit: `zig build` writes zig-out/lib/libtts_bluemagpie_v2.dylib,
//! `zig build test` runs its MLX-free tests with no model; `zig build live-test-bin` writes zig-out/bin/live-test,
//! the tests that need the device and a fixture (each skips unless its env var is set); `mlx-serve plugin check`
//! runs the conformance suite on the dylib. The live tests are rooted at live_tests.zig, which imports the files
//! whose live tests run.

const std = @import("std");

pub fn build(b: *std.Build) void {
    const lib = @import("mlx_serve_kit").plugin(b, .{ .name = "tts_bluemagpie_v2" });
    const root = lib.root_module.import_table.get("plugin").?;

    const mlx_free = b.step("mlx-free-test", "The kit's MLX-free tests plus the plugin root's own");
    mlx_free.dependOn(&b.top_level_steps.get("test").?.step);

    const live_imports: []const std.Build.Module.Import = &.{
        .{ .name = "mlx_serve", .module = root.import_table.get("mlx_serve").? },
        .{ .name = "mlx_c", .module = root.import_table.get("mlx_c").? },
    };
    const live_root = b.createModule(.{
        .root_source_file = b.path("live_tests.zig"),
        .target = root.resolved_target.?,
        .optimize = root.optimize,
        .link_libc = true,
        .imports = live_imports,
    });
    const live = b.addTest(.{ .name = "live-test", .root_module = live_root, .filters = &live_filters });
    const frameworks = b.option([]const u8, "mlx-frameworks", "The folder holding libmlxc.dylib and libmlx.dylib") orelse
        "/Applications/MLX-Serve.app/Contents/Frameworks";
    live_root.addLibraryPath(.{ .cwd_relative = frameworks });
    live_root.linkSystemLibrary("mlxc", .{});
    live_root.addRPath(.{ .cwd_relative = frameworks });
    for ([_][]const u8{ "Metal", "Foundation", "QuartzCore", "Accelerate", "IOKit" }) |fw| live_root.linkFramework(fw, .{});
    const run_live = b.addRunArtifact(live);
    run_live.has_side_effects = true;
    run_live.setCwd(b.path("."));
    b.step("live-test", "The tests that need the device or a pack (skipped unless their env vars are set)")
        .dependOn(&run_live.step);
    const bin = b.step("live-test-bin", "Only build the live tests, to zig-out/bin/live-test");
    bin.dependOn(&b.addInstallArtifact(live, .{ .dest_dir = .{ .override = .{ .custom = "bin" } } }).step);

    // `zig build measure-load -- <pack> <file>...`: the load time and peak RSS each module's file costs (bill terms).
    const measure_root = b.createModule(.{
        .root_source_file = b.path("measure_load.zig"),
        .target = root.resolved_target.?,
        .optimize = root.optimize,
        .link_libc = true,
        .imports = live_imports,
    });
    const measure = b.addExecutable(.{ .name = "measure-load", .root_module = measure_root });
    measure_root.addLibraryPath(.{ .cwd_relative = frameworks });
    measure_root.linkSystemLibrary("mlxc", .{});
    measure_root.addRPath(.{ .cwd_relative = frameworks });
    for ([_][]const u8{ "Metal", "Foundation", "QuartzCore", "Accelerate", "IOKit" }) |fw| measure_root.linkFramework(fw, .{});
    b.step("measure-load", "Build zig-out/bin/measure-load, the per-file load time and peak RSS")
        .dependOn(&b.addInstallArtifact(measure, .{ .dest_dir = .{ .override = .{ .custom = "bin" } } }).step);

    // `zig build measure-render -- <pack> <length>`: one request's wall time, stages, peaks and bill.
    const render_root = b.createModule(.{
        .root_source_file = b.path("measure_render.zig"),
        .target = root.resolved_target.?,
        .optimize = root.optimize,
        .link_libc = true,
        .imports = live_imports,
    });
    const render_measure = b.addExecutable(.{ .name = "measure-render", .root_module = render_root });
    render_root.addLibraryPath(.{ .cwd_relative = frameworks });
    render_root.linkSystemLibrary("mlxc", .{});
    render_root.addRPath(.{ .cwd_relative = frameworks });
    for ([_][]const u8{ "Metal", "Foundation", "QuartzCore", "Accelerate", "IOKit" }) |fw| render_root.linkFramework(fw, .{});
    b.step("measure-render", "Build zig-out/bin/measure-render, one request's wall time, stages, peaks and bill")
        .dependOn(&b.addInstallArtifact(render_measure, .{ .dest_dir = .{ .override = .{ .custom = "bin" } } }).step);

    // `zig build measure-request -- <pack> <units> [duration s]`: one chunk's peak against its audio length.
    const req_root = b.createModule(.{
        .root_source_file = b.path("measure_request.zig"),
        .target = root.resolved_target.?,
        .optimize = root.optimize,
        .link_libc = true,
        .imports = live_imports,
    });
    const req_measure = b.addExecutable(.{ .name = "measure-request", .root_module = req_root });
    req_root.addLibraryPath(.{ .cwd_relative = frameworks });
    req_root.linkSystemLibrary("mlxc", .{});
    req_root.addRPath(.{ .cwd_relative = frameworks });
    for ([_][]const u8{ "Metal", "Foundation", "QuartzCore", "Accelerate", "IOKit" }) |fw| req_root.linkFramework(fw, .{});
    // `zig build measure-step -- <pack> <body json> [grant MiB]`: the plugin's load/step/encode on one body.
    const step_root = b.createModule(.{
        .root_source_file = b.path("measure_step.zig"),
        .target = root.resolved_target.?,
        .optimize = root.optimize,
        .link_libc = true,
        .imports = live_imports,
    });
    const step_measure = b.addExecutable(.{ .name = "measure-step", .root_module = step_root });
    step_root.addLibraryPath(.{ .cwd_relative = frameworks });
    step_root.linkSystemLibrary("mlxc", .{});
    step_root.addRPath(.{ .cwd_relative = frameworks });
    for ([_][]const u8{ "Metal", "Foundation", "QuartzCore", "Accelerate", "IOKit" }) |fw| step_root.linkFramework(fw, .{});
    b.step("measure-step", "Build zig-out/bin/measure-step, the plugin's load/step/encode on one body")
        .dependOn(&b.addInstallArtifact(step_measure, .{ .dest_dir = .{ .override = .{ .custom = "bin" } } }).step);

    b.step("measure-request", "Build zig-out/bin/measure-request, one chunk's peak against its audio length")
        .dependOn(&b.addInstallArtifact(req_measure, .{ .dest_dir = .{ .override = .{ .custom = "bin" } } }).step);
}

const live_filters = [_][]const u8{"tts_bluemagpie_v2 "};
