//! An OpenFst vector FST, read from the file the reference hands to `pynini.Fst.read` (`mfa_frontend.py:160-164`):
//! the model's own `g2p/mandarin_taiwan_mfa/model.fst`, copied unchanged from the bundle. The reader mirrors
//! OpenFst 1.8.4's `FstHeader` and `VectorFst::WriteBody` (`fst/fst.h`, `fst/vector-fst.h`): the magic
//! `0x7EB2FDD6`, `vector`/`standard`, the tropical `float32` weights, the embedded input and output symbol
//! tables (`WriteSymbols`), then each state's final weight (`float32`), arc count (`int64`) and arcs of
//! `(ilabel, olabel, weight, nextstate)`.
//!
//! The decode follows `mfa_lite.PhonetisaurusRewriter` and `pynini.lib.rewrite` (`renderer-v5/mfa_lite/__init__.py:273-298`
//! for the input FST, `rewrite_lattice` for the composition): the input accepter has one arc per one- or
//! two-grapheme substring present in the symbol table, composed with the rule; the two shortest distinct output
//! strings are the rewrite. The composition is walked as (input position, rule state) pairs with the rule's
//! epsilon arcs, `frontend.py`-style: this module enumerates that lattice in weight order (A* over exact
//! distances to the final states) and keeps the two best distinct phone strings.
//!
//! Only the strings and the weights are the reference's. Where two distinct strings carry the same weight the
//! reference's order is OpenFst's own state-discovery order, which this module does not reproduce; ties are
//! ordered by the phone-label sequence here (the caller's documented rule: lexicographic on the output labels),
//! so the *set* of strings at each weight is the reference's, the order inside a tie is deterministic and stable.

const std = @import("std");

pub const Error = error{ OutOfMemory, BadFst };

pub const Arc = struct { ilabel: u32, olabel: u32, weight: f32, next: u32 };

pub const State = struct { final: f32, arc_start: u32 };

pub const SymbolTable = struct {
    symbols: []const []const u8,
    lookups: std.StringHashMapUnmanaged(u32) = .empty,

    pub fn find(self: *const SymbolTable, name: []const u8) ?u32 {
        return self.lookups.get(name);
    }

    pub fn symbol(self: *const SymbolTable, label: u32) ?[]const u8 {
        if (label >= self.symbols.len) return null;
        const s = self.symbols[label];
        return if (s.len == 0) null else s;
    }
};

pub const Fst = struct {
    gpa: std.mem.Allocator,
    start: u32,
    states: []State,
    arcs: []Arc,
    input: SymbolTable,
    output: SymbolTable,

    pub fn load(a: std.mem.Allocator, path: []const u8) Error!Fst {
        const io = std.Io.Threaded.global_single_threaded.io();
        const body = std.Io.Dir.cwd().readFileAlloc(
            io,
            path,
            a,
            .limited(1 << 27),
        ) catch |e| switch (e) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return error.BadFst,
        };
        defer a.free(body);
        var f = try parse(a, body);
        errdefer f.deinit();
        return f;
    }

    pub fn deinit(self: *Fst) void {
        const a = self.gpa;
        for (self.input.symbols) |s| a.free(s);
        for (self.output.symbols) |s| a.free(s);
        a.free(self.input.symbols);
        a.free(self.output.symbols);
        self.input.lookups.deinit(a);
        self.output.lookups.deinit(a);
        a.free(self.states);
        a.free(self.arcs);
        self.* = undefined;
    }

    /// The bytes this FST keeps: two `State`s per state (final and arc start), one `Arc` per arc, and the
    /// symbol strings the tables own.
    pub fn bytes(self: *const Fst) u64 {
        var n: u64 = @as(u64, self.states.len) * @sizeOf(State) + @as(u64, self.arcs.len) * @sizeOf(Arc);
        for (self.input.symbols) |s| n += s.len;
        for (self.output.symbols) |s| n += s.len;
        n += @as(u64, self.input.symbols.len + self.output.symbols.len) * @sizeOf([]const u8);
        return n;
    }

    /// The rule's outgoing arcs, in file order (`VectorFst` stores them in the order `AddArc` saw them; the
    /// reference's `paths()` walks that order).
    pub fn stateArcs(self: *const Fst, s: u32) []const Arc {
        const st = self.states[s];
        const end = if (s + 1 < self.states.len) self.states[s + 1].arc_start else @as(u32, @intCast(self.arcs.len));
        return self.arcs[st.arc_start..end];
    }
};

const Reader = struct {
    b: []const u8,
    i: usize = 0,

    fn take(self: *Reader, n: usize) Error![]const u8 {
        if (n > self.b.len -| self.i) return error.BadFst;
        const s = self.b[self.i..][0..n];
        self.i += n;
        return s;
    }
    fn u32v(self: *Reader) Error!u32 {
        return std.mem.readInt(u32, (try self.take(4))[0..4], .little);
    }
    fn i32v(self: *Reader) Error!i32 {
        return @bitCast(try self.u32v());
    }
    fn u64v(self: *Reader) Error!u64 {
        return std.mem.readInt(u64, (try self.take(8))[0..8], .little);
    }
    fn i64v(self: *Reader) Error!i64 {
        return @bitCast(try self.u64v());
    }
    fn f32v(self: *Reader) Error!f32 {
        return @bitCast(try self.u32v());
    }
    fn string(self: *Reader) Error![]const u8 {
        const n = try self.u32v();
        if (n > 1 << 24) return error.BadFst;
        return self.take(n);
    }
};

const fst_magic: u32 = 0x7EB2FDD6;
const symtab_magic: u32 = 0x7EB2FB74;

fn parse(a: std.mem.Allocator, body: []const u8) Error!Fst {
    var r = Reader{ .b = body };
    if (try r.u32v() != fst_magic) return error.BadFst;
    const fsttype = try r.string();
    const arctype = try r.string();
    if (!std.mem.eql(u8, fsttype, "vector") or !std.mem.eql(u8, arctype, "standard")) return error.BadFst;
    _ = try r.i32v(); // version
    _ = try r.u32v(); // flags
    _ = try r.u64v(); // properties
    const start = try r.i64v();
    const nstates = try r.i64v();
    _ = try r.i64v(); // numarcs, informational; the state records carry the truth
    if (start < 0 or nstates <= 0 or nstates > 1 << 24) return error.BadFst;

    var input = try readSymbols(a, &r);
    errdefer {
        for (input.symbols) |s| a.free(s);
        a.free(input.symbols);
        input.lookups.deinit(a);
    }
    var output = try readSymbols(a, &r);
    errdefer {
        for (output.symbols) |s| a.free(s);
        a.free(output.symbols);
        output.lookups.deinit(a);
    }

    const n: usize = @intCast(nstates);
    const states = a.alloc(State, n) catch return error.OutOfMemory;
    errdefer a.free(states);
    var arcs: std.ArrayList(Arc) = .empty;
    errdefer arcs.deinit(a);
    var s: usize = 0;
    while (s < n) : (s += 1) {
        const final = try r.f32v();
        const narcs = try r.i64v();
        if (narcs < 0 or narcs > 1 << 24) return error.BadFst;
        const arc_start: u32 = @intCast(arcs.items.len);
        states[s] = .{ .final = final, .arc_start = arc_start };
        var k: i64 = 0;
        while (k < narcs) : (k += 1) {
            const ilabel = try r.i32v();
            const olabel = try r.i32v();
            const weight = try r.f32v();
            const next = try r.i32v();
            if (ilabel < 0 or olabel < 0 or next < 0 or next >= nstates) return error.BadFst;
            if (ilabel > 0 and ilabel >= input.symbols.len) return error.BadFst;
            if (olabel > 0 and olabel >= output.symbols.len) return error.BadFst;
            arcs.append(a, .{ .ilabel = @intCast(ilabel), .olabel = @intCast(olabel), .weight = weight, .next = @intCast(next) }) catch return error.OutOfMemory;
        }
    }
    if (r.i != body.len) return error.BadFst;
    return .{
        .gpa = a,
        .start = @intCast(start),
        .states = states,
        .arcs = arcs.toOwnedSlice(a) catch return error.OutOfMemory,
        .input = input,
        .output = output,
    };
}

fn readSymbols(a: std.mem.Allocator, r: *Reader) Error!SymbolTable {
    if (try r.u32v() != symtab_magic) return error.BadFst;
    _ = try r.string(); // the table's name
    _ = try r.i64v(); // available_key
    const count = try r.i64v();
    if (count < 0 or count > 1 << 20) return error.BadFst;
    var max_label: i64 = -1;
    // First pass: labels bound the index array; keep the entries in a temporary list.
    const Entry = struct { label: u32, symbol: []const u8 };
    var entries: std.ArrayList(Entry) = .empty;
    defer entries.deinit(a);
    var k: i64 = 0;
    while (k < count) : (k += 1) {
        const symbol = try r.string();
        const label = try r.i64v();
        if (label < 0 or label > 1 << 24) return error.BadFst;
        if (label > max_label) max_label = label;
        entries.append(a, .{ .label = @intCast(label), .symbol = symbol }) catch return error.OutOfMemory;
    }
    const n: usize = @intCast(max_label + 1);
    const symbols = a.alloc([]const u8, n) catch return error.OutOfMemory;
    errdefer a.free(symbols);
    for (symbols) |*s| s.* = &.{};
    var lookups: std.StringHashMapUnmanaged(u32) = .empty;
    errdefer lookups.deinit(a);
    for (entries.items) |e| {
        if (symbols[e.label].len != 0) return error.BadFst;
        const owned = a.dupe(u8, e.symbol) catch return error.OutOfMemory;
        symbols[e.label] = owned;
        lookups.put(a, owned, e.label) catch {
            a.free(owned);
            return error.OutOfMemory;
        };
    }
    return .{ .symbols = symbols, .lookups = lookups };
}

const testing = std.testing;

test "tts_bluemagpie_v2 fst: a foreign magic or a truncated body is a named error" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "model.fst", .data = "G2Z1" });
    const io = std.Io.Threaded.global_single_threaded.io();
    _ = io;
    var buf: [64]u8 = undefined;
    const path = try std.fmt.bufPrint(&buf, "/tmp/{s}/model.fst", .{tmp.sub_path});
    try testing.expectError(error.BadFst, Fst.load(testing.allocator, path));
}

// ── the decode ──

/// One rewritten string: the phones are the output table's symbols, `score` the path weight (`f32`, as OpenFst's
/// tropical semiring carries it). The slice and the strings belong to the caller's arena.
pub const Pron = struct { phones: []const []const u8, score: f32 };

const WordArc = struct { label: u32, to: u32 };

const debugFound = false;
const max_found = 512;
const max_pool = 1 << 20;
const max_pops = 1 << 22;

const Found = struct {
    weight: f32,
    labels: []u32,
};

const PoolNode = struct { label: u32, parent: u32 };

const HeapEntry = struct {
    f: f32,
    g: f32,
    seq: u64,
    node: u32,
    state: u32,
};

fn heapLess(x: HeapEntry, y: HeapEntry) bool {
    if (x.f != y.f) return x.f < y.f;
    return x.seq < y.seq;
}

const Heap = struct {
    items: std.ArrayList(HeapEntry) = .empty,

    fn push(self: *Heap, a: std.mem.Allocator, e: HeapEntry) !void {
        try self.items.append(a, e);
        var i = self.items.items.len - 1;
        while (i > 0) {
            const p = (i - 1) / 2;
            if (!heapLess(self.items.items[i], self.items.items[p])) break;
            std.mem.swap(HeapEntry, &self.items.items[i], &self.items.items[p]);
            i = p;
        }
    }

    fn pop(self: *Heap) ?HeapEntry {
        const n = self.items.items.len;
        if (n == 0) return null;
        const top = self.items.items[0];
        self.items.items[0] = self.items.items[n - 1];
        self.items.items.len = n - 1;
        var i: usize = 0;
        while (true) {
            const l = 2 * i + 1;
            const r = l + 1;
            var m = i;
            if (l < self.items.items.len and heapLess(self.items.items[l], self.items.items[m])) m = l;
            if (r < self.items.items.len and heapLess(self.items.items[r], self.items.items[m])) m = r;
            if (m == i) break;
            std.mem.swap(HeapEntry, &self.items.items[i], &self.items.items[m]);
            i = m;
        }
        return top;
    }
};

/// `create_word_fst` (`renderer-v5/mfa_lite/__init__.py:266-296`): one arc per one- or two-grapheme substring the
/// input table names, from position `i` to `i + j`; graphemes outside the caller's set were already dropped by
/// `generated` before the rewrite. `arcs[i]` is the list from position `i`.
fn wordArcs(a: std.mem.Allocator, f: *const Fst, graphemes: []const u8) ![][]WordArc {
    const cps = try a.alloc(u21, glen: {
        var n: usize = 0;
        var it = (std.unicode.Utf8View.init(graphemes) catch return error.BadFst).iterator();
        while (it.nextCodepoint()) |_| n += 1;
        break :glen n;
    });
    var n: usize = 0;
    var it = (std.unicode.Utf8View.init(graphemes) catch return error.BadFst).iterator();
    while (it.nextCodepoint()) |cp| {
        cps[n] = cp;
        n += 1;
    }
    const L = n;
    const table = try a.alloc([]WordArc, L + 1);
    for (table) |*t| t.* = &.{};
    var buf: [8]u8 = undefined;
    var sub: [2]u21 = undefined;
    var i: usize = 0;
    while (i < L) : (i += 1) {
        var list: std.ArrayList(WordArc) = .empty;
        var j: usize = 1;
        while (j <= 2) : (j += 1) {
            if (i + j > L) break;
            var k: usize = 0;
            var text: std.ArrayList(u8) = .empty;
            defer text.deinit(a);
            while (k < j) : (k += 1) {
                sub[k] = cps[i + k];
                if (k > 0) text.append(a, '|') catch return error.OutOfMemory;
                const len = std.unicode.utf8Encode(sub[k], &buf) catch return error.BadFst;
                text.appendSlice(a, buf[0..len]) catch return error.OutOfMemory;
            }
            if (f.input.find(text.items)) |label| list.append(a, .{ .label = label, .to = @intCast(i + j) }) catch return error.OutOfMemory;
        }
        table[i] = list.toOwnedSlice(a) catch return error.OutOfMemory;
    }
    return table;
}

fn lessLabels(x: []const u32, y: []const u32) bool {
    const n = @min(x.len, y.len);
    var i: usize = 0;
    while (i < n) : (i += 1) {
        if (x[i] != y[i]) return x[i] < y[i];
    }
    return x.len < y.len;
}

/// `rewrite_lattice(string, rule)` projected on its output, then `shortestpath(unique=True, nshortest=2)`:
/// up to two distinct phone strings, best first. Equal weights are ordered by the label sequence, never by an
/// allocator address or a hash iteration (`g2p_zh.zig`'s header states the rule). An empty result is the
/// reference's `G2P_no_pronunciation`; the caller raises that.
pub fn rewrite(f: *const Fst, a: std.mem.Allocator, graphemes: []const u8, out: *std.ArrayList(Pron)) Error!void {
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    const ar = arena_state.allocator();

    const warcs = wordArcs(ar, f, graphemes) catch return error.OutOfMemory;
    const L: u32 = @intCast(warcs.len - 1);
    if (L == 0) return;

    // Discover the reachable (position, rule state) pairs, then build the reverse edges for exact distances.
    var ids: std.AutoHashMapUnmanaged(u64, u32) = .empty;
    var pos_list: std.ArrayList(u32) = .empty;
    var rule_list: std.ArrayList(u32) = .empty;
    try discover(ar, f, warcs, L, &ids, &pos_list, &rule_list);

    const n: u32 = @intCast(pos_list.items.len);
    const dist = ar.alloc(f32, n) catch return error.OutOfMemory;
    for (dist) |*d| d.* = std.math.inf(f32);

    // Reverse CSR over the discovered states: `rev_off[to]` is the range of edges arriving at `to`.
    const rev_off = ar.alloc(u32, n + 1) catch return error.OutOfMemory;
    for (rev_off) |*x| x.* = 0;
    {
        var st: u32 = 0;
        while (st < n) : (st += 1) {
            var it2 = Successors{ .f = f, .warcs = warcs, .pos = pos_list.items[st], .rule = rule_list.items[st] };
            while (it2.next()) |e| {
                const to = ids.get(key(e.pos, e.rule)) orelse continue;
                rev_off[to] += 1;
            }
        }
    }
    var total: u32 = 0;
    {
        var st: u32 = 0;
        while (st < n) : (st += 1) {
            const c = rev_off[st];
            rev_off[st] = total;
            total += c;
        }
        rev_off[n] = total;
    }
    const rev_to = ar.alloc(u32, total) catch return error.OutOfMemory;
    const rev_w = ar.alloc(f32, total) catch return error.OutOfMemory;
    {
        const fill = ar.alloc(u32, n) catch return error.OutOfMemory;
        @memcpy(fill, rev_off[0..n]);
        var st: u32 = 0;
        while (st < n) : (st += 1) {
            var it2 = Successors{ .f = f, .warcs = warcs, .pos = pos_list.items[st], .rule = rule_list.items[st] };
            while (it2.next()) |e| {
                const to = ids.get(key(e.pos, e.rule)) orelse continue;
                const at = fill[to];
                rev_to[at] = st;
                rev_w[at] = e.weight;
                fill[to] += 1;
            }
        }
    }

    // Dijkstra from the final pairs backwards.
    var heap = Heap{};
    defer heap.items.deinit(ar);
    var seq: u64 = 0;
    var s: u32 = 0;
    while (s < n) : (s += 1) {
        if (pos_list.items[s] == L) {
            const fin = f.states[rule_list.items[s]].final;
            if (fin != std.math.inf(f32) and fin < dist[s]) {
                dist[s] = fin;
                heap.push(ar, .{ .f = fin, .g = 0, .seq = seq, .node = 0, .state = s }) catch return error.OutOfMemory;
                seq += 1;
            }
        }
    }
    while (heap.pop()) |e| {
        if (e.f > dist[e.state]) continue;
        var k: u32 = rev_off[e.state];
        while (k < rev_off[e.state + 1]) : (k += 1) {
            const from = rev_to[k];
            const nd = e.f + rev_w[k];
            if (nd < dist[from]) {
                dist[from] = nd;
                heap.push(ar, .{ .f = nd, .g = 0, .seq = seq, .node = 0, .state = from }) catch return error.OutOfMemory;
                seq += 1;
            }
        }
    }

    const start_state = ids.get(key(0, f.start)) orelse return;
    if (dist[start_state] == std.math.inf(f32)) return;

    // A* over partial paths; a path is complete at (L, final). Stop once two distinct strings are known and the
    // next frontier is strictly worse than the second one.
    var pool: std.ArrayList(PoolNode) = .empty;
    defer pool.deinit(ar);
    pool.append(ar, .{ .label = 0, .parent = 0 }) catch return error.OutOfMemory;
    var found: std.ArrayList(Found) = .empty;
    defer found.deinit(ar);
    var pops: u64 = 0;
    var best2: f32 = std.math.inf(f32);
    var have_two = false;

    heap.push(ar, .{ .f = dist[start_state], .g = 0, .seq = seq, .node = 0, .state = start_state }) catch return error.OutOfMemory;
    seq += 1;

    while (heap.pop()) |e| {
        pops += 1;
        if (pops > max_pops) break;
        if (have_two and e.f > best2) break;
        const pos = pos_list.items[e.state];
        const rule = rule_list.items[e.state];
        if (pos == L) {
            const fin = f.states[rule].final;
            if (fin != std.math.inf(f32)) {
                const raw = e.g + fin;
                if (try record(ar, &found, e.node, pool.items, raw)) {
                    if (found.items.len >= 2) {
                        sortFound(found.items);
                        if (distinctCount(found.items) >= 2) {
                            best2 = secondWeight(found.items);
                            have_two = true;
                        }
                    }
                }
            }
        }
        if (found.items.len >= max_found) break;
        var it2 = Successors{ .f = f, .warcs = warcs, .pos = pos, .rule = rule };
        while (it2.next()) |succ| {
            const to = ids.get(key(succ.pos, succ.rule)) orelse continue;
            if (dist[to] == std.math.inf(f32)) continue;
            const g = e.g + succ.weight;
            var node = e.node;
            if (succ.olabel != 0) {
                if (pool.items.len >= max_pool) break;
                node = @intCast(pool.items.len);
                pool.append(ar, .{ .label = succ.olabel, .parent = e.node }) catch return error.OutOfMemory;
            }
            heap.push(ar, .{ .f = g + dist[to], .g = g, .seq = seq, .node = node, .state = to }) catch return error.OutOfMemory;
            seq += 1;
        }
    }

    sortFound(found.items);
    if (debugFound) {
        std.debug.print("found {d}\n", .{found.items.len});
        for (found.items) |x| {
            std.debug.print("  {d:.6}", .{x.weight});
            for (x.labels) |l| std.debug.print(" {s}", .{f.output.symbol(l) orelse "?"});
            std.debug.print("\n", .{});
        }
    }
    var emitted: usize = 0;
    var i: usize = 0;
    while (i < found.items.len and emitted < 2) : (i += 1) {
        const str = found.items[i].labels;
        var dup = false;
        var j: usize = 0;
        while (j < i) : (j += 1) {
            if (std.mem.eql(u32, found.items[j].labels, str)) {
                dup = true;
                break;
            }
        }
        if (dup) continue;
        const phones = ar.alloc([]const u8, str.len) catch return error.OutOfMemory;
        for (str, 0..) |label, k| {
            const sym = f.output.symbol(label) orelse continue;
            phones[k] = sym;
        }
        const stable = a.alloc([]const u8, str.len) catch return error.OutOfMemory;
        @memcpy(stable, phones);
        out.append(a, .{ .phones = stable, .score = found.items[i].weight }) catch {
            a.free(stable);
            return error.OutOfMemory;
        };
        emitted += 1;
    }
}

fn key(pos: u32, rule: u32) u64 {
    return (@as(u64, pos) << 32) | rule;
}

const Successor = struct { pos: u32, rule: u32, olabel: u32, weight: f32 };

const Successors = struct {
    f: *const Fst,
    warcs: []const []const WordArc,
    pos: u32,
    rule: u32,
    arc_i: usize = 0,
    word_i: usize = 0,

    fn next(self: *Successors) ?Successor {
        const arcs = self.f.stateArcs(self.rule);
        while (self.arc_i < arcs.len) {
            const arc = arcs[self.arc_i];
            if (arc.ilabel == 0) {
                self.arc_i += 1;
                self.word_i = 0;
                return .{ .pos = self.pos, .rule = arc.next, .olabel = arc.olabel, .weight = arc.weight };
            }
            const wa = self.warcs[self.pos];
            while (self.word_i < wa.len) {
                const w = wa[self.word_i];
                self.word_i += 1;
                if (w.label == arc.ilabel) return .{ .pos = w.to, .rule = arc.next, .olabel = arc.olabel, .weight = arc.weight };
            }
            self.arc_i += 1;
            self.word_i = 0;
        }
        return null;
    }
};

fn discover(
    a: std.mem.Allocator,
    f: *const Fst,
    warcs: []const []const WordArc,
    L: u32,
    ids: *std.AutoHashMapUnmanaged(u64, u32),
    pos_list: *std.ArrayList(u32),
    rule_list: *std.ArrayList(u32),
) !void {
    ids.put(a, key(0, f.start), 0) catch return error.OutOfMemory;
    pos_list.append(a, 0) catch return error.OutOfMemory;
    rule_list.append(a, f.start) catch return error.OutOfMemory;
    var head: usize = 0;
    while (head < pos_list.items.len) : (head += 1) {
        var it = Successors{ .f = f, .warcs = warcs, .pos = pos_list.items[head], .rule = rule_list.items[head] };
        while (it.next()) |e| {
            const k = key(e.pos, e.rule);
            if (ids.contains(k)) continue;
            const id: u32 = @intCast(pos_list.items.len);
            ids.put(a, k, id) catch return error.OutOfMemory;
            pos_list.append(a, e.pos) catch return error.OutOfMemory;
            rule_list.append(a, e.rule) catch return error.OutOfMemory;
        }
    }
    _ = L;
}

fn record(a: std.mem.Allocator, found: *std.ArrayList(Found), node: u32, pool: []const PoolNode, weight: f32) !bool {
    // distinct output strings only: the reference's shortestpath(unique=True) collapses duplicates while it
    // searches, and a single string can have thousands of orderings.
    var len: usize = 0;
    var n = node;
    while (n != 0) : (n = pool[n].parent) len += 1;
    const labels = a.alloc(u32, len) catch return error.OutOfMemory;
    var i = len;
    n = node;
    while (n != 0) : (n = pool[n].parent) {
        i -= 1;
        labels[i] = pool[n].label;
    }
    for (found.items) |x| if (std.mem.eql(u32, x.labels, labels)) return false;
    found.append(a, .{ .weight = weight, .labels = labels }) catch return error.OutOfMemory;
    return true;
}

fn sortFound(items: []Found) void {
    std.mem.sort(Found, items, {}, struct {
        fn less(_: void, x: Found, y: Found) bool {
            if (x.weight != y.weight) return x.weight < y.weight;
            return lessLabels(x.labels, y.labels);
        }
    }.less);
}

fn secondWeight(items: []const Found) f32 {
    // the weight of the second distinct string in (weight, labels) order: the first item whose labels differ
    // from the best string's, whatever its weight
    var i: usize = 1;
    while (i < items.len) : (i += 1) {
        if (!std.mem.eql(u32, items[i].labels, items[0].labels)) return items[i].weight;
    }
    return items[0].weight;
}

fn distinctCount(items: []const Found) usize {
    var n: usize = 0;
    var i: usize = 0;
    while (i < items.len) : (i += 1) {
        var dup = false;
        var j: usize = 0;
        while (j < i) : (j += 1) if (std.mem.eql(u32, items[j].labels, items[i].labels)) {
            dup = true;
            break;
        };
        if (!dup) n += 1;
    }
    return n;
}
