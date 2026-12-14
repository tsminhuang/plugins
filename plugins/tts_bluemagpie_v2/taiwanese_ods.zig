//! The place-accent table of the written-Taiwanese front end, read from the dictionary's own file at load: the
//! 語音差異 sheet of `kautian.ods` (the Ministry of Education's 臺灣台語常用詞辭典, CC BY-ND 3.0 TW; the weight
//! bundle carries the file unchanged as `tables/kautian.ods`). The reference is `nan/accent_region.py:41-73`
//! (`build`): the sheet `table:table` named 語音差異, its `table:table-row`s, one `table:table-cell` per place.
//!
//! What the reference reads of the file, in full: the first `table-row` gives `head = [text[:2] for text in
//! cells[2:12]]` (two code points of the cell's `itertext`, which is the display text, not `office:value`); every
//! later row needs at least 12 cells and a non-empty `cells[1]` (the character); each place cell is
//! `text.split(',')[0].split('/')[0].strip()`, parsed by `nan/tailo_text.py:31-46` (`parse`) and normalized by
//! `accent_region.norm` (`:28-37`: one tone digit, `ere -> ue`, `ir -> u`, `er -> e`, `ee -> e`, `or(?!r) -> o`,
//! tone 6 -> 7, then it must be sayable by `tl_phones.symbols_of`); a row is kept only when its places give more
//! than one distinct normalized reading, and the head must be a permutation of `PLACES`. A cell repeats
//! `min(table:number-columns-repeated, 12)` times. Rows shorter than 12 cells and rows with an empty character are
//! skipped, exactly as the reference skips them.
//!
//! The file is a ZIP with a deflated `content.xml`; the sheet is parsed here with a small XML scanner instead of
//! ElementTree, because the plugin must not carry a Python runtime. Anything truncated or inconsistent is
//! `error.BadTable` (or `error.BadUtf8` in a cell), never a crash: the ZIP central directory, every offset in it,
//! the local header, the deflate sizes and the CRC are all checked, and the XML scan is bounds-checked at every
//! byte.

const std = @import("std");
const tw = @import("taiwanese.zig");

const Allocator = std.mem.Allocator;
const Error = tw.Error;

/// Where the file comes from: its path, or the bytes themselves (tests build a bundle on disk, so the path is the
/// normal case; the bytes form keeps the parser testable without a temporary file).
pub const Source = union(enum) {
    path: []const u8,
    bytes: []const u8,
};

/// The reference's table, sorted by character: `reading()` scans the rows of a character.
pub fn regions(a: Allocator, source: Source) Error![]const tw.Region {
    var scratch_state = std.heap.ArenaAllocator.init(a);
    defer scratch_state.deinit();
    const scratch = scratch_state.allocator();

    const zip_bytes = switch (source) {
        .bytes => |b| b,
        .path => |p| try readFile(scratch, p),
    };
    const content = try unzip(scratch, zip_bytes, "content.xml");

    var p = Parser{ .scratch = scratch, .target = a, .xml = content };
    defer p.deinit();
    return p.parse();
}

/// The bytes `regions` keeps: the region array, each character, the row headers and every pair.
pub fn bytes(list: []const tw.Region) usize {
    var n: usize = list.len * @sizeOf(tw.Region);
    for (list) |r| {
        n += r.ch.len;
        n += r.rows.len * @sizeOf([]const tw.Pair);
        for (r.rows) |row| n += row.len * @sizeOf(tw.Pair);
    }
    return n;
}

fn readFile(a: Allocator, path: []const u8) Error![]u8 {
    const io = std.Io.Threaded.global_single_threaded.io();
    const f = std.Io.Dir.openFileAbsolute(io, path, .{}) catch return error.BadTable;
    defer f.close(io);
    var rb: [1 << 16]u8 = undefined;
    var rs = f.reader(io, &rb);
    return rs.interface.allocRemaining(a, .limited(1 << 30)) catch error.BadTable;
}

// ── the ZIP (content.xml is the only member read) ──

/// The reference's file: its `content.xml` is 70,267,959 bytes uncompressed (the sheet pads every place cell of
/// 40k rows with repeated empty cells); the scratch file that sized this cap was under a megabyte. A bounded cap,
/// not `uncomp_size` unchecked: a zip bomb is still a named refusal.
const content_cap: u32 = 128 << 20;

fn unzip(a: Allocator, zip_bytes: []const u8, want: []const u8) Error![]const u8 {
    const end = findEndRecord(zip_bytes) orelse return error.BadTable;
    if (end.need_zip64()) return error.BadTable;
    const cd_off: usize = end.central_directory_offset;
    const cd_size: usize = end.central_directory_size;
    if (cd_off > zip_bytes.len or cd_size > zip_bytes.len - cd_off) return error.BadTable;
    if (@as(usize, end.record_count_total) * 46 > cd_size) return error.BadTable;

    var p = cd_off;
    const cd_end = cd_off + cd_size;
    var k: usize = 0;
    while (k < end.record_count_total) : (k += 1) {
        if (p + 46 > cd_end) return error.BadTable;
        if (!std.mem.eql(u8, zip_bytes[p..][0..4], &std.zip.central_file_header_sig)) return error.BadTable;
        const flags = std.mem.readInt(u16, zip_bytes[p + 8 ..][0..2], .little);
        const method = std.mem.readInt(u16, zip_bytes[p + 10 ..][0..2], .little);
        const crc = std.mem.readInt(u32, zip_bytes[p + 16 ..][0..4], .little);
        const comp_size = std.mem.readInt(u32, zip_bytes[p + 20 ..][0..4], .little);
        const uncomp_size = std.mem.readInt(u32, zip_bytes[p + 24 ..][0..4], .little);
        const name_len = std.mem.readInt(u16, zip_bytes[p + 28 ..][0..2], .little);
        const extra_len = std.mem.readInt(u16, zip_bytes[p + 30 ..][0..2], .little);
        const comment_len = std.mem.readInt(u16, zip_bytes[p + 32 ..][0..2], .little);
        const local_off = std.mem.readInt(u32, zip_bytes[p + 42 ..][0..4], .little);
        if (p + 46 + @as(usize, name_len) + extra_len + comment_len > cd_end) return error.BadTable;
        const name = zip_bytes[p + 46 ..][0..name_len];
        if (std.mem.eql(u8, name, want)) {
            if (flags & 1 != 0) return error.BadTable; // encrypted
            return try inflateMember(a, zip_bytes, local_off, method, comp_size, uncomp_size, crc);
        }
        p += 46 + @as(usize, name_len) + extra_len + comment_len;
    }
    return error.BadTable; // no content.xml
}

/// The end of central directory record: the last `PK\x05\x06` and the 18 bytes after its signature. (`std.zip`'s
/// own `EndRecord.findBuffer` declares an error it does not return in this toolchain, so it is read here.)
fn findEndRecord(zip: []const u8) ?std.zip.EndRecord {
    const at = std.mem.findLast(u8, zip, "PK\x05\x06") orelse return null;
    if (at + 22 > zip.len) return null;
    return .{
        .signature = zip[at..][0..4].*,
        .disk_number = std.mem.readInt(u16, zip[at + 4 ..][0..2], .little),
        .central_directory_disk_number = std.mem.readInt(u16, zip[at + 6 ..][0..2], .little),
        .record_count_disk = std.mem.readInt(u16, zip[at + 8 ..][0..2], .little),
        .record_count_total = std.mem.readInt(u16, zip[at + 10 ..][0..2], .little),
        .central_directory_size = std.mem.readInt(u32, zip[at + 12 ..][0..4], .little),
        .central_directory_offset = std.mem.readInt(u32, zip[at + 16 ..][0..4], .little),
        .comment_len = std.mem.readInt(u16, zip[at + 20 ..][0..2], .little),
    };
}

fn inflateMember(a: Allocator, zip: []const u8, local_off: u32, method: u16, comp_size: u32, uncomp_size: u32, crc: u32) Error![]const u8 {
    const off: usize = local_off;
    if (off + 30 > zip.len) return error.BadTable;
    if (!std.mem.eql(u8, zip[off..][0..4], &std.zip.local_file_header_sig)) return error.BadTable;
    const name_len = std.mem.readInt(u16, zip[off + 26 ..][0..2], .little);
    const extra_len = std.mem.readInt(u16, zip[off + 28 ..][0..2], .little);
    const start = off + 30 + @as(usize, name_len) + extra_len;
    if (start > zip.len or comp_size > zip.len - start) return error.BadTable;
    if (uncomp_size > content_cap) return error.BadTable;
    const raw = zip[start..][0..comp_size];

    const out = try a.alloc(u8, uncomp_size);
    switch (method) {
        0 => {
            if (comp_size != uncomp_size) return error.BadTable;
            @memcpy(out, raw);
        },
        8 => {
            var in = std.Io.Reader.fixed(raw);
            var window: [std.compress.flate.max_window_len]u8 = undefined;
            var d = std.compress.flate.Decompress.init(&in, .raw, &window);
            std.Io.Reader.readSliceAll(&d.reader, out) catch return error.BadTable;
        },
        else => return error.BadTable,
    }
    if (std.hash.Crc32.hash(out) != crc) return error.BadTable;
    return out;
}

// ── the XML scan of content.xml ──

const Parser = struct {
    scratch: Allocator,
    target: Allocator,
    xml: []const u8,

    sheet_seen: bool = false,
    in_sheet: bool = false,
    first_row_done: bool = false,
    head: ?[]const []const u8 = null,

    in_row: bool = false,
    cells: std.ArrayList([]const u8) = .empty,

    in_cell: bool = false,
    cell_text: std.ArrayList(u8) = .empty,
    cell_repeat: u32 = 1,

    chars: std.StringHashMap(usize) = undefined,
    rowlists: std.ArrayList(std.ArrayList([]const tw.Pair)) = .empty,
    keys: std.ArrayList([]const u8) = .empty,
    map_ready: bool = false,

    fn deinit(self: *Parser) void {
        if (self.map_ready) self.chars.deinit();
        self.cells.deinit(self.scratch);
        self.cell_text.deinit(self.scratch);
        self.rowlists.deinit(self.scratch);
        self.keys.deinit(self.scratch);
    }

    fn parse(self: *Parser) Error![]const tw.Region {
        var pos: usize = 0;
        while (pos < self.xml.len) {
            if (self.xml[pos] != '<') {
                const next = std.mem.indexOfScalarPos(u8, self.xml, pos, '<') orelse self.xml.len;
                if (self.in_cell) try self.appendText(self.xml[pos..next]);
                pos = next;
                continue;
            }
            if (std.mem.startsWith(u8, self.xml[pos..], "<!--")) {
                pos = try skipPast(self.xml, pos + 4, "-->");
                continue;
            }
            if (std.mem.startsWith(u8, self.xml[pos..], "<![CDATA[")) {
                const close = std.mem.indexOfPos(u8, self.xml, pos, "]]>") orelse return error.BadTable;
                if (self.in_cell) try self.cell_text.appendSlice(self.scratch, self.xml[pos + 9 .. close]);
                pos = close + 3;
                continue;
            }
            if (std.mem.startsWith(u8, self.xml[pos..], "<?")) {
                pos = try skipPast(self.xml, pos + 2, "?>");
                continue;
            }
            if (std.mem.startsWith(u8, self.xml[pos..], "<!")) {
                pos = try skipPast(self.xml, pos + 2, ">");
                continue;
            }
            const is_end = pos + 1 < self.xml.len and self.xml[pos + 1] == '/';
            const tag = try parseTag(self.xml, pos, is_end);
            if (is_end) {
                try self.end(tag.name);
            } else {
                try self.start(tag);
            }
            pos = tag.end;
        }
        // an element still open at the end of the bytes is a truncated file
        if (!self.sheet_seen or self.in_sheet or self.in_row or self.in_cell or self.head == null) return error.BadTable;
        return self.finish();
    }

    fn start(self: *Parser, tag: Tag) Error!void {
        const name = local(tag.name);
        if (std.mem.eql(u8, name, "table")) {
            if (!self.sheet_seen and std.mem.eql(u8, tag.name_attr orelse "", "語音差異")) {
                self.sheet_seen = true;
                self.in_sheet = true;
            }
            return;
        }
        if (!self.in_sheet) return;
        if (std.mem.eql(u8, name, "table-row")) {
            if (self.in_row) return error.BadTable;
            self.in_row = true;
            self.cells.clearRetainingCapacity();
            if (tag.self_closing) try self.finishRow();
            return;
        }
        if (std.mem.eql(u8, name, "covered-table-cell")) return; // the reference's iter ignores these
        if (std.mem.eql(u8, name, "table-cell")) {
            if (!self.in_row or self.in_cell) return error.BadTable;
            self.in_cell = true;
            self.cell_text.clearRetainingCapacity();
            self.cell_repeat = if (tag.repeat_attr) |v| std.fmt.parseInt(u32, v, 10) catch return error.BadTable else 1;
            if (self.cell_repeat > 4096) return error.BadTable;
            if (tag.self_closing) try self.finishCell();
            return;
        }
    }

    fn end(self: *Parser, name_: []const u8) Error!void {
        const name = local(name_);
        if (std.mem.eql(u8, name, "table")) {
            self.in_sheet = false;
            return;
        }
        if (std.mem.eql(u8, name, "table-row") and self.in_row) {
            try self.finishRow();
            return;
        }
        if (std.mem.eql(u8, name, "table-cell") and self.in_cell) {
            try self.finishCell();
            return;
        }
    }

    fn finishCell(self: *Parser) Error!void {
        const raw = try self.cell_text.toOwnedSlice(self.scratch);
        // `''.join(x.itertext()).strip()` (`accent_region.py:56`): the cells' whitespace is ASCII in this file.
        const text = std.mem.trim(u8, raw, " \t\r\n\x0b\x0c");
        self.in_cell = false;
        if (!self.in_row) return;
        const copies = @min(self.cell_repeat, 12);
        if (self.cells.items.len + copies > 4096) return error.BadTable;
        var i: u32 = 0;
        while (i < copies) : (i += 1) try self.cells.append(self.scratch, text);
    }

    fn finishRow(self: *Parser) Error!void {
        self.in_row = false;
        if (!self.first_row_done) {
            self.first_row_done = true;
            if (self.cells.items.len < 12) return error.BadTable; // head needs c[2:12]
            var head: [10][]const u8 = undefined;
            var seen: [10]bool = .{ false, false, false, false, false, false, false, false, false, false };
            for (self.cells.items[2..12], 0..) |cell, k| {
                head[k] = try firstTwo(cell);
                const place = placeIndex(head[k]) orelse return error.BadTable;
                if (seen[place]) return error.BadTable;
                seen[place] = true;
            }
            self.head = try self.scratch.dupe([]const u8, head[0..]);
            return;
        }
        try self.dataRow();
    }

    fn dataRow(self: *Parser) Error!void {
        const cells = self.cells.items;
        if (cells.len < 12) return; // the reference skips a row that is not 12 cells wide
        const ch = cells[1];
        if (ch.len == 0) return;
        const head = self.head.?;

        var pairs: [10]tw.Pair = undefined;
        var kept: usize = 0;
        var distinct: usize = 0;
        for (head, 0..) |h, k| {
            const value = valueOf(cells[2 + k]);
            if (value.len == 0) continue;
            const parsed = (try cellSyllable(self.scratch, value)) orelse continue;
            const syl = (try norm(self.scratch, parsed)) orelse continue;
            const place = placeIndex(h) orelse continue;
            var dup = false;
            for (pairs[0..kept]) |q| {
                if (std.mem.eql(u8, q.syl, syl)) dup = true;
            }
            if (!dup) distinct += 1;
            pairs[kept] = .{ .place = @intCast(place), .syl = syl };
            kept += 1;
        }
        if (distinct < 2) return; // `len(set(row.values())) > 1`

        if (!self.map_ready) {
            self.chars = std.StringHashMap(usize).init(self.scratch);
            self.map_ready = true;
        }
        const gop = try self.chars.getOrPut(ch);
        if (!gop.found_existing) {
            gop.key_ptr.* = try self.target.dupe(u8, ch);
            gop.value_ptr.* = self.rowlists.items.len;
            try self.keys.append(self.scratch, gop.key_ptr.*);
            try self.rowlists.append(self.scratch, .empty);
        }
        const list = &self.rowlists.items[gop.value_ptr.*];
        const row = try self.target.alloc(tw.Pair, kept);
        for (pairs[0..kept], row) |q, *dst| dst.* = .{ .place = q.place, .syl = try self.target.dupe(u8, q.syl) };
        try list.append(self.scratch, row);
    }

    fn finish(self: *Parser) Error![]const tw.Region {
        const n = self.keys.items.len;
        const order = try self.scratch.alloc(usize, n);
        for (order, 0..) |*o, k| o.* = k;
        const keys = self.keys.items;
        std.mem.sort(usize, order, keys, struct {
            fn lessThan(k: []const []const u8, x: usize, y: usize) bool {
                return std.mem.order(u8, k[x], k[y]) == .lt;
            }
        }.lessThan);
        const out = try self.target.alloc(tw.Region, n);
        for (order, out) |oi, *r| {
            r.* = .{ .ch = keys[oi], .rows = try self.rowlists.items[oi].toOwnedSlice(self.target) };
        }
        return out;
    }

    fn appendText(self: *Parser, s: []const u8) Error!void {
        var i: usize = 0;
        while (i < s.len) {
            if (s[i] != '&') {
                const next = std.mem.indexOfScalarPos(u8, s, i, '&') orelse s.len;
                try self.cell_text.appendSlice(self.scratch, s[i..next]);
                i = next;
                continue;
            }
            const semi = std.mem.indexOfScalarPos(u8, s, i + 1, ';') orelse return error.BadTable;
            const ent = s[i + 1 .. semi];
            var cp: u21 = 0;
            if (std.mem.eql(u8, ent, "amp")) {
                cp = '&';
            } else if (std.mem.eql(u8, ent, "lt")) {
                cp = '<';
            } else if (std.mem.eql(u8, ent, "gt")) {
                cp = '>';
            } else if (std.mem.eql(u8, ent, "quot")) {
                cp = '"';
            } else if (std.mem.eql(u8, ent, "apos")) {
                cp = '\'';
            } else if (ent.len > 1 and ent[0] == '#') {
                const hex = ent[1] == 'x';
                const digits = ent[1 + @as(usize, if (hex) 1 else 0) ..];
                if (digits.len == 0 or digits.len > 6) return error.BadTable;
                cp = std.fmt.parseInt(u21, digits, if (hex) 16 else 10) catch return error.BadTable;
            } else return error.BadTable;
            var buf: [4]u8 = undefined;
            const len = std.unicode.utf8Encode(cp, &buf) catch return error.BadUtf8;
            try self.cell_text.appendSlice(self.scratch, buf[0..len]);
            i = semi + 1;
        }
    }
};

const Tag = struct {
    name: []const u8,
    name_attr: ?[]const u8 = null,
    repeat_attr: ?[]const u8 = null,
    self_closing: bool,
    end: usize,
};

fn parseTag(xml: []const u8, pos: usize, is_end: bool) Error!Tag {
    var p = pos + 1 + @as(usize, if (is_end) 1 else 0);
    const name_start = p;
    while (p < xml.len and !isTagNameEnd(xml[p])) p += 1;
    if (p == name_start) return error.BadTable;
    var tag = Tag{ .name = xml[name_start..p], .self_closing = false, .end = 0 };
    while (true) {
        while (p < xml.len and std.ascii.isWhitespace(xml[p])) p += 1;
        if (p >= xml.len) return error.BadTable;
        if (xml[p] == '>') {
            p += 1;
            break;
        }
        if (xml[p] == '/' and p + 1 < xml.len and xml[p + 1] == '>') {
            tag.self_closing = true;
            p += 2;
            break;
        }
        if (is_end) return error.BadTable;
        const attr_start = p;
        while (p < xml.len and xml[p] != '=' and !std.ascii.isWhitespace(xml[p]) and xml[p] != '>' and xml[p] != '/') p += 1;
        if (p == attr_start) return error.BadTable;
        const attr_name = xml[attr_start..p];
        while (p < xml.len and std.ascii.isWhitespace(xml[p])) p += 1;
        if (p >= xml.len or xml[p] != '=') return error.BadTable;
        p += 1;
        while (p < xml.len and std.ascii.isWhitespace(xml[p])) p += 1;
        if (p >= xml.len or (xml[p] != '"' and xml[p] != '\'')) return error.BadTable;
        const quote = xml[p];
        p += 1;
        const value_start = p;
        while (p < xml.len and xml[p] != quote) p += 1;
        if (p >= xml.len) return error.BadTable;
        const value = xml[value_start..p];
        p += 1;
        const local_name = local(attr_name);
        if (std.mem.eql(u8, local_name, "name")) tag.name_attr = value;
        if (std.mem.eql(u8, local_name, "number-columns-repeated")) tag.repeat_attr = value;
    }
    tag.end = p;
    return tag;
}

fn isTagNameEnd(c: u8) bool {
    return c == '>' or c == '/' or std.ascii.isWhitespace(c);
}

/// The part after the namespace prefix (`table:table-row` -> `table-row`).
fn local(name: []const u8) []const u8 {
    return if (std.mem.indexOfScalar(u8, name, ':')) |i| name[i + 1 ..] else name;
}

fn skipPast(xml: []const u8, from: usize, needle: []const u8) Error!usize {
    const at = std.mem.indexOfPos(u8, xml, from, needle) orelse return error.BadTable;
    return at + needle.len;
}

/// What the reference's `str(cell)[:2]` keeps: the first two code points, so a header such as 臺北腔 reads 臺北.
fn firstTwo(s: []const u8) Error![]const u8 {
    var view = std.unicode.Utf8View.init(s) catch return error.BadUtf8;
    var it = view.iterator();
    var n: usize = 0;
    var end: usize = 0;
    while (it.nextCodepointSlice()) |cp| {
        end += cp.len;
        n += 1;
        if (n == 2) break;
    }
    return s[0..end];
}

fn placeIndex(name: []const u8) ?usize {
    for (tw.PLACES, 0..) |p, k| if (std.mem.eql(u8, p, name)) return k;
    return null;
}

/// `v.split(',')[0].split('/')[0].strip()`.
fn valueOf(cell: []const u8) []const u8 {
    const comma = std.mem.indexOfScalar(u8, cell, ',') orelse cell.len;
    const slash = std.mem.indexOfScalar(u8, cell[0..comma], '/') orelse comma;
    return std.mem.trim(u8, cell[0..slash], " \t\r\n\x0b\x0c");
}

/// `tailo_text.parse` (`tailo_text.py:30-35`) on one cell value: NFD, lowercased, `'͘'` -> `o`, `'ⁿ'` -> `nn`, the
/// `SYL` matches, each through `tailo_text.syllable` (`:19-28`); exactly one syllable, or none. The real dictionary's
/// cells are written without tone digits (`pueh`, `to`) or with tone marks (`tsiǔnn`, `tsiūnn`), so this step is what
/// gives them the tone `norm` then rewrites.
fn cellSyllable(a: Allocator, value: []const u8) Error!?[]const u8 {
    var cps: std.ArrayList(u21) = .empty;
    defer cps.deinit(a);
    var view = std.unicode.Utf8View.init(value) catch return error.BadUtf8;
    var it = view.iterator();
    while (it.nextCodepoint()) |cp| try appendLowerNfd(a, &cps, cp);

    var found: ?[]const u8 = null;
    var count: usize = 0;
    var i: usize = 0;
    while (i < cps.items.len) {
        if (!isSylChar(cps.items[i])) {
            i += 1;
            continue;
        }
        var j = i;
        while (j < cps.items.len and isSylChar(cps.items[j])) j += 1;
        if (j < cps.items.len and cps.items[j] >= '1' and cps.items[j] <= '9') j += 1;
        if (try syllableOf(a, cps.items[i..j])) |x| {
            count += 1;
            if (found == null) found = x else a.free(x);
        }
        i = j;
    }
    if (count == 1) return found;
    if (found) |f| a.free(f);
    return null;
}

/// `SYL`'s character class: `[a-zA-ZÀ-ɏ̀-ͯⁿ]`.
fn isSylChar(cp: u21) bool {
    return (cp >= 'a' and cp <= 'z') or (cp >= 'A' and cp <= 'Z') or
        (cp >= 0xC0 and cp <= 0x24F) or (cp >= 0x300 and cp <= 0x36F) or cp == 0x207F;
}

/// `unicodedata.normalize('NFD', ch.lower())` for the Latin letters this file's cells carry: Python 3.12's
/// `unicodedata` 15.0 (the interpreter the reference runs) over U+00C0..U+024F and U+1E00..U+1EFF; 487 rows, at
/// most three code points, the first an ASCII letter. A code point absent here has no decomposition there.
const nfd_rows = [_]struct { cp: u21, cps: [3]u21 }{
    .{ .cp = 0xC0, .cps = .{ 0x61, 0x300, 0x0 } },
    .{ .cp = 0xC1, .cps = .{ 0x61, 0x301, 0x0 } },
    .{ .cp = 0xC2, .cps = .{ 0x61, 0x302, 0x0 } },
    .{ .cp = 0xC3, .cps = .{ 0x61, 0x303, 0x0 } },
    .{ .cp = 0xC4, .cps = .{ 0x61, 0x308, 0x0 } },
    .{ .cp = 0xC5, .cps = .{ 0x61, 0x30A, 0x0 } },
    .{ .cp = 0xC7, .cps = .{ 0x63, 0x327, 0x0 } },
    .{ .cp = 0xC8, .cps = .{ 0x65, 0x300, 0x0 } },
    .{ .cp = 0xC9, .cps = .{ 0x65, 0x301, 0x0 } },
    .{ .cp = 0xCA, .cps = .{ 0x65, 0x302, 0x0 } },
    .{ .cp = 0xCB, .cps = .{ 0x65, 0x308, 0x0 } },
    .{ .cp = 0xCC, .cps = .{ 0x69, 0x300, 0x0 } },
    .{ .cp = 0xCD, .cps = .{ 0x69, 0x301, 0x0 } },
    .{ .cp = 0xCE, .cps = .{ 0x69, 0x302, 0x0 } },
    .{ .cp = 0xCF, .cps = .{ 0x69, 0x308, 0x0 } },
    .{ .cp = 0xD1, .cps = .{ 0x6E, 0x303, 0x0 } },
    .{ .cp = 0xD2, .cps = .{ 0x6F, 0x300, 0x0 } },
    .{ .cp = 0xD3, .cps = .{ 0x6F, 0x301, 0x0 } },
    .{ .cp = 0xD4, .cps = .{ 0x6F, 0x302, 0x0 } },
    .{ .cp = 0xD5, .cps = .{ 0x6F, 0x303, 0x0 } },
    .{ .cp = 0xD6, .cps = .{ 0x6F, 0x308, 0x0 } },
    .{ .cp = 0xD9, .cps = .{ 0x75, 0x300, 0x0 } },
    .{ .cp = 0xDA, .cps = .{ 0x75, 0x301, 0x0 } },
    .{ .cp = 0xDB, .cps = .{ 0x75, 0x302, 0x0 } },
    .{ .cp = 0xDC, .cps = .{ 0x75, 0x308, 0x0 } },
    .{ .cp = 0xDD, .cps = .{ 0x79, 0x301, 0x0 } },
    .{ .cp = 0xE0, .cps = .{ 0x61, 0x300, 0x0 } },
    .{ .cp = 0xE1, .cps = .{ 0x61, 0x301, 0x0 } },
    .{ .cp = 0xE2, .cps = .{ 0x61, 0x302, 0x0 } },
    .{ .cp = 0xE3, .cps = .{ 0x61, 0x303, 0x0 } },
    .{ .cp = 0xE4, .cps = .{ 0x61, 0x308, 0x0 } },
    .{ .cp = 0xE5, .cps = .{ 0x61, 0x30A, 0x0 } },
    .{ .cp = 0xE7, .cps = .{ 0x63, 0x327, 0x0 } },
    .{ .cp = 0xE8, .cps = .{ 0x65, 0x300, 0x0 } },
    .{ .cp = 0xE9, .cps = .{ 0x65, 0x301, 0x0 } },
    .{ .cp = 0xEA, .cps = .{ 0x65, 0x302, 0x0 } },
    .{ .cp = 0xEB, .cps = .{ 0x65, 0x308, 0x0 } },
    .{ .cp = 0xEC, .cps = .{ 0x69, 0x300, 0x0 } },
    .{ .cp = 0xED, .cps = .{ 0x69, 0x301, 0x0 } },
    .{ .cp = 0xEE, .cps = .{ 0x69, 0x302, 0x0 } },
    .{ .cp = 0xEF, .cps = .{ 0x69, 0x308, 0x0 } },
    .{ .cp = 0xF1, .cps = .{ 0x6E, 0x303, 0x0 } },
    .{ .cp = 0xF2, .cps = .{ 0x6F, 0x300, 0x0 } },
    .{ .cp = 0xF3, .cps = .{ 0x6F, 0x301, 0x0 } },
    .{ .cp = 0xF4, .cps = .{ 0x6F, 0x302, 0x0 } },
    .{ .cp = 0xF5, .cps = .{ 0x6F, 0x303, 0x0 } },
    .{ .cp = 0xF6, .cps = .{ 0x6F, 0x308, 0x0 } },
    .{ .cp = 0xF9, .cps = .{ 0x75, 0x300, 0x0 } },
    .{ .cp = 0xFA, .cps = .{ 0x75, 0x301, 0x0 } },
    .{ .cp = 0xFB, .cps = .{ 0x75, 0x302, 0x0 } },
    .{ .cp = 0xFC, .cps = .{ 0x75, 0x308, 0x0 } },
    .{ .cp = 0xFD, .cps = .{ 0x79, 0x301, 0x0 } },
    .{ .cp = 0xFF, .cps = .{ 0x79, 0x308, 0x0 } },
    .{ .cp = 0x100, .cps = .{ 0x61, 0x304, 0x0 } },
    .{ .cp = 0x101, .cps = .{ 0x61, 0x304, 0x0 } },
    .{ .cp = 0x102, .cps = .{ 0x61, 0x306, 0x0 } },
    .{ .cp = 0x103, .cps = .{ 0x61, 0x306, 0x0 } },
    .{ .cp = 0x104, .cps = .{ 0x61, 0x328, 0x0 } },
    .{ .cp = 0x105, .cps = .{ 0x61, 0x328, 0x0 } },
    .{ .cp = 0x106, .cps = .{ 0x63, 0x301, 0x0 } },
    .{ .cp = 0x107, .cps = .{ 0x63, 0x301, 0x0 } },
    .{ .cp = 0x108, .cps = .{ 0x63, 0x302, 0x0 } },
    .{ .cp = 0x109, .cps = .{ 0x63, 0x302, 0x0 } },
    .{ .cp = 0x10A, .cps = .{ 0x63, 0x307, 0x0 } },
    .{ .cp = 0x10B, .cps = .{ 0x63, 0x307, 0x0 } },
    .{ .cp = 0x10C, .cps = .{ 0x63, 0x30C, 0x0 } },
    .{ .cp = 0x10D, .cps = .{ 0x63, 0x30C, 0x0 } },
    .{ .cp = 0x10E, .cps = .{ 0x64, 0x30C, 0x0 } },
    .{ .cp = 0x10F, .cps = .{ 0x64, 0x30C, 0x0 } },
    .{ .cp = 0x112, .cps = .{ 0x65, 0x304, 0x0 } },
    .{ .cp = 0x113, .cps = .{ 0x65, 0x304, 0x0 } },
    .{ .cp = 0x114, .cps = .{ 0x65, 0x306, 0x0 } },
    .{ .cp = 0x115, .cps = .{ 0x65, 0x306, 0x0 } },
    .{ .cp = 0x116, .cps = .{ 0x65, 0x307, 0x0 } },
    .{ .cp = 0x117, .cps = .{ 0x65, 0x307, 0x0 } },
    .{ .cp = 0x118, .cps = .{ 0x65, 0x328, 0x0 } },
    .{ .cp = 0x119, .cps = .{ 0x65, 0x328, 0x0 } },
    .{ .cp = 0x11A, .cps = .{ 0x65, 0x30C, 0x0 } },
    .{ .cp = 0x11B, .cps = .{ 0x65, 0x30C, 0x0 } },
    .{ .cp = 0x11C, .cps = .{ 0x67, 0x302, 0x0 } },
    .{ .cp = 0x11D, .cps = .{ 0x67, 0x302, 0x0 } },
    .{ .cp = 0x11E, .cps = .{ 0x67, 0x306, 0x0 } },
    .{ .cp = 0x11F, .cps = .{ 0x67, 0x306, 0x0 } },
    .{ .cp = 0x120, .cps = .{ 0x67, 0x307, 0x0 } },
    .{ .cp = 0x121, .cps = .{ 0x67, 0x307, 0x0 } },
    .{ .cp = 0x122, .cps = .{ 0x67, 0x327, 0x0 } },
    .{ .cp = 0x123, .cps = .{ 0x67, 0x327, 0x0 } },
    .{ .cp = 0x124, .cps = .{ 0x68, 0x302, 0x0 } },
    .{ .cp = 0x125, .cps = .{ 0x68, 0x302, 0x0 } },
    .{ .cp = 0x128, .cps = .{ 0x69, 0x303, 0x0 } },
    .{ .cp = 0x129, .cps = .{ 0x69, 0x303, 0x0 } },
    .{ .cp = 0x12A, .cps = .{ 0x69, 0x304, 0x0 } },
    .{ .cp = 0x12B, .cps = .{ 0x69, 0x304, 0x0 } },
    .{ .cp = 0x12C, .cps = .{ 0x69, 0x306, 0x0 } },
    .{ .cp = 0x12D, .cps = .{ 0x69, 0x306, 0x0 } },
    .{ .cp = 0x12E, .cps = .{ 0x69, 0x328, 0x0 } },
    .{ .cp = 0x12F, .cps = .{ 0x69, 0x328, 0x0 } },
    .{ .cp = 0x134, .cps = .{ 0x6A, 0x302, 0x0 } },
    .{ .cp = 0x135, .cps = .{ 0x6A, 0x302, 0x0 } },
    .{ .cp = 0x136, .cps = .{ 0x6B, 0x327, 0x0 } },
    .{ .cp = 0x137, .cps = .{ 0x6B, 0x327, 0x0 } },
    .{ .cp = 0x139, .cps = .{ 0x6C, 0x301, 0x0 } },
    .{ .cp = 0x13A, .cps = .{ 0x6C, 0x301, 0x0 } },
    .{ .cp = 0x13B, .cps = .{ 0x6C, 0x327, 0x0 } },
    .{ .cp = 0x13C, .cps = .{ 0x6C, 0x327, 0x0 } },
    .{ .cp = 0x13D, .cps = .{ 0x6C, 0x30C, 0x0 } },
    .{ .cp = 0x13E, .cps = .{ 0x6C, 0x30C, 0x0 } },
    .{ .cp = 0x143, .cps = .{ 0x6E, 0x301, 0x0 } },
    .{ .cp = 0x144, .cps = .{ 0x6E, 0x301, 0x0 } },
    .{ .cp = 0x145, .cps = .{ 0x6E, 0x327, 0x0 } },
    .{ .cp = 0x146, .cps = .{ 0x6E, 0x327, 0x0 } },
    .{ .cp = 0x147, .cps = .{ 0x6E, 0x30C, 0x0 } },
    .{ .cp = 0x148, .cps = .{ 0x6E, 0x30C, 0x0 } },
    .{ .cp = 0x14C, .cps = .{ 0x6F, 0x304, 0x0 } },
    .{ .cp = 0x14D, .cps = .{ 0x6F, 0x304, 0x0 } },
    .{ .cp = 0x14E, .cps = .{ 0x6F, 0x306, 0x0 } },
    .{ .cp = 0x14F, .cps = .{ 0x6F, 0x306, 0x0 } },
    .{ .cp = 0x150, .cps = .{ 0x6F, 0x30B, 0x0 } },
    .{ .cp = 0x151, .cps = .{ 0x6F, 0x30B, 0x0 } },
    .{ .cp = 0x154, .cps = .{ 0x72, 0x301, 0x0 } },
    .{ .cp = 0x155, .cps = .{ 0x72, 0x301, 0x0 } },
    .{ .cp = 0x156, .cps = .{ 0x72, 0x327, 0x0 } },
    .{ .cp = 0x157, .cps = .{ 0x72, 0x327, 0x0 } },
    .{ .cp = 0x158, .cps = .{ 0x72, 0x30C, 0x0 } },
    .{ .cp = 0x159, .cps = .{ 0x72, 0x30C, 0x0 } },
    .{ .cp = 0x15A, .cps = .{ 0x73, 0x301, 0x0 } },
    .{ .cp = 0x15B, .cps = .{ 0x73, 0x301, 0x0 } },
    .{ .cp = 0x15C, .cps = .{ 0x73, 0x302, 0x0 } },
    .{ .cp = 0x15D, .cps = .{ 0x73, 0x302, 0x0 } },
    .{ .cp = 0x15E, .cps = .{ 0x73, 0x327, 0x0 } },
    .{ .cp = 0x15F, .cps = .{ 0x73, 0x327, 0x0 } },
    .{ .cp = 0x160, .cps = .{ 0x73, 0x30C, 0x0 } },
    .{ .cp = 0x161, .cps = .{ 0x73, 0x30C, 0x0 } },
    .{ .cp = 0x162, .cps = .{ 0x74, 0x327, 0x0 } },
    .{ .cp = 0x163, .cps = .{ 0x74, 0x327, 0x0 } },
    .{ .cp = 0x164, .cps = .{ 0x74, 0x30C, 0x0 } },
    .{ .cp = 0x165, .cps = .{ 0x74, 0x30C, 0x0 } },
    .{ .cp = 0x168, .cps = .{ 0x75, 0x303, 0x0 } },
    .{ .cp = 0x169, .cps = .{ 0x75, 0x303, 0x0 } },
    .{ .cp = 0x16A, .cps = .{ 0x75, 0x304, 0x0 } },
    .{ .cp = 0x16B, .cps = .{ 0x75, 0x304, 0x0 } },
    .{ .cp = 0x16C, .cps = .{ 0x75, 0x306, 0x0 } },
    .{ .cp = 0x16D, .cps = .{ 0x75, 0x306, 0x0 } },
    .{ .cp = 0x16E, .cps = .{ 0x75, 0x30A, 0x0 } },
    .{ .cp = 0x16F, .cps = .{ 0x75, 0x30A, 0x0 } },
    .{ .cp = 0x170, .cps = .{ 0x75, 0x30B, 0x0 } },
    .{ .cp = 0x171, .cps = .{ 0x75, 0x30B, 0x0 } },
    .{ .cp = 0x172, .cps = .{ 0x75, 0x328, 0x0 } },
    .{ .cp = 0x173, .cps = .{ 0x75, 0x328, 0x0 } },
    .{ .cp = 0x174, .cps = .{ 0x77, 0x302, 0x0 } },
    .{ .cp = 0x175, .cps = .{ 0x77, 0x302, 0x0 } },
    .{ .cp = 0x176, .cps = .{ 0x79, 0x302, 0x0 } },
    .{ .cp = 0x177, .cps = .{ 0x79, 0x302, 0x0 } },
    .{ .cp = 0x178, .cps = .{ 0x79, 0x308, 0x0 } },
    .{ .cp = 0x179, .cps = .{ 0x7A, 0x301, 0x0 } },
    .{ .cp = 0x17A, .cps = .{ 0x7A, 0x301, 0x0 } },
    .{ .cp = 0x17B, .cps = .{ 0x7A, 0x307, 0x0 } },
    .{ .cp = 0x17C, .cps = .{ 0x7A, 0x307, 0x0 } },
    .{ .cp = 0x17D, .cps = .{ 0x7A, 0x30C, 0x0 } },
    .{ .cp = 0x17E, .cps = .{ 0x7A, 0x30C, 0x0 } },
    .{ .cp = 0x1A0, .cps = .{ 0x6F, 0x31B, 0x0 } },
    .{ .cp = 0x1A1, .cps = .{ 0x6F, 0x31B, 0x0 } },
    .{ .cp = 0x1AF, .cps = .{ 0x75, 0x31B, 0x0 } },
    .{ .cp = 0x1B0, .cps = .{ 0x75, 0x31B, 0x0 } },
    .{ .cp = 0x1CD, .cps = .{ 0x61, 0x30C, 0x0 } },
    .{ .cp = 0x1CE, .cps = .{ 0x61, 0x30C, 0x0 } },
    .{ .cp = 0x1CF, .cps = .{ 0x69, 0x30C, 0x0 } },
    .{ .cp = 0x1D0, .cps = .{ 0x69, 0x30C, 0x0 } },
    .{ .cp = 0x1D1, .cps = .{ 0x6F, 0x30C, 0x0 } },
    .{ .cp = 0x1D2, .cps = .{ 0x6F, 0x30C, 0x0 } },
    .{ .cp = 0x1D3, .cps = .{ 0x75, 0x30C, 0x0 } },
    .{ .cp = 0x1D4, .cps = .{ 0x75, 0x30C, 0x0 } },
    .{ .cp = 0x1D5, .cps = .{ 0x75, 0x308, 0x304 } },
    .{ .cp = 0x1D6, .cps = .{ 0x75, 0x308, 0x304 } },
    .{ .cp = 0x1D7, .cps = .{ 0x75, 0x308, 0x301 } },
    .{ .cp = 0x1D8, .cps = .{ 0x75, 0x308, 0x301 } },
    .{ .cp = 0x1D9, .cps = .{ 0x75, 0x308, 0x30C } },
    .{ .cp = 0x1DA, .cps = .{ 0x75, 0x308, 0x30C } },
    .{ .cp = 0x1DB, .cps = .{ 0x75, 0x308, 0x300 } },
    .{ .cp = 0x1DC, .cps = .{ 0x75, 0x308, 0x300 } },
    .{ .cp = 0x1DE, .cps = .{ 0x61, 0x308, 0x304 } },
    .{ .cp = 0x1DF, .cps = .{ 0x61, 0x308, 0x304 } },
    .{ .cp = 0x1E0, .cps = .{ 0x61, 0x307, 0x304 } },
    .{ .cp = 0x1E1, .cps = .{ 0x61, 0x307, 0x304 } },
    .{ .cp = 0x1E6, .cps = .{ 0x67, 0x30C, 0x0 } },
    .{ .cp = 0x1E7, .cps = .{ 0x67, 0x30C, 0x0 } },
    .{ .cp = 0x1E8, .cps = .{ 0x6B, 0x30C, 0x0 } },
    .{ .cp = 0x1E9, .cps = .{ 0x6B, 0x30C, 0x0 } },
    .{ .cp = 0x1EA, .cps = .{ 0x6F, 0x328, 0x0 } },
    .{ .cp = 0x1EB, .cps = .{ 0x6F, 0x328, 0x0 } },
    .{ .cp = 0x1EC, .cps = .{ 0x6F, 0x328, 0x304 } },
    .{ .cp = 0x1ED, .cps = .{ 0x6F, 0x328, 0x304 } },
    .{ .cp = 0x1F0, .cps = .{ 0x6A, 0x30C, 0x0 } },
    .{ .cp = 0x1F4, .cps = .{ 0x67, 0x301, 0x0 } },
    .{ .cp = 0x1F5, .cps = .{ 0x67, 0x301, 0x0 } },
    .{ .cp = 0x1F8, .cps = .{ 0x6E, 0x300, 0x0 } },
    .{ .cp = 0x1F9, .cps = .{ 0x6E, 0x300, 0x0 } },
    .{ .cp = 0x1FA, .cps = .{ 0x61, 0x30A, 0x301 } },
    .{ .cp = 0x1FB, .cps = .{ 0x61, 0x30A, 0x301 } },
    .{ .cp = 0x200, .cps = .{ 0x61, 0x30F, 0x0 } },
    .{ .cp = 0x201, .cps = .{ 0x61, 0x30F, 0x0 } },
    .{ .cp = 0x202, .cps = .{ 0x61, 0x311, 0x0 } },
    .{ .cp = 0x203, .cps = .{ 0x61, 0x311, 0x0 } },
    .{ .cp = 0x204, .cps = .{ 0x65, 0x30F, 0x0 } },
    .{ .cp = 0x205, .cps = .{ 0x65, 0x30F, 0x0 } },
    .{ .cp = 0x206, .cps = .{ 0x65, 0x311, 0x0 } },
    .{ .cp = 0x207, .cps = .{ 0x65, 0x311, 0x0 } },
    .{ .cp = 0x208, .cps = .{ 0x69, 0x30F, 0x0 } },
    .{ .cp = 0x209, .cps = .{ 0x69, 0x30F, 0x0 } },
    .{ .cp = 0x20A, .cps = .{ 0x69, 0x311, 0x0 } },
    .{ .cp = 0x20B, .cps = .{ 0x69, 0x311, 0x0 } },
    .{ .cp = 0x20C, .cps = .{ 0x6F, 0x30F, 0x0 } },
    .{ .cp = 0x20D, .cps = .{ 0x6F, 0x30F, 0x0 } },
    .{ .cp = 0x20E, .cps = .{ 0x6F, 0x311, 0x0 } },
    .{ .cp = 0x20F, .cps = .{ 0x6F, 0x311, 0x0 } },
    .{ .cp = 0x210, .cps = .{ 0x72, 0x30F, 0x0 } },
    .{ .cp = 0x211, .cps = .{ 0x72, 0x30F, 0x0 } },
    .{ .cp = 0x212, .cps = .{ 0x72, 0x311, 0x0 } },
    .{ .cp = 0x213, .cps = .{ 0x72, 0x311, 0x0 } },
    .{ .cp = 0x214, .cps = .{ 0x75, 0x30F, 0x0 } },
    .{ .cp = 0x215, .cps = .{ 0x75, 0x30F, 0x0 } },
    .{ .cp = 0x216, .cps = .{ 0x75, 0x311, 0x0 } },
    .{ .cp = 0x217, .cps = .{ 0x75, 0x311, 0x0 } },
    .{ .cp = 0x218, .cps = .{ 0x73, 0x326, 0x0 } },
    .{ .cp = 0x219, .cps = .{ 0x73, 0x326, 0x0 } },
    .{ .cp = 0x21A, .cps = .{ 0x74, 0x326, 0x0 } },
    .{ .cp = 0x21B, .cps = .{ 0x74, 0x326, 0x0 } },
    .{ .cp = 0x21E, .cps = .{ 0x68, 0x30C, 0x0 } },
    .{ .cp = 0x21F, .cps = .{ 0x68, 0x30C, 0x0 } },
    .{ .cp = 0x226, .cps = .{ 0x61, 0x307, 0x0 } },
    .{ .cp = 0x227, .cps = .{ 0x61, 0x307, 0x0 } },
    .{ .cp = 0x228, .cps = .{ 0x65, 0x327, 0x0 } },
    .{ .cp = 0x229, .cps = .{ 0x65, 0x327, 0x0 } },
    .{ .cp = 0x22A, .cps = .{ 0x6F, 0x308, 0x304 } },
    .{ .cp = 0x22B, .cps = .{ 0x6F, 0x308, 0x304 } },
    .{ .cp = 0x22C, .cps = .{ 0x6F, 0x303, 0x304 } },
    .{ .cp = 0x22D, .cps = .{ 0x6F, 0x303, 0x304 } },
    .{ .cp = 0x22E, .cps = .{ 0x6F, 0x307, 0x0 } },
    .{ .cp = 0x22F, .cps = .{ 0x6F, 0x307, 0x0 } },
    .{ .cp = 0x230, .cps = .{ 0x6F, 0x307, 0x304 } },
    .{ .cp = 0x231, .cps = .{ 0x6F, 0x307, 0x304 } },
    .{ .cp = 0x232, .cps = .{ 0x79, 0x304, 0x0 } },
    .{ .cp = 0x233, .cps = .{ 0x79, 0x304, 0x0 } },
    .{ .cp = 0x1E00, .cps = .{ 0x61, 0x325, 0x0 } },
    .{ .cp = 0x1E01, .cps = .{ 0x61, 0x325, 0x0 } },
    .{ .cp = 0x1E02, .cps = .{ 0x62, 0x307, 0x0 } },
    .{ .cp = 0x1E03, .cps = .{ 0x62, 0x307, 0x0 } },
    .{ .cp = 0x1E04, .cps = .{ 0x62, 0x323, 0x0 } },
    .{ .cp = 0x1E05, .cps = .{ 0x62, 0x323, 0x0 } },
    .{ .cp = 0x1E06, .cps = .{ 0x62, 0x331, 0x0 } },
    .{ .cp = 0x1E07, .cps = .{ 0x62, 0x331, 0x0 } },
    .{ .cp = 0x1E08, .cps = .{ 0x63, 0x327, 0x301 } },
    .{ .cp = 0x1E09, .cps = .{ 0x63, 0x327, 0x301 } },
    .{ .cp = 0x1E0A, .cps = .{ 0x64, 0x307, 0x0 } },
    .{ .cp = 0x1E0B, .cps = .{ 0x64, 0x307, 0x0 } },
    .{ .cp = 0x1E0C, .cps = .{ 0x64, 0x323, 0x0 } },
    .{ .cp = 0x1E0D, .cps = .{ 0x64, 0x323, 0x0 } },
    .{ .cp = 0x1E0E, .cps = .{ 0x64, 0x331, 0x0 } },
    .{ .cp = 0x1E0F, .cps = .{ 0x64, 0x331, 0x0 } },
    .{ .cp = 0x1E10, .cps = .{ 0x64, 0x327, 0x0 } },
    .{ .cp = 0x1E11, .cps = .{ 0x64, 0x327, 0x0 } },
    .{ .cp = 0x1E12, .cps = .{ 0x64, 0x32D, 0x0 } },
    .{ .cp = 0x1E13, .cps = .{ 0x64, 0x32D, 0x0 } },
    .{ .cp = 0x1E14, .cps = .{ 0x65, 0x304, 0x300 } },
    .{ .cp = 0x1E15, .cps = .{ 0x65, 0x304, 0x300 } },
    .{ .cp = 0x1E16, .cps = .{ 0x65, 0x304, 0x301 } },
    .{ .cp = 0x1E17, .cps = .{ 0x65, 0x304, 0x301 } },
    .{ .cp = 0x1E18, .cps = .{ 0x65, 0x32D, 0x0 } },
    .{ .cp = 0x1E19, .cps = .{ 0x65, 0x32D, 0x0 } },
    .{ .cp = 0x1E1A, .cps = .{ 0x65, 0x330, 0x0 } },
    .{ .cp = 0x1E1B, .cps = .{ 0x65, 0x330, 0x0 } },
    .{ .cp = 0x1E1C, .cps = .{ 0x65, 0x327, 0x306 } },
    .{ .cp = 0x1E1D, .cps = .{ 0x65, 0x327, 0x306 } },
    .{ .cp = 0x1E1E, .cps = .{ 0x66, 0x307, 0x0 } },
    .{ .cp = 0x1E1F, .cps = .{ 0x66, 0x307, 0x0 } },
    .{ .cp = 0x1E20, .cps = .{ 0x67, 0x304, 0x0 } },
    .{ .cp = 0x1E21, .cps = .{ 0x67, 0x304, 0x0 } },
    .{ .cp = 0x1E22, .cps = .{ 0x68, 0x307, 0x0 } },
    .{ .cp = 0x1E23, .cps = .{ 0x68, 0x307, 0x0 } },
    .{ .cp = 0x1E24, .cps = .{ 0x68, 0x323, 0x0 } },
    .{ .cp = 0x1E25, .cps = .{ 0x68, 0x323, 0x0 } },
    .{ .cp = 0x1E26, .cps = .{ 0x68, 0x308, 0x0 } },
    .{ .cp = 0x1E27, .cps = .{ 0x68, 0x308, 0x0 } },
    .{ .cp = 0x1E28, .cps = .{ 0x68, 0x327, 0x0 } },
    .{ .cp = 0x1E29, .cps = .{ 0x68, 0x327, 0x0 } },
    .{ .cp = 0x1E2A, .cps = .{ 0x68, 0x32E, 0x0 } },
    .{ .cp = 0x1E2B, .cps = .{ 0x68, 0x32E, 0x0 } },
    .{ .cp = 0x1E2C, .cps = .{ 0x69, 0x330, 0x0 } },
    .{ .cp = 0x1E2D, .cps = .{ 0x69, 0x330, 0x0 } },
    .{ .cp = 0x1E2E, .cps = .{ 0x69, 0x308, 0x301 } },
    .{ .cp = 0x1E2F, .cps = .{ 0x69, 0x308, 0x301 } },
    .{ .cp = 0x1E30, .cps = .{ 0x6B, 0x301, 0x0 } },
    .{ .cp = 0x1E31, .cps = .{ 0x6B, 0x301, 0x0 } },
    .{ .cp = 0x1E32, .cps = .{ 0x6B, 0x323, 0x0 } },
    .{ .cp = 0x1E33, .cps = .{ 0x6B, 0x323, 0x0 } },
    .{ .cp = 0x1E34, .cps = .{ 0x6B, 0x331, 0x0 } },
    .{ .cp = 0x1E35, .cps = .{ 0x6B, 0x331, 0x0 } },
    .{ .cp = 0x1E36, .cps = .{ 0x6C, 0x323, 0x0 } },
    .{ .cp = 0x1E37, .cps = .{ 0x6C, 0x323, 0x0 } },
    .{ .cp = 0x1E38, .cps = .{ 0x6C, 0x323, 0x304 } },
    .{ .cp = 0x1E39, .cps = .{ 0x6C, 0x323, 0x304 } },
    .{ .cp = 0x1E3A, .cps = .{ 0x6C, 0x331, 0x0 } },
    .{ .cp = 0x1E3B, .cps = .{ 0x6C, 0x331, 0x0 } },
    .{ .cp = 0x1E3C, .cps = .{ 0x6C, 0x32D, 0x0 } },
    .{ .cp = 0x1E3D, .cps = .{ 0x6C, 0x32D, 0x0 } },
    .{ .cp = 0x1E3E, .cps = .{ 0x6D, 0x301, 0x0 } },
    .{ .cp = 0x1E3F, .cps = .{ 0x6D, 0x301, 0x0 } },
    .{ .cp = 0x1E40, .cps = .{ 0x6D, 0x307, 0x0 } },
    .{ .cp = 0x1E41, .cps = .{ 0x6D, 0x307, 0x0 } },
    .{ .cp = 0x1E42, .cps = .{ 0x6D, 0x323, 0x0 } },
    .{ .cp = 0x1E43, .cps = .{ 0x6D, 0x323, 0x0 } },
    .{ .cp = 0x1E44, .cps = .{ 0x6E, 0x307, 0x0 } },
    .{ .cp = 0x1E45, .cps = .{ 0x6E, 0x307, 0x0 } },
    .{ .cp = 0x1E46, .cps = .{ 0x6E, 0x323, 0x0 } },
    .{ .cp = 0x1E47, .cps = .{ 0x6E, 0x323, 0x0 } },
    .{ .cp = 0x1E48, .cps = .{ 0x6E, 0x331, 0x0 } },
    .{ .cp = 0x1E49, .cps = .{ 0x6E, 0x331, 0x0 } },
    .{ .cp = 0x1E4A, .cps = .{ 0x6E, 0x32D, 0x0 } },
    .{ .cp = 0x1E4B, .cps = .{ 0x6E, 0x32D, 0x0 } },
    .{ .cp = 0x1E4C, .cps = .{ 0x6F, 0x303, 0x301 } },
    .{ .cp = 0x1E4D, .cps = .{ 0x6F, 0x303, 0x301 } },
    .{ .cp = 0x1E4E, .cps = .{ 0x6F, 0x303, 0x308 } },
    .{ .cp = 0x1E4F, .cps = .{ 0x6F, 0x303, 0x308 } },
    .{ .cp = 0x1E50, .cps = .{ 0x6F, 0x304, 0x300 } },
    .{ .cp = 0x1E51, .cps = .{ 0x6F, 0x304, 0x300 } },
    .{ .cp = 0x1E52, .cps = .{ 0x6F, 0x304, 0x301 } },
    .{ .cp = 0x1E53, .cps = .{ 0x6F, 0x304, 0x301 } },
    .{ .cp = 0x1E54, .cps = .{ 0x70, 0x301, 0x0 } },
    .{ .cp = 0x1E55, .cps = .{ 0x70, 0x301, 0x0 } },
    .{ .cp = 0x1E56, .cps = .{ 0x70, 0x307, 0x0 } },
    .{ .cp = 0x1E57, .cps = .{ 0x70, 0x307, 0x0 } },
    .{ .cp = 0x1E58, .cps = .{ 0x72, 0x307, 0x0 } },
    .{ .cp = 0x1E59, .cps = .{ 0x72, 0x307, 0x0 } },
    .{ .cp = 0x1E5A, .cps = .{ 0x72, 0x323, 0x0 } },
    .{ .cp = 0x1E5B, .cps = .{ 0x72, 0x323, 0x0 } },
    .{ .cp = 0x1E5C, .cps = .{ 0x72, 0x323, 0x304 } },
    .{ .cp = 0x1E5D, .cps = .{ 0x72, 0x323, 0x304 } },
    .{ .cp = 0x1E5E, .cps = .{ 0x72, 0x331, 0x0 } },
    .{ .cp = 0x1E5F, .cps = .{ 0x72, 0x331, 0x0 } },
    .{ .cp = 0x1E60, .cps = .{ 0x73, 0x307, 0x0 } },
    .{ .cp = 0x1E61, .cps = .{ 0x73, 0x307, 0x0 } },
    .{ .cp = 0x1E62, .cps = .{ 0x73, 0x323, 0x0 } },
    .{ .cp = 0x1E63, .cps = .{ 0x73, 0x323, 0x0 } },
    .{ .cp = 0x1E64, .cps = .{ 0x73, 0x301, 0x307 } },
    .{ .cp = 0x1E65, .cps = .{ 0x73, 0x301, 0x307 } },
    .{ .cp = 0x1E66, .cps = .{ 0x73, 0x30C, 0x307 } },
    .{ .cp = 0x1E67, .cps = .{ 0x73, 0x30C, 0x307 } },
    .{ .cp = 0x1E68, .cps = .{ 0x73, 0x323, 0x307 } },
    .{ .cp = 0x1E69, .cps = .{ 0x73, 0x323, 0x307 } },
    .{ .cp = 0x1E6A, .cps = .{ 0x74, 0x307, 0x0 } },
    .{ .cp = 0x1E6B, .cps = .{ 0x74, 0x307, 0x0 } },
    .{ .cp = 0x1E6C, .cps = .{ 0x74, 0x323, 0x0 } },
    .{ .cp = 0x1E6D, .cps = .{ 0x74, 0x323, 0x0 } },
    .{ .cp = 0x1E6E, .cps = .{ 0x74, 0x331, 0x0 } },
    .{ .cp = 0x1E6F, .cps = .{ 0x74, 0x331, 0x0 } },
    .{ .cp = 0x1E70, .cps = .{ 0x74, 0x32D, 0x0 } },
    .{ .cp = 0x1E71, .cps = .{ 0x74, 0x32D, 0x0 } },
    .{ .cp = 0x1E72, .cps = .{ 0x75, 0x324, 0x0 } },
    .{ .cp = 0x1E73, .cps = .{ 0x75, 0x324, 0x0 } },
    .{ .cp = 0x1E74, .cps = .{ 0x75, 0x330, 0x0 } },
    .{ .cp = 0x1E75, .cps = .{ 0x75, 0x330, 0x0 } },
    .{ .cp = 0x1E76, .cps = .{ 0x75, 0x32D, 0x0 } },
    .{ .cp = 0x1E77, .cps = .{ 0x75, 0x32D, 0x0 } },
    .{ .cp = 0x1E78, .cps = .{ 0x75, 0x303, 0x301 } },
    .{ .cp = 0x1E79, .cps = .{ 0x75, 0x303, 0x301 } },
    .{ .cp = 0x1E7A, .cps = .{ 0x75, 0x304, 0x308 } },
    .{ .cp = 0x1E7B, .cps = .{ 0x75, 0x304, 0x308 } },
    .{ .cp = 0x1E7C, .cps = .{ 0x76, 0x303, 0x0 } },
    .{ .cp = 0x1E7D, .cps = .{ 0x76, 0x303, 0x0 } },
    .{ .cp = 0x1E7E, .cps = .{ 0x76, 0x323, 0x0 } },
    .{ .cp = 0x1E7F, .cps = .{ 0x76, 0x323, 0x0 } },
    .{ .cp = 0x1E80, .cps = .{ 0x77, 0x300, 0x0 } },
    .{ .cp = 0x1E81, .cps = .{ 0x77, 0x300, 0x0 } },
    .{ .cp = 0x1E82, .cps = .{ 0x77, 0x301, 0x0 } },
    .{ .cp = 0x1E83, .cps = .{ 0x77, 0x301, 0x0 } },
    .{ .cp = 0x1E84, .cps = .{ 0x77, 0x308, 0x0 } },
    .{ .cp = 0x1E85, .cps = .{ 0x77, 0x308, 0x0 } },
    .{ .cp = 0x1E86, .cps = .{ 0x77, 0x307, 0x0 } },
    .{ .cp = 0x1E87, .cps = .{ 0x77, 0x307, 0x0 } },
    .{ .cp = 0x1E88, .cps = .{ 0x77, 0x323, 0x0 } },
    .{ .cp = 0x1E89, .cps = .{ 0x77, 0x323, 0x0 } },
    .{ .cp = 0x1E8A, .cps = .{ 0x78, 0x307, 0x0 } },
    .{ .cp = 0x1E8B, .cps = .{ 0x78, 0x307, 0x0 } },
    .{ .cp = 0x1E8C, .cps = .{ 0x78, 0x308, 0x0 } },
    .{ .cp = 0x1E8D, .cps = .{ 0x78, 0x308, 0x0 } },
    .{ .cp = 0x1E8E, .cps = .{ 0x79, 0x307, 0x0 } },
    .{ .cp = 0x1E8F, .cps = .{ 0x79, 0x307, 0x0 } },
    .{ .cp = 0x1E90, .cps = .{ 0x7A, 0x302, 0x0 } },
    .{ .cp = 0x1E91, .cps = .{ 0x7A, 0x302, 0x0 } },
    .{ .cp = 0x1E92, .cps = .{ 0x7A, 0x323, 0x0 } },
    .{ .cp = 0x1E93, .cps = .{ 0x7A, 0x323, 0x0 } },
    .{ .cp = 0x1E94, .cps = .{ 0x7A, 0x331, 0x0 } },
    .{ .cp = 0x1E95, .cps = .{ 0x7A, 0x331, 0x0 } },
    .{ .cp = 0x1E96, .cps = .{ 0x68, 0x331, 0x0 } },
    .{ .cp = 0x1E97, .cps = .{ 0x74, 0x308, 0x0 } },
    .{ .cp = 0x1E98, .cps = .{ 0x77, 0x30A, 0x0 } },
    .{ .cp = 0x1E99, .cps = .{ 0x79, 0x30A, 0x0 } },
    .{ .cp = 0x1EA0, .cps = .{ 0x61, 0x323, 0x0 } },
    .{ .cp = 0x1EA1, .cps = .{ 0x61, 0x323, 0x0 } },
    .{ .cp = 0x1EA2, .cps = .{ 0x61, 0x309, 0x0 } },
    .{ .cp = 0x1EA3, .cps = .{ 0x61, 0x309, 0x0 } },
    .{ .cp = 0x1EA4, .cps = .{ 0x61, 0x302, 0x301 } },
    .{ .cp = 0x1EA5, .cps = .{ 0x61, 0x302, 0x301 } },
    .{ .cp = 0x1EA6, .cps = .{ 0x61, 0x302, 0x300 } },
    .{ .cp = 0x1EA7, .cps = .{ 0x61, 0x302, 0x300 } },
    .{ .cp = 0x1EA8, .cps = .{ 0x61, 0x302, 0x309 } },
    .{ .cp = 0x1EA9, .cps = .{ 0x61, 0x302, 0x309 } },
    .{ .cp = 0x1EAA, .cps = .{ 0x61, 0x302, 0x303 } },
    .{ .cp = 0x1EAB, .cps = .{ 0x61, 0x302, 0x303 } },
    .{ .cp = 0x1EAC, .cps = .{ 0x61, 0x323, 0x302 } },
    .{ .cp = 0x1EAD, .cps = .{ 0x61, 0x323, 0x302 } },
    .{ .cp = 0x1EAE, .cps = .{ 0x61, 0x306, 0x301 } },
    .{ .cp = 0x1EAF, .cps = .{ 0x61, 0x306, 0x301 } },
    .{ .cp = 0x1EB0, .cps = .{ 0x61, 0x306, 0x300 } },
    .{ .cp = 0x1EB1, .cps = .{ 0x61, 0x306, 0x300 } },
    .{ .cp = 0x1EB2, .cps = .{ 0x61, 0x306, 0x309 } },
    .{ .cp = 0x1EB3, .cps = .{ 0x61, 0x306, 0x309 } },
    .{ .cp = 0x1EB4, .cps = .{ 0x61, 0x306, 0x303 } },
    .{ .cp = 0x1EB5, .cps = .{ 0x61, 0x306, 0x303 } },
    .{ .cp = 0x1EB6, .cps = .{ 0x61, 0x323, 0x306 } },
    .{ .cp = 0x1EB7, .cps = .{ 0x61, 0x323, 0x306 } },
    .{ .cp = 0x1EB8, .cps = .{ 0x65, 0x323, 0x0 } },
    .{ .cp = 0x1EB9, .cps = .{ 0x65, 0x323, 0x0 } },
    .{ .cp = 0x1EBA, .cps = .{ 0x65, 0x309, 0x0 } },
    .{ .cp = 0x1EBB, .cps = .{ 0x65, 0x309, 0x0 } },
    .{ .cp = 0x1EBC, .cps = .{ 0x65, 0x303, 0x0 } },
    .{ .cp = 0x1EBD, .cps = .{ 0x65, 0x303, 0x0 } },
    .{ .cp = 0x1EBE, .cps = .{ 0x65, 0x302, 0x301 } },
    .{ .cp = 0x1EBF, .cps = .{ 0x65, 0x302, 0x301 } },
    .{ .cp = 0x1EC0, .cps = .{ 0x65, 0x302, 0x300 } },
    .{ .cp = 0x1EC1, .cps = .{ 0x65, 0x302, 0x300 } },
    .{ .cp = 0x1EC2, .cps = .{ 0x65, 0x302, 0x309 } },
    .{ .cp = 0x1EC3, .cps = .{ 0x65, 0x302, 0x309 } },
    .{ .cp = 0x1EC4, .cps = .{ 0x65, 0x302, 0x303 } },
    .{ .cp = 0x1EC5, .cps = .{ 0x65, 0x302, 0x303 } },
    .{ .cp = 0x1EC6, .cps = .{ 0x65, 0x323, 0x302 } },
    .{ .cp = 0x1EC7, .cps = .{ 0x65, 0x323, 0x302 } },
    .{ .cp = 0x1EC8, .cps = .{ 0x69, 0x309, 0x0 } },
    .{ .cp = 0x1EC9, .cps = .{ 0x69, 0x309, 0x0 } },
    .{ .cp = 0x1ECA, .cps = .{ 0x69, 0x323, 0x0 } },
    .{ .cp = 0x1ECB, .cps = .{ 0x69, 0x323, 0x0 } },
    .{ .cp = 0x1ECC, .cps = .{ 0x6F, 0x323, 0x0 } },
    .{ .cp = 0x1ECD, .cps = .{ 0x6F, 0x323, 0x0 } },
    .{ .cp = 0x1ECE, .cps = .{ 0x6F, 0x309, 0x0 } },
    .{ .cp = 0x1ECF, .cps = .{ 0x6F, 0x309, 0x0 } },
    .{ .cp = 0x1ED0, .cps = .{ 0x6F, 0x302, 0x301 } },
    .{ .cp = 0x1ED1, .cps = .{ 0x6F, 0x302, 0x301 } },
    .{ .cp = 0x1ED2, .cps = .{ 0x6F, 0x302, 0x300 } },
    .{ .cp = 0x1ED3, .cps = .{ 0x6F, 0x302, 0x300 } },
    .{ .cp = 0x1ED4, .cps = .{ 0x6F, 0x302, 0x309 } },
    .{ .cp = 0x1ED5, .cps = .{ 0x6F, 0x302, 0x309 } },
    .{ .cp = 0x1ED6, .cps = .{ 0x6F, 0x302, 0x303 } },
    .{ .cp = 0x1ED7, .cps = .{ 0x6F, 0x302, 0x303 } },
    .{ .cp = 0x1ED8, .cps = .{ 0x6F, 0x323, 0x302 } },
    .{ .cp = 0x1ED9, .cps = .{ 0x6F, 0x323, 0x302 } },
    .{ .cp = 0x1EDA, .cps = .{ 0x6F, 0x31B, 0x301 } },
    .{ .cp = 0x1EDB, .cps = .{ 0x6F, 0x31B, 0x301 } },
    .{ .cp = 0x1EDC, .cps = .{ 0x6F, 0x31B, 0x300 } },
    .{ .cp = 0x1EDD, .cps = .{ 0x6F, 0x31B, 0x300 } },
    .{ .cp = 0x1EDE, .cps = .{ 0x6F, 0x31B, 0x309 } },
    .{ .cp = 0x1EDF, .cps = .{ 0x6F, 0x31B, 0x309 } },
    .{ .cp = 0x1EE0, .cps = .{ 0x6F, 0x31B, 0x303 } },
    .{ .cp = 0x1EE1, .cps = .{ 0x6F, 0x31B, 0x303 } },
    .{ .cp = 0x1EE2, .cps = .{ 0x6F, 0x31B, 0x323 } },
    .{ .cp = 0x1EE3, .cps = .{ 0x6F, 0x31B, 0x323 } },
    .{ .cp = 0x1EE4, .cps = .{ 0x75, 0x323, 0x0 } },
    .{ .cp = 0x1EE5, .cps = .{ 0x75, 0x323, 0x0 } },
    .{ .cp = 0x1EE6, .cps = .{ 0x75, 0x309, 0x0 } },
    .{ .cp = 0x1EE7, .cps = .{ 0x75, 0x309, 0x0 } },
    .{ .cp = 0x1EE8, .cps = .{ 0x75, 0x31B, 0x301 } },
    .{ .cp = 0x1EE9, .cps = .{ 0x75, 0x31B, 0x301 } },
    .{ .cp = 0x1EEA, .cps = .{ 0x75, 0x31B, 0x300 } },
    .{ .cp = 0x1EEB, .cps = .{ 0x75, 0x31B, 0x300 } },
    .{ .cp = 0x1EEC, .cps = .{ 0x75, 0x31B, 0x309 } },
    .{ .cp = 0x1EED, .cps = .{ 0x75, 0x31B, 0x309 } },
    .{ .cp = 0x1EEE, .cps = .{ 0x75, 0x31B, 0x303 } },
    .{ .cp = 0x1EEF, .cps = .{ 0x75, 0x31B, 0x303 } },
    .{ .cp = 0x1EF0, .cps = .{ 0x75, 0x31B, 0x323 } },
    .{ .cp = 0x1EF1, .cps = .{ 0x75, 0x31B, 0x323 } },
    .{ .cp = 0x1EF2, .cps = .{ 0x79, 0x300, 0x0 } },
    .{ .cp = 0x1EF3, .cps = .{ 0x79, 0x300, 0x0 } },
    .{ .cp = 0x1EF4, .cps = .{ 0x79, 0x323, 0x0 } },
    .{ .cp = 0x1EF5, .cps = .{ 0x79, 0x323, 0x0 } },
    .{ .cp = 0x1EF6, .cps = .{ 0x79, 0x309, 0x0 } },
    .{ .cp = 0x1EF7, .cps = .{ 0x79, 0x309, 0x0 } },
    .{ .cp = 0x1EF8, .cps = .{ 0x79, 0x303, 0x0 } },
    .{ .cp = 0x1EF9, .cps = .{ 0x79, 0x303, 0x0 } },
};

fn appendLowerNfd(a: Allocator, out: *std.ArrayList(u21), cp: u21) Error!void {
    if (cp >= 'A' and cp <= 'Z') return out.append(a, cp + 32);
    if (cp == 0x358) return out.append(a, 'o'); // `'͘' -> 'o'`
    if (cp == 0x207F) { // `'ⁿ' -> 'nn'`
        try out.append(a, 'n');
        return out.append(a, 'n');
    }
    for (nfd_rows) |row| if (row.cp == cp) {
        for (row.cps) |c| if (c != 0) try out.append(a, c);
        return;
    };
    return out.append(a, cp);
}

/// `tailo_text.syllable` (`:19-28`) on one `SYL` match: a trailing digit is the tone; else the first tone mark; the
/// base is the `a`-`z` letters; an empty base is no syllable; no tone means 4 on a checked syllable (p t k h), 1 else.
fn syllableOf(a: Allocator, s: []const u21) Error!?[]const u8 {
    var end = s.len;
    var digit: u8 = 0;
    if (end > 0 and s[end - 1] >= '1' and s[end - 1] <= '9') {
        digit = @intCast(s[end - 1]);
        end -= 1;
    }
    var tone: u8 = 0;
    var base: std.ArrayList(u8) = .empty;
    defer base.deinit(a);
    for (s[0..end]) |cp| {
        if (cp >= 'a' and cp <= 'z') {
            try base.append(a, @intCast(cp));
        } else if (tone == 0) {
            tone = switch (cp) {
                0x301 => '2',
                0x300 => '3',
                0x302 => '5',
                0x30C => '6',
                0x304 => '7',
                0x30D => '8',
                0x30B => '9',
                else => 0,
            };
        }
    }
    if (base.items.len == 0) return null;
    if (digit != 0) {
        tone = digit;
    } else if (tone == 0) {
        const last = base.items[base.items.len - 1];
        tone = if (last == 'p' or last == 't' or last == 'k' or last == 'h') '4' else '1';
    }
    try base.append(a, tone);
    return try base.toOwnedSlice(a);
}

/// `accent_region.norm` (`:28-37`): one ASCII syllable with a tone digit, rewritten to one the phone set can say.
fn norm(a: Allocator, s: []const u8) Error!?[]const u8 {
    if (s.len < 2) return null;
    const tone = s[s.len - 1];
    if (tone < '0' or tone > '9') return null;
    for (s[0 .. s.len - 1]) |c| if (c < 'a' or c > 'z') return null;
    var b1: [64]u8 = undefined;
    var b2: [64]u8 = undefined;
    var cur: []const u8 = s[0 .. s.len - 1];
    cur = sub(&b1, cur, "ere", "ue", null) orelse return null;
    cur = sub(&b2, cur, "ir", "u", null) orelse return null;
    cur = sub(&b1, cur, "er", "e", null) orelse return null;
    cur = sub(&b2, cur, "ee", "e", null) orelse return null;
    cur = sub(&b1, cur, "or", "o", 'r') orelse return null;
    if (cur.len + 1 > b2.len) return null;
    @memcpy(b2[0..cur.len], cur);
    b2[cur.len] = if (tone == '6') '7' else tone;
    const out = b2[0 .. cur.len + 1];
    if (tw.phones(out, false) == null) return null;
    return try a.dupe(u8, out);
}

/// One left-to-right pass of `re.sub(needle, rep, src)`; `avoid` is the `(?!avoid)` of `or(?!r)`.
fn sub(dst: []u8, src: []const u8, needle: []const u8, rep: []const u8, avoid: ?u8) ?[]const u8 {
    var n: usize = 0;
    var i: usize = 0;
    while (i < src.len) {
        const match = i + needle.len <= src.len and std.mem.eql(u8, src[i..][0..needle.len], needle) and
            !(avoid != null and i + needle.len < src.len and src[i + needle.len] == avoid.?);
        if (match) {
            if (n + rep.len > dst.len) return null;
            @memcpy(dst[n..][0..rep.len], rep);
            n += rep.len;
            i += needle.len;
        } else {
            if (n == dst.len) return null;
            dst[n] = src[i];
            n += 1;
            i += 1;
        }
    }
    return dst[0..n];
}

test "tts_bluemagpie_v2 ods: `accent_region.norm` rewrites one tone-digit syllable and drops the rest" {
    const cases = [_]struct { in: []const u8, out: ?[]const u8 }{
        .{ .in = "peh8", .out = "peh8" },
        .{ .in = "peh6", .out = "peh7" }, // tone 6 -> 7
        .{ .in = "tere2", .out = "tue2" }, // ere -> ue
        .{ .in = "tir2", .out = "tu2" }, // ir -> u
        .{ .in = "ter2", .out = "te2" }, // er -> e
        .{ .in = "tee2", .out = "te2" }, // ee -> e
        .{ .in = "tor2", .out = "to2" }, // or -> o
        .{ .in = "torr2", .out = null }, // or(?!r): the second r stops the rewrite, and the phone set has no `torr`
        .{ .in = "pueh4", .out = "pueh4" },
        .{ .in = "xyz", .out = null },
        .{ .in = "peh", .out = null }, // no tone digit
        .{ .in = "", .out = null },
    };
    for (cases) |c| {
        const got = try norm(std.testing.allocator, c.in);
        if (c.out) |want| {
            defer std.testing.allocator.free(got.?);
            try std.testing.expectEqualStrings(want, got.?);
        } else {
            try std.testing.expect(got == null);
        }
    }
}

test "tts_bluemagpie_v2 ods: a real cell's tone shall be read as tailo_text.parse reads it" {
    // The reference's own answers on the dictionary's cells (`tailo_text.parse`), and the `norm` step after them.
    const cases = [_]struct { in: []const u8, parsed: ?[]const u8, normed: ?[]const u8 }{
        .{ .in = "pueh", .parsed = "pueh4", .normed = "pueh4" },
        .{ .in = "to", .parsed = "to1", .normed = "to1" },
        .{ .in = "tsiǔnn", .parsed = "tsiunn6", .normed = "tsiunn7" },
        .{ .in = "tsiūnn", .parsed = "tsiunn7", .normed = "tsiunn7" },
        .{ .in = "tshiǔnn", .parsed = "tshiunn6", .normed = "tshiunn7" },
        .{ .in = "tshuì", .parsed = "tshui3", .normed = "tshui3" },
        .{ .in = "mo͘", .parsed = "moo1", .normed = "moo1" },
        .{ .in = "tor", .parsed = "tor1", .normed = "to1" },
        .{ .in = "peh8", .parsed = "peh8", .normed = "peh8" },
        .{ .in = "pueh / pueh8", .parsed = null, .normed = null }, // two syllables: the reference takes none
        .{ .in = "鹿港偏泉腔", .parsed = null, .normed = null },
        .{ .in = "", .parsed = null, .normed = null },
    };
    for (cases) |c| {
        const got = try cellSyllable(std.testing.allocator, c.in);
        defer if (got) |g| std.testing.allocator.free(g);
        if (c.parsed) |want| {
            try std.testing.expectEqualStrings(want, got.?);
            const n = try norm(std.testing.allocator, got.?);
            defer if (n) |nn| std.testing.allocator.free(nn);
            if (c.normed) |wn| try std.testing.expectEqualStrings(wn, n.?) else try std.testing.expect(n == null);
        } else try std.testing.expect(got == null);
    }
}

test "tts_bluemagpie_v2 ods: a cell value keeps the text before its comma and slash, trimmed" {
    try std.testing.expectEqualStrings("pueh4", valueOf(" pueh4, pueh8 "));
    try std.testing.expectEqualStrings("pueh4", valueOf("pueh4/pueh8"));
    try std.testing.expectEqualStrings("pueh4", valueOf("pueh4 , pueh8/pueh2"));
    try std.testing.expectEqualStrings("", valueOf("   "));
    try std.testing.expectEqualStrings("ke", firstTwo("ke1") catch unreachable); // `str(cell)[:2]`
    try std.testing.expectEqualStrings("臺北", firstTwo("臺北腔") catch unreachable);
    try std.testing.expectEqualStrings("八", firstTwo("八") catch unreachable);
}
