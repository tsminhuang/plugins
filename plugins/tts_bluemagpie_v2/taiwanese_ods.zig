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

const content_cap: u32 = 64 << 20;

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
        const text = try self.cell_text.toOwnedSlice(self.scratch);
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
            const syl = (try normalise(self.scratch, value)) orelse continue;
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

/// `accent_region.norm` (`:28-37`): one ASCII syllable with a tone digit, rewritten to one the phone set can say.
fn normalise(a: Allocator, s: []const u8) Error!?[]const u8 {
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
        const got = try normalise(std.testing.allocator, c.in);
        if (c.out) |want| {
            defer std.testing.allocator.free(got.?);
            try std.testing.expectEqualStrings(want, got.?);
        } else {
            try std.testing.expect(got == null);
        }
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
