//! Structured diagnostics as native records.
//!
//! Depends only on `std` — no `@cImport` — so the parser can be tested without
//! the C header, and can feed a category that does not exist yet.
const std = @import("std");
/// One structured diagnostic raised while a document was parsed.
///
/// The C ABI hands warnings across as a JSON array because JSON is the right
/// *wire* format — it is the frozen contract, and fields can be added without
/// touching a C signature. It is the wrong API format, so the parse happens
/// here rather than in every application.
///
/// `category` is a `[]const u8` and deliberately NOT an enum. The Rust
/// `WarningCategory` it mirrors is `#[non_exhaustive]` and gains variants in
/// minor releases; a Zig enum would make `std.json` fail to parse the first
/// token it had never seen. Compare against `warning_category` when you
/// recognise a token, and pass anything else through.
pub const Warning = struct {
    /// The snake_case token, e.g. `"spec_violation"`. An OPEN set.
    category: []const u8,
    /// The 0-based page index, or null for a document-scoped warning (xref
    /// recovery, trailer parse). null and 0 are different answers.
    page: ?u32 = null,
    /// Free-form message, matching the library's log output.
    message: []const u8,
    /// The ISO 32000-1 clause, e.g. `"7.3.8.1"`, or null.
    spec_section: ?[]const u8 = null,

    /// True when the warning belongs to the document rather than to a page.
    pub fn isDocumentScoped(self: Warning) bool {
        return self.page == null;
    }
};

/// Owned result of parsing the warning array. The records borrow from the parse
/// arena, so `deinit` invalidates them — copy anything that must outlive it.
pub const Warnings = struct {
    parsed: ?std.json.Parsed([]Warning) = null,

    /// The records. Empty when the document raised nothing.
    pub fn items(self: Warnings) []const Warning {
        return if (self.parsed) |p| p.value else &[_]Warning{};
    }

    pub fn deinit(self: Warnings) void {
        if (self.parsed) |p| p.deinit();
    }
};

/// The category tokens known when this binding was generated. The set is open:
/// treat an unlisted token as valid and pass it through.
pub const warning_category = struct {
    pub const spec_violation = "spec_violation";
    pub const to_unicode_missing = "to_unicode_missing";
    pub const xref_recovery = "xref_recovery";
    pub const operator_cap_exceeded = "operator_cap_exceeded";
    pub const type3_font = "type3_font";
    pub const eof_premature = "eof_premature";
    pub const encryption = "encryption";
    pub const font = "font";
};

/// Parse the C ABI's JSON array into records.
///
/// Every "nothing to report" shape yields an empty `Warnings` and not an error:
/// a clean document is the common case, and a caller who learns to swallow the
/// error stops noticing the real ones.
///
/// `ignore_unknown_fields` is what makes a future release's added FIELDS
/// harmless, just as `[]const u8` makes its added categories harmless.
pub fn parseWarnings(alloc: std.mem.Allocator, raw: []const u8) !Warnings {
    if (raw.len == 0 or std.mem.eql(u8, raw, "[]") or std.mem.eql(u8, raw, "null")) {
        return Warnings{};
    }
    const parsed = try std.json.parseFromSlice(
        []Warning,
        alloc,
        raw,
        // `alloc_always`: the callers free `raw` once this returns, so the
        // records must own their strings rather than slice into it.
        .{ .ignore_unknown_fields = true, .allocate = .alloc_always },
    );
    return Warnings{ .parsed = parsed };
}

// ── Tests ────────────────────────────────────────────────────────────────────
//
// The release-safety property is the unknown category. Rust's WarningCategory is
// #[non_exhaustive] and gains variants in minor releases, so `category` is a
// []const u8 and not an enum — a Zig enum would make std.json fail to parse the
// first unseen token, which is exactly the minor-release breakage this issue
// exists to prevent.
//
// These drive parseWarnings directly, so they need no native library and can
// feed a category that does not exist yet.

const testing = std.testing;

test "an unknown category parses verbatim" {
    const raw =
        \\[{"category":"a_category_from_a_future_release",
        \\  "page":3,
        \\  "message":"something new happened",
        \\  "spec_section":"9.9.9"}]
    ;
    const got = try parseWarnings(testing.allocator, raw);
    defer got.deinit();

    try testing.expectEqual(@as(usize, 1), got.items().len);
    try testing.expectEqualStrings("a_category_from_a_future_release", got.items()[0].category);
    try testing.expectEqual(@as(?u32, 3), got.items()[0].page);
}

test "parseWarnings returns records, not a string" {
    const raw =
        \\[{"category":"spec_violation",
        \\  "page":0,
        \\  "message":"SPEC VIOLATION: No newline after stream keyword",
        \\  "spec_section":"7.3.8.1"}]
    ;
    const got = try parseWarnings(testing.allocator, raw);
    defer got.deinit();

    const w = got.items()[0];
    try testing.expectEqualStrings(warning_category.spec_violation, w.category);
    try testing.expectEqual(@as(?u32, 0), w.page);
    try testing.expectEqualStrings("7.3.8.1", w.spec_section.?);
    try testing.expect(!w.isDocumentScoped());
}

// null and 0 are different answers: a document-scoped warning (xref recovery,
// trailer parse) has no page at all, which is why `page` is optional.
test "a document-scoped warning has no page" {
    const raw =
        \\[{"category":"xref_recovery","page":null,
        \\  "message":"Xref table corrupt; reconstructing","spec_section":null}]
    ;
    const got = try parseWarnings(testing.allocator, raw);
    defer got.deinit();

    const w = got.items()[0];
    try testing.expectEqual(@as(?u32, null), w.page);
    try testing.expect(w.spec_section == null);
    try testing.expect(w.isDocumentScoped());
}

// A clean document is the common case; every "nothing to report" shape must be
// an empty result, or callers learn to swallow the error.
test "every empty payload is no warnings, not an error" {
    for ([_][]const u8{ "", "[]", "null" }) |raw| {
        const got = try parseWarnings(testing.allocator, raw);
        defer got.deinit();
        try testing.expectEqual(@as(usize, 0), got.items().len);
    }
}

// Forward compatibility in the other direction: new FIELDS are ignored too.
test "unknown fields are ignored" {
    const raw =
        \\[{"category":"font","page":1,"message":"m","spec_section":null,
        \\  "severity":"advisory","introduced_in":"0.4.0"}]
    ;
    const got = try parseWarnings(testing.allocator, raw);
    defer got.deinit();

    try testing.expectEqualStrings(warning_category.font, got.items()[0].category);
    try testing.expectEqual(@as(?u32, 1), got.items()[0].page);
}

// Without this, every permissive case above could be satisfied by a parse that
// never fails and returns nothing.
test "a malformed payload is an error" {
    try testing.expectError(error.UnexpectedEndOfInput, parseWarnings(testing.allocator, "[{\"category\":"));
    try testing.expectError(error.UnexpectedToken, parseWarnings(testing.allocator, "{\"category\":\"font\"}"));
}

test "order and per-entry pages survive" {
    const raw =
        \\[{"category":"type3_font","page":0,"message":"a","spec_section":null},
        \\ {"category":"encryption","page":2,"message":"b","spec_section":null},
        \\ {"category":"font","page":null,"message":"c","spec_section":null}]
    ;
    const got = try parseWarnings(testing.allocator, raw);
    defer got.deinit();

    try testing.expectEqual(@as(usize, 3), got.items().len);
    try testing.expectEqualStrings("a", got.items()[0].message);
    try testing.expectEqualStrings("b", got.items()[1].message);
    try testing.expectEqualStrings("c", got.items()[2].message);
    try testing.expectEqual(@as(?u32, 2), got.items()[1].page);
    try testing.expectEqual(@as(?u32, null), got.items()[2].page);
}

// `structuredWarnings` frees the JSON it parsed as soon as `parseWarnings`
// returns. The records must therefore own their strings: `std.json` by default
// points unescaped strings back into the input, which left every category and
// message dangling in freed memory.
test "parsed warnings outlive the JSON they were parsed from" {
    const raw = try testing.allocator.dupe(u8,
        \\[{"category":"spec_violation","page":1,
        \\  "message":"a message long enough to be noticed","spec_section":"7.3.8.1"}]
    );
    const got = try parseWarnings(testing.allocator, raw);
    defer got.deinit();
    @memset(raw, 'x');
    testing.allocator.free(raw);

    const w = got.items()[0];
    try testing.expectEqualStrings(warning_category.spec_violation, w.category);
    try testing.expectEqualStrings("a message long enough to be noticed", w.message);
    try testing.expectEqualStrings("7.3.8.1", w.spec_section.?);
}
