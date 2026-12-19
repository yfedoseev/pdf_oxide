// Structured diagnostics as native records.
//
// The C ABI hands warnings across as a JSON array because JSON is the right
// WIRE format — it is the frozen contract, and fields can be added without
// touching a C signature. It is the wrong API format: returning the string
// would push the parsing burden onto every Swift application.
//
// The release-safety property is the unknown category. Rust's WarningCategory
// is #[non_exhaustive] and gains variants in minor releases, so `category` is a
// String and not an enum — a `String`-raw-value enum makes Decodable synthesis
// FAIL TO DECODE the first unseen token, which is exactly the minor-release
// breakage this issue exists to prevent.
//
// These drive PdfWarning.parseList directly rather than a live document, so
// they need no native library and can feed a category that does not exist yet.

import XCTest
@testable import PdfOxide

final class StructuredWarningTests: XCTestCase {
    /// The one that matters.
    func testUnknownWarningCategoryDeserialises() throws {
        let raw = #"""
            [{"category":"a_category_from_a_future_release",
              "page":3,
              "message":"something new happened",
              "spec_section":"9.9.9"}]
            """#

        let got = try PdfWarning.parseList(raw)

        XCTAssertEqual(got.count, 1)
        XCTAssertEqual(got[0].category, "a_category_from_a_future_release")
        XCTAssertEqual(got[0].page, 3)
    }

    func testReturnsRecordsNotAString() throws {
        let raw = #"""
            [{"category":"spec_violation",
              "page":0,
              "message":"SPEC VIOLATION: No newline after stream keyword",
              "spec_section":"7.3.8.1"}]
            """#

        let w = try XCTUnwrap(try PdfWarning.parseList(raw).first)

        XCTAssertEqual(w.category, PdfWarning.Category.specViolation)
        XCTAssertEqual(w.page, 0)
        XCTAssertEqual(w.specSection, "7.3.8.1")
        XCTAssertFalse(w.isDocumentScoped)
    }

    /// The wire is snake_case and the API is Swift-cased. Without the
    /// `CodingKeys` mapping this decodes to nil and nothing else notices.
    func testSpecSectionIsMappedFromSnakeCase() throws {
        let raw = #"[{"category":"font","page":1,"message":"m","spec_section":"9.6.6"}]"#

        let w = try XCTUnwrap(try PdfWarning.parseList(raw).first)

        XCTAssertEqual(w.specSection, "9.6.6")
    }

    /// nil and 0 are different answers: a document-scoped warning (xref
    /// recovery, trailer parse) has no page at all.
    func testDocumentScopedWarningHasNoPage() throws {
        let raw = #"""
            [{"category":"xref_recovery",
              "page":null,
              "message":"Xref table corrupt; reconstructing",
              "spec_section":null}]
            """#

        let w = try XCTUnwrap(try PdfWarning.parseList(raw).first)

        XCTAssertNil(w.page)
        XCTAssertNil(w.specSection)
        XCTAssertTrue(w.isDocumentScoped)
    }

    /// A clean document is the common case. Every "nothing to report" shape
    /// must be an empty array, or callers learn to `try?` and stop noticing
    /// the real failures.
    func testNoWarningsIsNotAnError() throws {
        for raw in ["", "[]", "null"] {
            XCTAssertEqual(try PdfWarning.parseList(raw).count, 0, "for \(raw)")
        }
    }

    /// Forward compatibility in the other direction: new FIELDS are ignored.
    func testUnknownFieldsAreIgnored() throws {
        let raw = #"""
            [{"category":"font","page":1,"message":"m","spec_section":null,
              "severity":"advisory","introduced_in":"0.4.0"}]
            """#

        let w = try XCTUnwrap(try PdfWarning.parseList(raw).first)

        XCTAssertEqual(w.category, PdfWarning.Category.font)
        XCTAssertEqual(w.page, 1)
    }

    /// Without this, every permissive case above could be satisfied by a parse
    /// that never fails and returns nothing.
    func testMalformedPayloadThrows() {
        XCTAssertThrowsError(try PdfWarning.parseList(#"[{"category":"#))
        XCTAssertThrowsError(try PdfWarning.parseList(#"{"category":"font"}"#))
    }

    func testMultipleWarningsKeepOrderAndPages() throws {
        let raw = #"""
            [{"category":"type3_font","page":0,"message":"a","spec_section":null},
             {"category":"encryption","page":2,"message":"b","spec_section":null},
             {"category":"font","page":null,"message":"c","spec_section":null}]
            """#

        let got = try PdfWarning.parseList(raw)

        XCTAssertEqual(got.map(\.message), ["a", "b", "c"])
        XCTAssertEqual(got[1].page, 2)
        XCTAssertNil(got[2].page)
    }

    /// Log output must not invent a page for a warning that has none.
    func testDescriptionOmitsThePageWhenThereIsNone() {
        let paged = PdfWarning(category: "font", page: 4, message: "m", specSection: nil)
        let scoped = PdfWarning(
            category: "xref_recovery", page: nil, message: "m", specSection: nil)

        XCTAssertTrue(paged.description.contains("p4"))
        XCTAssertEqual(scoped.description, "[xref_recovery] m")
    }
}
