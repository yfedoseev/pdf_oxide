// A search match carries the box of each text run it touches and whether
// those boxes were measured; a PDF/X result lists its warnings and the rules
// it did not check. Surface only: the measuring is tested in Rust.
import Foundation
import XCTest

@testable import PdfOxide

final class SearchMatchesCarryTheirRunBoxesTests: XCTestCase {
    private func twoLines() throws -> Document {
        try Document.openFromBytes(try Pdf.fromText("One Two\nThree Four").toBytes())
    }

    func testAMatchAcrossTwoLinesHasABoxOnEachLine() throws {
        let hits = try twoLines().searchAll("Two Three", true)
        XCTAssertEqual(hits.count, 1)
        let m = try XCTUnwrap(hits.first)
        XCTAssertEqual(m.spanBoxes.count, 2)
        for b in m.spanBoxes {
            XCTAssertGreaterThan(b.width, 0)
            XCTAssertGreaterThanOrEqual(b.x, m.bbox.x - 0.01)
            XCTAssertLessThanOrEqual(b.x + b.width, m.bbox.x + m.bbox.width + 0.01)
        }
        XCTAssertTrue(m.bboxFromGlyphs)
    }

    func testAPdfXResultListsItsWarningsAndUncheckedRules() throws {
        let x = try twoLines().validatePdfX(2)
        _ = try x.warnings()
        let rules = try x.uncheckedRules()
        XCTAssertFalse(rules.isEmpty)
        XCTAssertTrue(rules.allSatisfy { !$0.isEmpty })
    }
}
