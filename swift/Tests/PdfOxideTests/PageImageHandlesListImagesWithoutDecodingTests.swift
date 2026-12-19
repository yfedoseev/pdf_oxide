// The images a page paints are listed with their size and placement without
// decoding them. Surface only: the reading is tested in Rust.
import Foundation
import XCTest

@testable import PdfOxide

final class PageImageHandlesListImagesWithoutDecodingTests: XCTestCase {
    private var fixture: String {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent("tests/fixtures/image_placements.pdf").path
    }

    func testPageImageHandlesListThePaintedImages() throws {
        let doc = try Document.open(fixture)
        let got = try doc.pageImageHandles(0)
        XCTAssertEqual(got.count, 3)
        let first = got[0]
        XCTAssertEqual(first.width, 16)
        XCTAssertEqual(first.height, 16)
        XCTAssertEqual(first.colorspace, "DeviceGray")
        XCTAssertEqual(first.bitsPerComponent, 8)
        XCTAssertEqual(first.matrix, [200, 0, 0, 100, 50, 60])
        XCTAssertEqual(
            [first.bbox.x, first.bbox.y, first.bbox.width, first.bbox.height], [50, 60, 200, 100])
        XCTAssertEqual(got[1].rotation, 90)
        XCTAssertFalse(first.isInline)
        XCTAssertTrue(got[2].isInline)
        XCTAssertThrowsError(try doc.pageImageHandles(9))
    }
}
