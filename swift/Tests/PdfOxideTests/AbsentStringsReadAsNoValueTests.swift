// A value the document does not have is read as no value, not as an error:
// the C ABI returns null with code 0 for an absent string, and a link
// annotation has no /Contents and no /T.
import Foundation
import XCTest

@testable import PdfOxide

final class AbsentStringsReadAsNoValueTests: XCTestCase {
    private func pageWithALink() throws -> [UInt8] {
        let b = try DocumentBuilder.create()
        let pg = try b.a4Page()
        try pg.font("Helvetica", 12).at(72, 720).text("A link").linkUrl("https://example.com/")
        try pg.done()
        return try b.build()
    }

    func testALinkWithoutContentsOrAuthorReadsAsNoValue() throws {
        let doc = try Document.openFromBytes(try pageWithALink())
        let annotations = try doc.pageAnnotations(0)
        XCTAssertEqual(annotations.count, 1)
        XCTAssertNil(annotations.first?.content)
        XCTAssertNil(annotations.first?.author)
        let extras = try doc.annotationExtras(0, index: 0)
        XCTAssertNil(extras.iconName)
    }
}
