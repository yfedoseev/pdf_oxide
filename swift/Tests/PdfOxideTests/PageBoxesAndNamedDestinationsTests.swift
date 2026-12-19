// An open document reads each page's boundary boxes without an editor, and a
// builder registers the named destination a page's link names.
import Foundation
import XCTest

@testable import PdfOxide

final class PageBoxesAndNamedDestinationsTests: XCTestCase {
    private func built(linkTo name: String, register: Bool) throws -> [UInt8] {
        let b = try DocumentBuilder.create()
        let pg = try b.a4Page()
        try pg.font("Helvetica", 12).at(72, 720).text("Go to the start").linkNamed(name)
        try pg.done()
        if register { try b.namedDestination("start", page: 0) }
        return try b.build()
    }

    func testEveryPageBoxReadsAndDefaultsToTheMediaBox() throws {
        let doc = try Document.openFromBytes(try built(linkTo: "start", register: true))
        let media = try doc.mediaBox(0)
        XCTAssertGreaterThan(media.width, 0)
        XCTAssertGreaterThan(media.height, 0)
        let boxes = [
            try doc.cropBox(0), try doc.artBox(0), try doc.bleedBox(0), try doc.trimBox(0),
        ]
        for box in boxes {
            XCTAssertEqual(
                [box.x, box.y, box.width, box.height],
                [media.x, media.y, media.width, media.height])
        }
        XCTAssertThrowsError(try doc.mediaBox(99))
    }

    func testANamedLinkNeedsItsRegisteredDestination() throws {
        let bytes = try built(linkTo: "start", register: true)
        XCTAssertNotNil(String(decoding: bytes, as: UTF8.self).range(of: "/Dests"))
        XCTAssertThrowsError(try built(linkTo: "nowhere", register: false))
    }
}
