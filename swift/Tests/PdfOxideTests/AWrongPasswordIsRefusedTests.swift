// openWithPassword refuses a password that opens the document with neither
// its user nor its owner password: PdfOxideError with code 1, never a
// document that is still locked.
import Foundation
import XCTest

@testable import PdfOxide

final class AWrongPasswordIsRefusedTests: XCTestCase {
    private var locked: String {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent("tests/fixtures/password_locked.pdf").path
    }

    func testAWrongPasswordThrowsCodeOne() {
        XCTAssertThrowsError(try Document.openWithPassword(locked, password: "wrong")) { error in
            XCTAssertEqual((error as? PdfOxideError)?.code, 1)
        }
    }

    func testTheUserPasswordOpensTheDocument() throws {
        let doc = try Document.openWithPassword(locked, password: "user-secret")
        XCTAssertTrue(try doc.extractText(0).contains("Behind a password"))
    }
}
