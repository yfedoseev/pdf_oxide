// The core reads a string up to its first NUL. One with a NUL inside throws
// PdfOxideError with code 1: passed on, a password would be cut short (to
// nothing, when it starts with the NUL) and a path would name another file.
import Foundation
import XCTest

@testable import PdfOxide

final class StringsWithANulAreRefusedTests: XCTestCase {
    private func assertRefused<T>(
        _ call: @autoclosure () throws -> T, _ what: String, line: UInt = #line
    ) {
        XCTAssertThrowsError(try call(), what, line: line) { error in
            XCTAssertEqual((error as? PdfOxideError)?.code, 1, what, line: line)
        }
    }

    private func bytes() throws -> [UInt8] {
        try Pdf.fromText("private text").toBytes()
    }

    func testAnEncryptionPassword() throws {
        let editor = try DocumentEditor.openFromBytes(try bytes())
        assertRefused(
            try editor.saveEncryptedToBytes(userPassword: "\0secret", ownerPassword: "owner"),
            "user password")
        assertRefused(
            try editor.saveEncryptedToBytes(userPassword: "user", ownerPassword: "ow\0ner"),
            "owner password")
    }

    func testAPathAndNothingIsWritten() throws {
        let path = NSTemporaryDirectory() + "/nul_\(UUID().uuidString).pdf"
        let pdf = try Pdf.fromText("private text")
        assertRefused(try pdf.save(path + "\0.txt"), "save")
        assertRefused(try Document.open(path + "\0.txt"), "open")
        XCTAssertFalse(FileManager.default.fileExists(atPath: path))
    }

    func testTextAnOptionalStringAndAStringOfAnArray() throws {
        assertRefused(try Pdf.fromText("cut\0here"), "text")
        let builder = try DocumentBuilder.create()
        let page = try builder.letterPage()
        assertRefused(try page.text("cut\0here"), "page text")
        assertRefused(
            try page.textField("name", 10, 10, 50, 20, defaultValue: "a\0b"),
            "default value")
        assertRefused(try page.comboBox("name", 10, 10, 50, 20, options: ["a", "b\0c"]), "option")
        XCTAssertNoThrow(try page.textField("name", 10, 10, 50, 20))
        page.close()
        builder.close()
    }

    func testButNotBytesWhichHaveALength() throws {
        let doc = try Document.openFromBytes(try bytes() + Array("\n%\0\n".utf8))
        XCTAssertTrue(try doc.extractText(0).contains("private text"))
    }
}
