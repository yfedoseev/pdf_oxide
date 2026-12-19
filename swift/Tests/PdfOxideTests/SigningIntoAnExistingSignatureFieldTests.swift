// A document prepared for signing is signed into its own empty signature
// field by name; a field the document does not have throws PdfOxideError.
import Foundation
import XCTest

@testable import PdfOxide

final class SigningIntoAnExistingSignatureFieldTests: XCTestCase {
    private func fixture(_ name: String) throws -> [UInt8] {
        let url = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent("tests/fixtures/\(name)")
        return [UInt8](try Data(contentsOf: url))
    }

    func testSigningIntoTheNamedFieldRoundTrips() throws {
        let cert = try Certificate.loadFromBytes(fixture("test_signing.p12"), password: "testpass")
        let signed = try signBytesIntoField(
            fixture("empty_signature_field.pdf"), certificate: cert, fieldName: "Approval",
            reason: "Approved")
        let doc = try Document.openFromBytes(signed)
        XCTAssertEqual(try doc.signatureCount(), 1)
    }

    func testSigningIntoAFieldTheDocumentDoesNotHaveThrows() throws {
        let cert = try Certificate.loadFromBytes(fixture("test_signing.p12"), password: "testpass")
        XCTAssertThrowsError(
            try signBytesIntoField(
                fixture("empty_signature_field.pdf"), certificate: cert, fieldName: "Missing")
        ) { error in
            XCTAssertTrue(error is PdfOxideError)
        }
    }
}
