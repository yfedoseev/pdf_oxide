// A verdict call that cannot reach a verdict throws PdfOxideError with the
// C-ABI error code. It never returns false or -1 as if that were the answer.
import XCTest
@testable import PdfOxide

final class VerdictErrorsAreThrownTests: XCTestCase {
    /// A one-page PDF with the given extra catalog entries, page entries,
    /// trailer entries and extra objects (numbered from 4).
    private func syntheticPdf(
        catalog: String = "", page: String = "", trailer: String = "", extra: [String] = []
    ) -> [UInt8] {
        let objects =
            [
                "<< /Type /Catalog /Pages 2 0 R \(catalog) >>",
                "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] \(page) >>",
            ] + extra
        var out = "%PDF-1.7\n"
        var offsets: [Int] = []
        for (i, body) in objects.enumerated() {
            offsets.append(out.utf8.count)
            out += "\(i + 1) 0 obj\n\(body)\nendobj\n"
        }
        let xref = out.utf8.count
        out += "xref\n0 \(objects.count + 1)\n0000000000 65535 f \n"
        for offset in offsets { out += String(format: "%010d 00000 n \n", offset) }
        out += "trailer\n<< /Size \(objects.count + 1) /Root 1 0 R \(trailer) >>\n"
        out += "startxref\n\(xref)\n%%EOF\n"
        return Array(out.utf8)
    }

    /// A document encrypted with a security handler the library does not know.
    private func unknownHandlerPdf() -> [UInt8] {
        syntheticPdf(
            trailer: "/Encrypt 4 0 R /ID [<00112233445566778899aabbccddeeff>"
                + " <00112233445566778899aabbccddeeff>]",
            extra: ["<< /Filter /NoSuchHandler /V 1 /R 2 /O <00> /U <00> /P -4 >>"])
    }

    /// A document with one signature whose CMS blob does not parse.
    private func malformedSignaturePdf() -> [UInt8] {
        syntheticPdf(
            catalog: "/AcroForm << /Fields [4 0 R] /SigFlags 3 >>",
            page: "/Annots [4 0 R]",
            extra: [
                "<< /Type /Annot /Subtype /Widget /FT /Sig /T (Sig1) /Rect [0 0 0 0]"
                    + " /P 3 0 R /V 5 0 R >>",
                "<< /Type /Sig /Filter /Adobe.PPKLite /SubFilter /adbe.pkcs7.detached"
                    + " /ByteRange [0 10 20 10] /Contents <3082> >>",
            ])
    }

    func testAuthenticateThrowsWhenTheSecurityHandlerIsUnknown() throws {
        let doc = try Document.openFromBytes(unknownHandlerPdf())
        XCTAssertThrowsError(try doc.authenticate("password")) { error in
            XCTAssertNotEqual((error as? PdfOxideError)?.code ?? 0, 0)
        }
    }

    func testAuthenticateOnAnUnencryptedDocumentReturnsTrue() throws {
        let doc = try Document.openFromBytes(syntheticPdf())
        XCTAssertTrue(try doc.authenticate(""))
    }

    func testSignatureVerifyThrowsWhenTheSignatureDoesNotParse() throws {
        let doc = try Document.openFromBytes(malformedSignaturePdf())
        guard let sig = try doc.signature(0) else { return XCTFail("the signature is present") }
        XCTAssertThrowsError(try sig.verify()) { error in
            XCTAssertNotEqual((error as? PdfOxideError)?.code ?? 0, 0)
        }
    }

    func testVerifyAllSignaturesWithNoSignatureIsMinusOneWithoutAnError() throws {
        let doc = try Document.openFromBytes(syntheticPdf())
        XCTAssertEqual(try doc.verifyAllSignatures(), -1)
    }
}
