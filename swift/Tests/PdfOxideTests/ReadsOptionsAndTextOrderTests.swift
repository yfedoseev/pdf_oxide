// The document and page reads, the conversion options, the content-stream
// text order and the declared font metrics are reachable from Swift. Surface
// only: each method exists, answers in its shape on the shared synthetic
// fixture, and one value round-trips; semantics are tested in Rust.
import Foundation
import XCTest

@testable import PdfOxide

final class ReadsOptionsAndTextOrderTests: XCTestCase {
    private func open(_ name: String = "read_surface.pdf") throws -> Document {
        let path = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent("tests/fixtures/\(name)").path
        return try Document.open(path)
    }

    private func shape(_ v: Any?) -> String {
        switch v {
        case nil: return "null"
        case is [String: Any]: return "object"
        case is [Any]: return "array"
        case is NSNumber: return "number"
        case is String: return "string"
        default: return "other"
        }
    }

    func testEveryDocumentAndPageReadAnswersInItsShape() throws {
        let doc = try open()
        let documentReads: [(String, () throws -> Any?)] = [
            ("object", doc.effectiveMetadata), ("array", doc.fileIdentifier),
            ("null", doc.optionalContent), ("array", doc.documentAdditionalActions),
            ("array", doc.signatureFieldConstraints), ("array", doc.pdfExtensions),
            ("array", doc.collectionItems), ("array", doc.alternatePresentations),
            ("array", doc.relatedFiles), ("array", doc.documentJavascript),
            ("null", doc.webCapture), ("array", { try doc.associatedFiles() }),
            ("array", { try doc.pieceInfo() }),
        ]
        for (want, read) in documentReads { XCTAssertEqual(shape(try read()), want) }
        let pageReads: [(String, (Int) throws -> Any?)] = [
            ("null", doc.pageXmpMetadata), ("null", doc.pageThumbnail),
            ("object", doc.pageTransition), ("number", doc.pageUserUnit),
            ("string", doc.pageTabOrder), ("number", doc.pageDisplayDuration),
            ("object", doc.pageLastModified), ("array", doc.pageFontDescriptors),
            ("array", doc.pageViewports), ("null", doc.separationInfo),
            ("null", doc.pageBoxColorInfo), ("array", doc.pageAdditionalActions),
            ("array", doc.threeD), ("array", doc.richMedia),
            ("array", { try doc.associatedFiles($0) }), ("array", { try doc.pieceInfo($0) }),
        ]
        for (want, read) in pageReads { XCTAssertEqual(shape(try read(0)), want) }
        let dests = try doc.nameTree("Dests") as? [[String: Any]]
        XCTAssertEqual(dests?.first?["name"] as? String, "Intro")
        XCTAssertNil(try doc.structureElementById("no-such-id"))
        XCTAssertThrowsError(try doc.nameTree("NoSuchTree"))
        let meta = try doc.effectiveMetadata() as? [String: Any]
        XCTAssertEqual(meta?["title"] as? String, "Read surface")
        XCTAssertEqual(try doc.pageUserUnit(0) as? Double, 2.0)
        XCTAssertEqual(try doc.pageTabOrder(0) as? String, "Structure")
    }

    func testTheConversionsTakeOptionsAndRefuseAnUnknownOne() throws {
        let doc = try open()
        let off: [String: Any] = ["include_artifacts": false]
        XCTAssertTrue(try doc.toPlainText(0, options: [:]).contains("Running header"))
        for out in [
            try doc.toMarkdown(0, options: off), try doc.toHtml(0, options: off),
            try doc.toPlainText(0, options: off), try doc.toMarkdownAll(options: off),
            try doc.toHtmlAll(options: off), try doc.toPlainTextAll(options: off),
        ] {
            XCTAssertFalse(out.contains("Running header"))
            XCTAssertTrue(out.contains("Ledger"))
        }
        XCTAssertThrowsError(try doc.toHtml(0, options: ["include_artefacts": false]))
    }

    func testSpansAndCharsComeInContentStreamOrderWithTheirMetrics() throws {
        let doc = try open()
        let list = try doc.pageElements(0, readingOrder: .contentStream)
        var texts: [String] = []
        var seqs: [Int64] = []
        for i in 0..<(try list.count()) {
            texts.append(try list.element(i).text)
            seqs.append(try list.sequence(i))
        }
        XCTAssertEqual(
            texts.filter { ["tail", "Title", "Bo", "dy"].contains($0) },
            ["tail", "Title", "Bo", "dy"])
        XCTAssertEqual(seqs, seqs.sorted())
        let ordered = try doc.extractChars(0, readingOrder: .contentStream).map { $0.sequence }
        XCTAssertEqual(ordered, ordered.sorted())
        XCTAssertThrowsError(try doc.extractChars(0, readingOrder: .columnAware))
        let l = try XCTUnwrap(try doc.extractChars(0).first { $0.character == 0x4C })
        XCTAssertEqual(l.fontAscent ?? 0, 0.8, accuracy: 1e-4)
        XCTAssertEqual(l.fontDescent ?? 0, -0.2, accuracy: 1e-4)
        XCTAssertGreaterThan(l.renderedAdvance, 0)
        XCTAssertEqual(l.matrix?.count, 6)
        XCTAssertEqual(l.color.count, 3)
        XCTAssertTrue(l.color.allSatisfy { (0...1).contains($0) })
        XCTAssertTrue(l.strokeColor == nil || l.strokeColor?.count == 3)
        XCTAssertLessThanOrEqual(l.renderMode, 7)
        XCTAssertEqual(l.isVisible, l.renderMode != 3 && l.renderMode != 7)
    }

    func testCharsAreReadWithoutToUnicodeWhenAsked() throws {
        let doc = try open("to_unicode_one_letter_off.pdf")
        func read(_ useToUnicode: Bool) throws -> String {
            let scalars = try doc.extractChars(0, useToUnicode: useToUnicode)
                .compactMap { Unicode.Scalar(UInt32($0.character)) }
            return String(String.UnicodeScalarView(scalars))
        }
        XCTAssertEqual(try read(true), "tbu")
        XCTAssertEqual(try read(false), "sat")
    }
}
