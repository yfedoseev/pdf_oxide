// SharedDocument: one document shared across tasks. Its async calls run on its
// own dispatch queue (never the cooperative pool), reads overlap, close waits
// for running calls, and cancellation is observed before a call starts and
// between pages. What the reads return is pinned in the Rust suite; this checks
// shape, the queue, the lock and cancellation.
import Dispatch
import Foundation
import XCTest

@testable import PdfOxide

@available(macOS 10.15, iOS 13.0, tvOS 13.0, watchOS 6.0, *)
final class SharedDocumentTests: XCTestCase {
    private var hazards: String {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent("tests/fixtures/concurrency_hazards.pdf").path
    }

    /// A built document long enough to run over several pages.
    private func severalPages() throws -> [UInt8] {
        var md = "# Heading\n\n"
        for i in 0..<200 { md += "Paragraph \(i) alpha beta gamma.\n\n" }
        return try Pdf.fromMarkdown(md).toBytes()
    }

    // The label of the SharedDocument queue the caller runs on, or nil off it.
    private static func currentQueueLabel() -> String? {
        DispatchQueue.getSpecific(key: SharedDocument.queueKey)
    }

    func testAsyncReadsMatchTheSyncReads() async throws {
        let bytes = try severalPages()
        let sync = try Document.openFromBytes(bytes)
        let shared = try SharedDocument.openFromBytes(bytes)
        let count = try await shared.pageCount()
        XCTAssertEqual(count, try sync.pageCount())
        XCTAssertGreaterThanOrEqual(count, 3)
        let text = try await shared.extractText(0)
        XCTAssertEqual(text, try sync.extractText(0))
        let markdown = try await shared.toMarkdown(0)
        XCTAssertEqual(markdown, try sync.toMarkdown(0))
        let html = try await shared.toHtml(0)
        XCTAssertEqual(html, try sync.toHtml(0))
        let plain = try await shared.toPlainText(0)
        XCTAssertEqual(plain, try sync.toPlainText(0))
        let allMarkdown = try await shared.toMarkdownAll()
        XCTAssertEqual(allMarkdown, try sync.toMarkdownAll())
        let allHtml = try await shared.toHtmlAll()
        XCTAssertEqual(allHtml, try sync.toHtmlAll())
        let allPlain = try await shared.toPlainTextAll()
        XCTAssertEqual(allPlain, try sync.toPlainTextAll())
        await shared.close()
    }

    func testRenderPageReturnsTheEncodedImage() async throws {
        let shared = try SharedDocument.openFromBytes(try severalPages())
        do {
            let png = try await shared.renderPage(0)
            XCTAssertEqual(Array(png.prefix(4)), [0x89, 0x50, 0x4E, 0x47])
        } catch let error as PdfOxideError {
            // A native library built without rendering reports the feature off.
            XCTAssertNotEqual(error.code, 0)
        }
        await shared.close()
    }

    func testCallsRunOnTheDocumentsQueueNotTheCallersThread() async throws {
        let shared = try SharedDocument.openFromBytes(try severalPages())
        let label = try await shared.read { _ in SharedDocumentTests.currentQueueLabel() }
        XCTAssertEqual(label, SharedDocument.queueLabel)
        let exclusiveLabel = try await shared.exclusive { _ in
            SharedDocumentTests.currentQueueLabel()
        }
        XCTAssertEqual(exclusiveLabel, SharedDocument.queueLabel)
        await shared.close()
    }

    func testManyTasksOverOneDocumentReadWhatOneThreadReads() async throws {
        let serial = try Document.open(hazards)
        let n = try serial.pageCount()
        var want: [String] = []
        for i in 0..<n {
            do { want.append(try serial.extractText(i)) } catch { want.append("error: \(error)") }
        }
        let shared = try SharedDocument.open(hazards)
        let got = try await withThrowingTaskGroup(of: (Int, String).self) {
            group -> [Int: String] in
            for round in 0..<4 {
                for i in 0..<n {
                    group.addTask {
                        do {
                            return (round * n + i, try await shared.extractText(i))
                        } catch {
                            return (round * n + i, "error: \(error)")
                        }
                    }
                }
            }
            var out: [Int: String] = [:]
            for try await (k, text) in group { out[k] = text }
            return out
        }
        XCTAssertEqual(got.count, 4 * n)
        for (k, text) in got { XCTAssertEqual(text, want[k % n], "page \(k % n)") }
        await shared.close()
    }

    func testCloseWaitsForRunningReadsAndLaterCallsThrowCodeOne() async throws {
        let shared = try SharedDocument.open(hazards)
        let n = try await shared.pageCount()
        let readers = Task { () -> Int in
            var done = 0
            for i in 0..<n {
                do {
                    _ = try await shared.extractText(i)
                    done += 1
                } catch let error as PdfOxideError where error.code == 1 {
                    break  // closed: refused, never a read of a freed handle
                } catch {
                    done += 1  // the fixture's broken page
                }
            }
            return done
        }
        await shared.close()
        _ = await readers.value
        do {
            _ = try await shared.extractText(0)
            XCTFail("a call after close must throw")
        } catch let error as PdfOxideError {
            XCTAssertEqual(error.code, 1)
            XCTAssertEqual(error.op, "extractText")
        }
        await shared.close()  // idempotent
    }

    func testTextPagesYieldsEveryPageInOrder() async throws {
        let bytes = try severalPages()
        let sync = try Document.openFromBytes(bytes)
        let shared = try SharedDocument.openFromBytes(bytes)
        var pages: [String] = []
        for try await text in shared.textPages() { pages.append(text) }
        XCTAssertEqual(pages.count, try sync.pageCount())
        for (i, text) in pages.enumerated() { XCTAssertEqual(text, try sync.extractText(i)) }
        await shared.close()
    }

    func testCancellingStopsTheTextPagesBeforeTheNextPage() async throws {
        let shared = try SharedDocument.openFromBytes(try severalPages())
        let consumer = Task { () -> (Int, Bool) in
            var seen = 0
            do {
                for try await _ in shared.textPages() {
                    seen += 1
                    withUnsafeCurrentTask { $0?.cancel() }
                }
                return (seen, false)
            } catch is CancellationError {
                return (seen, true)
            }
        }
        let (seen, cancelled) = try await consumer.value
        XCTAssertEqual(seen, 1)
        XCTAssertTrue(cancelled)
        await shared.close()
    }

    func testACallFromACancelledTaskIsNotStarted() async throws {
        let shared = try SharedDocument.openFromBytes(try severalPages())
        let task = Task { () -> Bool in
            withUnsafeCurrentTask { $0?.cancel() }
            do {
                _ = try await shared.toMarkdownAll()
                return false
            } catch is CancellationError {
                return true
            }
        }
        let refused = try await task.value
        XCTAssertTrue(refused)
        await shared.close()
    }

    func testClosingMidStreamEndsTheTextPagesWithCodeOne() async throws {
        let shared = try SharedDocument.openFromBytes(try severalPages())
        var seen = 0
        do {
            for try await _ in shared.textPages() {
                seen += 1
                if seen == 1 { await shared.close() }
            }
            XCTFail("the stream must fail once the document is closed")
        } catch let error as PdfOxideError {
            XCTAssertEqual(error.code, 1)
            XCTAssertEqual(error.op, "extractText")
        }
        XCTAssertEqual(seen, 1)
    }

    func testCallsWaitingBehindAnExclusiveCallDoNotEachHoldAThread() async throws {
        let shared = try SharedDocument.openFromBytes(try severalPages())
        let held = DispatchSemaphore(value: 0)
        let release = DispatchSemaphore(value: 0)
        let blocker = Task {
            try await shared.exclusive { _ -> Int in
                held.signal()
                release.wait()
                return 0
            }
        }
        held.wait()
        let readers = Task {
            try await withThrowingTaskGroup(of: String.self) { group in
                for _ in 0..<300 { group.addTask { try await shared.extractText(0) } }
                var n = 0
                for try await _ in group { n += 1 }
                return n
            }
        }
        // Let every reader reach the document before the exclusive call ends.
        while shared.submittedCalls < 301 { try await Task.sleep(nanoseconds: 1_000_000) }
        XCTAssertLessThanOrEqual(shared.peakWorkers, SharedDocument.maxWorkers)
        release.signal()
        _ = try await blocker.value
        let n = try await readers.value
        XCTAssertEqual(n, 300)
        XCTAssertLessThanOrEqual(shared.peakWorkers, SharedDocument.maxWorkers)
        await shared.close()
    }
}
