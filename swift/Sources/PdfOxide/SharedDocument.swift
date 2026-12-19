// SharedDocument: a Document that many tasks may use at once, with async calls
// that run on the document's own dispatch queue.
//
// The native document is safe for concurrent reads; what is not safe is freeing
// it while a call runs, or overlapping the few calls that take it mutably. A
// SharedDocument enforces both with a reader-writer lock: reads take it shared,
// close() and `exclusive` take it exclusively. Every async call blocks a thread
// of the document's concurrent DispatchQueue for the native call's length, never
// a thread of Swift's cooperative pool.
import Dispatch
import Foundation

/// A document shared across tasks, actors and threads.
///
/// ```swift
/// let shared = try SharedDocument.open(path)
/// async let first = shared.extractText(0)
/// async let all = shared.toMarkdownAll()
/// for try await page in shared.textPages() { print(page) }
/// await shared.close()
/// ```
///
/// - **Where calls run.** Each async method runs its blocking native call on this
///   document's concurrent `DispatchQueue` (QoS `.utility`) and resumes the caller
///   through a continuation: the caller's task, and the cooperative pool, are
///   free while the call runs. At most ``maxWorkers`` (the active processors) of
///   the document's calls hold a thread at once; the others wait in order without
///   one, so a thousand calls behind a long exclusive call do not grow the
///   dispatch pool.
/// - **Sharing.** Reads overlap. `close()` waits for the calls running and makes
///   later calls throw `PdfOxideError` with code 1. Calls the native library
///   requires to run alone (validation, OCR, signing, form-data export, source
///   bytes) go through ``exclusive(_:)``, which waits for every other call.
/// - **Cancellation.** The native library has no cancellation. A call whose task
///   is cancelled before the native call starts (also while it waits for the
///   queue or the lock) throws `CancellationError`; a native call that has
///   started runs to completion. ``textPages()`` checks before every page.
///
/// `Document` itself stays non-`Sendable`: use it from one task, or share it
/// through this class. This class is `@unchecked Sendable` because its lock, not
/// the compiler, makes the sharing safe.
@available(macOS 10.15, iOS 13.0, tvOS 13.0, watchOS 6.0, *)
public final class SharedDocument: @unchecked Sendable {
    /// The label of the queue every SharedDocument's calls run on.
    public static let queueLabel = "fyi.oxide.pdf.SharedDocument"
    // Set on each document's queue to `queueLabel`, so a call can tell it is on one.
    static let queueKey = DispatchSpecificKey<String>()

    /// At most this many of one document's calls hold a thread at once: the active
    /// processors. Calls beyond it wait in the document's own FIFO, holding no thread.
    public static let maxWorkers = max(1, ProcessInfo.processInfo.activeProcessorCount)

    // Read and written only under `lock` (written only exclusively).
    private var document: Document?
    private let lock: UnsafeMutablePointer<pthread_rwlock_t>
    private let queue: DispatchQueue

    // The calls submitted and not yet started, and how many workers drain them;
    // guarded by `pendingLock`. A worker is one block on `queue` that runs calls
    // until `pending` is empty, so a call waiting for the lock holds at most one of
    // `maxWorkers` threads and the rest wait here without one.
    private let pendingLock = NSLock()
    private var pending: [() -> Void] = []
    private var pendingHead = 0
    private var workers = 0
    // For the tests: the most workers that ran at once, and the calls ever submitted.
    private(set) var peakWorkers = 0
    private(set) var submittedCalls = 0

    private init(_ document: Document) {
        self.document = document
        lock = UnsafeMutablePointer<pthread_rwlock_t>.allocate(capacity: 1)
        lock.initialize(to: pthread_rwlock_t())
        precondition(pthread_rwlock_init(lock, nil) == 0, "pthread_rwlock_init failed")
        queue = DispatchQueue(label: Self.queueLabel, qos: .utility, attributes: .concurrent)
        queue.setSpecific(key: Self.queueKey, value: Self.queueLabel)
    }

    deinit {
        // No call can be running: each one holds a strong reference to self.
        document?.close()
        pthread_rwlock_destroy(lock)
        lock.deinitialize(count: 1)
        lock.deallocate()
    }

    /// Open a PDF from a filesystem path.
    public static func open(_ path: String) throws -> SharedDocument {
        SharedDocument(try Document.open(path))
    }

    /// Open a PDF from in-memory bytes.
    public static func openFromBytes(_ bytes: [UInt8]) throws -> SharedDocument {
        SharedDocument(try Document.openFromBytes(bytes))
    }

    /// Open a password-protected PDF.
    public static func openWithPassword(_ path: String, password: String) throws -> SharedDocument {
        SharedDocument(try Document.openWithPassword(path, password: password))
    }

    // MARK: - Running calls

    /// Runs `body` with the document on this document's queue, overlapping other
    /// reads. Use it for any read call of `Document`; do not keep the document
    /// past `body`. Throws `PdfOxideError` code 1 once the document is closed.
    public func read<T: Sendable>(_ body: @escaping @Sendable (Document) throws -> T) async throws
        -> T
    {
        try await run(exclusive: false, op: "read", body)
    }

    /// Runs `body` with the document on this document's queue while no other call
    /// runs: for the calls the native library requires to run alone (PDF/A, PDF/UA
    /// and PDF/X validation, PDF/A conversion, OCR, signing, form-data export,
    /// source bytes).
    public func exclusive<T: Sendable>(_ body: @escaping @Sendable (Document) throws -> T)
        async throws -> T
    {
        try await run(exclusive: true, op: "exclusive", body)
    }

    public func pageCount() async throws -> Int {
        try await run(exclusive: false, op: "pageCount") { try $0.pageCount() }
    }

    public func extractText(_ page: Int) async throws -> String {
        try await run(exclusive: false, op: "extractText") { try $0.extractText(page) }
    }

    public func toMarkdown(_ page: Int) async throws -> String {
        try await run(exclusive: false, op: "toMarkdown") { try $0.toMarkdown(page) }
    }

    public func toHtml(_ page: Int) async throws -> String {
        try await run(exclusive: false, op: "toHtml") { try $0.toHtml(page) }
    }

    public func toPlainText(_ page: Int) async throws -> String {
        try await run(exclusive: false, op: "toPlainText") { try $0.toPlainText(page) }
    }

    /// Markdown for the whole document: one native call, which cancellation can
    /// stop only before it starts (``textPages()`` stops between pages).
    public func toMarkdownAll() async throws -> String {
        try await run(exclusive: false, op: "toMarkdownAll") { try $0.toMarkdownAll() }
    }

    public func toHtmlAll() async throws -> String {
        try await run(exclusive: false, op: "toHtmlAll") { try $0.toHtmlAll() }
    }

    public func toPlainTextAll() async throws -> String {
        try await run(exclusive: false, op: "toPlainTextAll") { try $0.toPlainTextAll() }
    }

    /// Render a page and return the encoded image bytes. `format` is 0=PNG, 1=JPEG.
    public func renderPage(_ page: Int, format: Int32 = 0) async throws -> [UInt8] {
        try await run(exclusive: false, op: "renderPage") {
            let image = try $0.renderPage(page, format: format)
            defer { image.close() }
            return image.data
        }
    }

    /// The text of every page, read one page per iteration. Each page is a read
    /// call as ``extractText(_:)``; cancelling the consuming task stops the
    /// sequence before the next page with `CancellationError`.
    public func textPages() -> PageTextSequence { PageTextSequence(document: self) }

    /// Close the document: waits for the calls running, frees the native handle,
    /// and makes later calls throw `PdfOxideError` with code 1. Idempotent.
    public func close() async {
        await withCheckedContinuation { (done: CheckedContinuation<Void, Never>) in
            submit {
                pthread_rwlock_wrlock(self.lock)
                let doc = self.document
                self.document = nil
                doc?.close()
                pthread_rwlock_unlock(self.lock)
                done.resume()
            }
        }
    }

    // Runs `body` on the queue under the lock; refuses a cancelled task before
    // the native call starts.
    private func run<T: Sendable>(
        exclusive: Bool, op: String, _ body: @escaping @Sendable (Document) throws -> T
    ) async throws -> T {
        try Task.checkCancellation()
        let cancelled = CancelFlag()
        return try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { (result: CheckedContinuation<T, Error>) in
                submit {
                    result.resume(
                        with: Result {
                            try self.locked(exclusive: exclusive, op: op) { doc in
                                if cancelled.isSet { throw CancellationError() }
                                return try body(doc)
                            }
                        })
                }
            }
        } onCancel: {
            cancelled.set()
        }
    }

    // Queues `work` and starts a worker when fewer than `maxWorkers` run.
    private func submit(_ work: @escaping () -> Void) {
        pendingLock.lock()
        pending.append(work)
        submittedCalls += 1
        let start = workers < Self.maxWorkers
        if start {
            workers += 1
            peakWorkers = max(peakWorkers, workers)
        }
        pendingLock.unlock()
        if start { queue.async { self.drain() } }
    }

    // Runs queued calls in order until none is left, then retires the worker.
    private func drain() {
        while true {
            pendingLock.lock()
            guard pendingHead < pending.count else {
                pending.removeAll(keepingCapacity: true)
                pendingHead = 0
                workers -= 1
                pendingLock.unlock()
                return
            }
            let work = pending[pendingHead]
            pendingHead += 1
            pendingLock.unlock()
            work()
        }
    }

    private func locked<T>(exclusive: Bool, op: String, _ body: (Document) throws -> T) throws
        -> T
    {
        if exclusive {
            pthread_rwlock_wrlock(lock)
        } else {
            pthread_rwlock_rdlock(lock)
        }
        defer { pthread_rwlock_unlock(lock) }
        guard let doc = document else { throw PdfOxideError(code: 1, op: op) }
        return try body(doc)
    }
}

/// The pages' text of a ``SharedDocument``, one page per iteration
/// (``SharedDocument/textPages()``).
@available(macOS 10.15, iOS 13.0, tvOS 13.0, watchOS 6.0, *)
public struct PageTextSequence: AsyncSequence, Sendable {
    public typealias Element = String
    fileprivate let document: SharedDocument

    public struct AsyncIterator: AsyncIteratorProtocol {
        fileprivate let document: SharedDocument
        private var next = 0
        private var count: Int?

        fileprivate init(document: SharedDocument) { self.document = document }

        public mutating func next() async throws -> String? {
            try Task.checkCancellation()
            let total: Int
            if let count {
                total = count
            } else {
                total = try await document.pageCount()
                count = total
            }
            guard next < total else { return nil }
            let text = try await document.extractText(next)
            next += 1
            return text
        }
    }

    public func makeAsyncIterator() -> AsyncIterator { AsyncIterator(document: document) }
}

// A flag set from a cancellation handler and read on the queue.
private final class CancelFlag: @unchecked Sendable {
    private let lock = NSLock()
    private var value = false

    var isSet: Bool {
        lock.lock()
        defer { lock.unlock() }
        return value
    }

    func set() {
        lock.lock()
        value = true
        lock.unlock()
    }
}
