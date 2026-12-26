using System;
using System.IO;
using System.Runtime.InteropServices;
using System.Threading;
using System.Threading.Tasks;
using PdfOxide.Exceptions;
using PdfOxide.Internal;

namespace PdfOxide.Core
{
    /// <summary>
    /// Represents a PDF document for reading and text extraction.
    /// Provides read-only access with automatic reading order detection.
    /// </summary>
    /// <remarks>
    /// <para>
    /// PdfDocument is the primary API for opening and reading existing PDF files.
    /// It supports:
    /// <list type="bullet">
    /// <item><description>Opening PDF files from disk or memory</description></item>
    /// <item><description>Extracting text with automatic reading order detection</description></item>
    /// <item><description>Converting pages to various formats (Markdown, HTML, PlainText)</description></item>
    /// <item><description>Accessing PDF metadata and structure information</description></item>
    /// </list>
    /// </para>
    /// <para>
    /// The document must be explicitly disposed to release native resources.
    /// Use 'using' statements for automatic cleanup.
    /// </para>
    /// </remarks>
    /// <example>
    /// <code>
    /// using (var doc = PdfDocument.Open("document.pdf"))
    /// {
    ///     // Get PDF version and page count
    ///     var version = doc.Version;
    ///     var pageCount = doc.PageCount;
    ///     Console.WriteLine($"PDF {version.Major}.{version.Minor}, {pageCount} pages");
    ///
    ///     // Extract text from first page
    ///     var text = doc.ExtractText(0);
    ///     Console.WriteLine(text);
    ///
    ///     // Convert to Markdown
    ///     var markdown = doc.ToMarkdown(0);
    ///     File.WriteAllText("output.md", markdown);
    /// }
    /// </code>
    /// </example>
    public sealed partial class PdfDocument : IDisposable
    {
        private NativeHandle _handle;
        private volatile bool _disposed;
        // SupportsRecursion: read methods may call other read-locked helpers (e.g. ExtractText
        // calling PageCount for bounds-checking). Read-read recursion is safe and non-deadlocking.
        private readonly ReaderWriterLockSlim _lock = new ReaderWriterLockSlim(LockRecursionPolicy.SupportsRecursion);

        private PdfDocument(NativeHandle handle)
        {
            // The handle an import returned frees nothing on its own: it is given the
            // free function, so Dispose (or the finalizer) frees the native object.
            _handle = (handle ?? throw new ArgumentNullException(nameof(handle))).Owning(NativeMethods.PdfDocumentFree);
        }

        /// <summary>
        /// Runs <paramref name="body"/> with the raw handle while no other call on this
        /// document runs, for native calls that take the document mutably.
        /// </summary>
        internal T WithExclusiveHandle<T>(Func<IntPtr, T> body) =>
            WithExclusiveNativeHandle(handle => body(handle.Ptr));

        /// <summary>
        /// Same as <see cref="WithExclusiveHandle{T}"/> for native declarations that take
        /// the safe handle.
        /// </summary>
        internal T WithExclusiveNativeHandle<T>(Func<NativeHandle, T> body)
        {
            using var scope = EnterWrite();
            return body(_handle);
        }

        /// <summary>
        /// Gets the native handle for internal use by managers.
        /// Thread-safe: acquires a read lock.
        /// </summary>
        internal NativeHandle NativeHandle
        {
            get
            {
                using var scope = EnterRead();
                return _handle;
            }
        }

        /// <summary>
        /// Opens a PDF document from a file path.
        /// </summary>
        /// <param name="path">The file path to the PDF.</param>
        /// <returns>An opened PdfDocument.</returns>
        /// <exception cref="ArgumentNullException">Thrown if <paramref name="path"/> is null.</exception>
        /// <exception cref="PdfIoException">Thrown if the file cannot be opened.</exception>
        /// <exception cref="PdfParseException">Thrown if the PDF is invalid.</exception>
        public static PdfDocument Open(string path)
        {
            ArgumentNullException.ThrowIfNull(path);

            var handle = NativeMethods.PdfDocumentOpen(path, out var errorCode);
            if (handle.IsInvalid)
            {
                ExceptionMapper.ThrowIfError(errorCode);
            }

            return new PdfDocument(handle);
        }

        /// <summary>
        /// Opens a PDF document from a stream.
        /// </summary>
        /// <remarks>
        /// If the PDF is already in memory as a <see cref="byte"/>[] or
        /// <see cref="ReadOnlySpan{T}"/>, prefer the dedicated overloads —
        /// they skip the intermediate <see cref="MemoryStream"/> copy this
        /// overload has to make to produce a contiguous buffer for the FFI.
        /// </remarks>
        /// <param name="stream">The stream containing PDF data.</param>
        /// <returns>An opened PdfDocument.</returns>
        public static PdfDocument Open(Stream stream)
        {
            ArgumentNullException.ThrowIfNull(stream);

            byte[] data;
            using (var ms = new MemoryStream())
            {
                stream.CopyTo(ms);
                data = ms.ToArray();
            }

            return Open(data);
        }

        /// <summary>
        /// Opens a PDF document from a byte array.
        /// </summary>
        /// <remarks>
        /// Forwards <paramref name="data"/> directly to the FFI without the
        /// <see cref="MemoryStream"/> copy the <see cref="Open(Stream)"/>
        /// overload has to make.
        /// </remarks>
        /// <param name="data">The PDF bytes. Must be non-null and non-empty.</param>
        /// <returns>An opened PdfDocument.</returns>
        /// <exception cref="ArgumentNullException">Thrown if <paramref name="data"/> is null.</exception>
        /// <exception cref="ArgumentException">Thrown if <paramref name="data"/> is empty.</exception>
        public static PdfDocument Open(byte[] data)
        {
            ArgumentNullException.ThrowIfNull(data);
            if (data.Length == 0)
                throw new ArgumentException("PDF byte array must not be empty.", nameof(data));

            var handle = NativeMethods.PdfDocumentOpenFromBytes(data, (nuint)data.Length, out var errorCode);
            if (handle.IsInvalid)
            {
                ExceptionMapper.ThrowIfError(errorCode);
            }
            return new PdfDocument(handle);
        }

        /// <summary>
        /// Opens a PDF document from a <see cref="ReadOnlySpan{T}"/> of bytes.
        /// </summary>
        /// <remarks>
        /// Zero-copy entry point: LibraryImport pins the span while the FFI
        /// call is in flight, so no managed-array allocation or
        /// <see cref="MemoryStream"/> hop is involved. Use when the PDF is
        /// already materialised in an un-pinned buffer you don't want to
        /// duplicate.
        /// </remarks>
        /// <param name="data">The PDF bytes. Must be non-empty.</param>
        /// <returns>An opened PdfDocument.</returns>
        /// <exception cref="ArgumentException">Thrown if <paramref name="data"/> is empty.</exception>
        public static PdfDocument Open(ReadOnlySpan<byte> data)
        {
            if (data.IsEmpty)
                throw new ArgumentException("PDF byte span must not be empty.", nameof(data));

            var handle = NativeMethods.PdfDocumentOpenFromBytesRef(
                ref System.Runtime.InteropServices.MemoryMarshal.GetReference(data),
                (nuint)data.Length,
                out var errorCode);
            if (handle.IsInvalid)
            {
                ExceptionMapper.ThrowIfError(errorCode);
            }
            return new PdfDocument(handle);
        }

        /// <summary>
        /// Opens a PDF document from a <see cref="ReadOnlyMemory{T}"/> of bytes.
        /// </summary>
        /// <remarks>
        /// Forwards the memory's span to <see cref="Open(ReadOnlySpan{byte})"/>: the bytes
        /// are pinned for the native call and copied once by the library, with no managed
        /// copy. Use it for a buffer that arrives as memory (a pooled buffer, a
        /// <c>PipeReader</c> segment made contiguous, an <c>ArrayBufferWriter</c>).
        /// </remarks>
        /// <param name="data">The PDF bytes. Must be non-empty.</param>
        /// <returns>An opened PdfDocument.</returns>
        /// <exception cref="ArgumentException">Thrown if <paramref name="data"/> is empty.</exception>
        public static PdfDocument Open(ReadOnlyMemory<byte> data)
        {
            if (data.IsEmpty)
                throw new ArgumentException("PDF byte memory must not be empty.", nameof(data));
            return Open(data.Span);
        }

        /// <summary>
        /// Opens a PDF document from a slice of a byte array.
        /// </summary>
        /// <remarks>
        /// An <see cref="ArraySegment{T}"/> converts to both <see cref="ReadOnlySpan{T}"/> and
        /// <see cref="ReadOnlyMemory{T}"/>; this overload settles the call. The slice is
        /// pinned for the native call, with no managed copy.
        /// </remarks>
        /// <param name="data">The PDF bytes. Must be non-empty.</param>
        /// <returns>An opened PdfDocument.</returns>
        /// <exception cref="ArgumentException">Thrown if <paramref name="data"/> is empty.</exception>
        public static PdfDocument Open(ArraySegment<byte> data)
        {
            if (data.Count == 0)
                throw new ArgumentException("PDF byte segment must not be empty.", nameof(data));
            return Open(data.AsSpan());
        }

        /// <summary>
        /// Gets the PDF version as a tuple of (major, minor).
        /// </summary>
        /// <value>A tuple containing the major and minor version numbers.</value>
        /// <exception cref="ObjectDisposedException">Thrown if the document has been disposed.</exception>
        public (byte Major, byte Minor) Version
        {
            get
            {
                using var scope = EnterRead();
                NativeMethods.PdfDocumentGetVersion(_handle, out var major, out var minor);
                return (major, minor);
            }
        }

        /// <summary>
        /// Gets the number of pages in the document.
        /// </summary>
        /// <value>The page count.</value>
        /// <exception cref="ObjectDisposedException">Thrown if the document has been disposed.</exception>
        /// <exception cref="PdfException">Thrown if page count cannot be determined.</exception>
        public int PageCount
        {
            get
            {
                using var scope = EnterRead();
                var count = NativeMethods.PdfDocumentGetPageCount(_handle, out var errorCode);
                ExceptionMapper.ThrowIfError(errorCode);
                return count;
            }
        }

        /// <summary>
        /// Gets the number of existing digital signatures in this document.
        /// Returns 0 for documents without an AcroForm or without
        /// signed signature fields. Surfaces the Rust
        /// <c>enumerate_signatures</c> walker.
        /// </summary>
        public int SignatureCount
        {
            get
            {
                using var scope = EnterRead();
                var count = NativeMethods.pdf_document_get_signature_count(_handle, out int err);
                ExceptionMapper.ThrowIfError(err);
                return count;
            }
        }

        /// <summary>
        /// Enumerate every existing digital signature in the document.
        /// Each <see cref="Signature"/> must be disposed by the caller;
        /// the returned list is a snapshot, not live-linked to the
        /// underlying PDF state.
        /// </summary>
        public System.Collections.Generic.IReadOnlyList<Signature> Signatures
        {
            get
            {
                using var scope = EnterRead();
                var count = NativeMethods.pdf_document_get_signature_count(_handle, out int err);
                ExceptionMapper.ThrowIfError(err);
                var list = new System.Collections.Generic.List<Signature>(count);
                try
                {
                    for (int i = 0; i < count; i++)
                    {
                        var sigHandle = NativeMethods.pdf_document_get_signature(_handle, i, out int e);
                        ExceptionMapper.ThrowIfError(e);
                        if (sigHandle.IsInvalid)
                        {
                            throw new PdfException(
                                $"pdf_document_get_signature({i}) returned null with no error code");
                        }
                        list.Add(Signature.FromHandle(sigHandle));
                    }
                    return list;
                }
                catch
                {
                    foreach (var s in list) s.Dispose();
                    throw;
                }
            }
        }

        /// <summary>
        /// Reads the document's Document Security Store (<c>/DSS</c>,
        /// ISO 32000-2:2020 §12.8.4.3), or <c>null</c> when the PDF has
        /// no DSS (not an error). Mirrors Rust <c>signatures::read_dss</c>.
        /// </summary>
        public unsafe DocumentSecurityStore? GetDss()
        {
            using var scope = EnterRead();
            IntPtr dss = NativeMethods.pdf_document_get_dss(_handle, out int err);
            ExceptionMapper.ThrowIfError(err);
            if (dss == IntPtr.Zero)
                return null; // no /DSS present
            try
            {
                var certs = ReadDssArray(
                    dss, NativeMethods.pdf_dss_cert_count, NativeMethods.pdf_dss_get_cert);
                var crls = ReadDssArray(
                    dss, NativeMethods.pdf_dss_crl_count, NativeMethods.pdf_dss_get_crl);
                var ocsps = ReadDssArray(
                    dss, NativeMethods.pdf_dss_ocsp_count, NativeMethods.pdf_dss_get_ocsp);
                int vri = NativeMethods.pdf_dss_vri_count(dss);
                return new DocumentSecurityStore(certs, crls, ocsps, vri < 0 ? 0 : vri);
            }
            finally
            {
                NativeMethods.pdf_dss_free(dss);
            }
        }

        /// <summary>
        /// Whether the document carries a document-scoped RFC 3161
        /// <c>/DocTimeStamp</c> archival timestamp (PAdES-B-LTA,
        /// ISO 32000-2:2020 §12.8.5). This is the document-level reader
        /// signal; <see cref="Signature.PadesLevel"/> is signature-scoped
        /// and tops out at B-LT by design.
        /// </summary>
        public bool HasDocumentTimestamp()
        {
            using var scope = EnterRead();
            int r = NativeMethods.pdf_document_has_timestamp(_handle, out int err);
            ExceptionMapper.ThrowIfError(err);
            return r == 1;
        }

        private unsafe delegate byte* DssGetter(IntPtr dss, int index, out nuint outLen, out int errorCode);

        private static unsafe System.Collections.Generic.IReadOnlyList<byte[]> ReadDssArray(
            IntPtr dss, Func<IntPtr, int> count, DssGetter get)
        {
            int n = count(dss);
            if (n <= 0)
                return Array.Empty<byte[]>();
            var list = new System.Collections.Generic.List<byte[]>(n);
            for (int i = 0; i < n; i++)
            {
                byte* p = get(dss, i, out nuint len, out int ec);
                ExceptionMapper.ThrowIfError(ec);
                if (p == null)
                    continue;
                try
                {
                    var blob = new byte[NativeLength.ToInt32(len)];
                    Marshal.Copy((IntPtr)p, blob, 0, NativeLength.ToInt32(len));
                    list.Add(blob);
                }
                finally
                {
                    NativeMethods.FreeBytes((IntPtr)p);
                }
            }
            return list;
        }

        /// <summary>
        /// Gets a value indicating whether the document has a structure tree (Tagged PDF).
        /// </summary>
        /// <value>True if the document has a structure tree, false otherwise.</value>
        /// <exception cref="ObjectDisposedException">Thrown if the document has been disposed.</exception>
        public bool HasStructureTree
        {
            get
            {
                using var scope = EnterRead();
                return NativeMethods.PdfDocumentHasStructureTree(_handle);
            }
        }

        /// <summary>
        /// Extracts text from a page with automatic reading order detection.
        /// </summary>
        /// <param name="pageIndex">The page index (0-based).</param>
        /// <returns>
        /// The extracted text as a managed <see cref="string"/>. The native
        /// layer returns UTF-8, which is decoded to .NET's native UTF-16 here,
        /// so <see cref="string.Length"/> reports UTF-16 code units, not
        /// bytes. Use <c>System.Text.Encoding.UTF8.GetByteCount(text)</c> if
        /// you need the byte count (e.g. to compare against Go's
        /// <c>len(string)</c> or Rust's <c>String::len()</c>).
        /// </returns>
        /// <exception cref="ArgumentOutOfRangeException">Thrown if <paramref name="pageIndex"/> is out of range.</exception>
        /// <exception cref="ObjectDisposedException">Thrown if the document has been disposed.</exception>
        /// <exception cref="PdfException">Thrown if text extraction fails.</exception>
        public string ExtractText(int pageIndex)
        {
            using var scope = EnterRead();
            if (pageIndex < 0 || pageIndex >= PageCount)
                throw new ArgumentOutOfRangeException(nameof(pageIndex));
            var ptr = NativeMethods.PdfDocumentExtractText(_handle, pageIndex, out var errorCode);
            return ExceptionMapper.TakeString(ptr, errorCode);
        }

        /// <summary>
        /// Extracts the structured layout of a page as a JSON string.
        /// </summary>
        /// <remarks>
        /// The returned JSON is a serialized <c>StructuredPage</c>:
        /// <c>{page_index, page_width, page_height, regions:[{kind, text, bbox,
        /// spans, column_index}]}</c>. As with <see cref="ExtractText(int)"/>,
        /// the raw payload (here, JSON) is returned rather than parsed, so no
        /// JSON dependency is imposed on the binding — deserialize with the JSON
        /// library of your choice.
        /// </remarks>
        /// <param name="page">The page index (0-based).</param>
        /// <returns>The structured page serialized as a JSON <see cref="string"/>.</returns>
        /// <exception cref="ArgumentOutOfRangeException">Thrown if <paramref name="page"/> is out of range.</exception>
        /// <exception cref="ObjectDisposedException">Thrown if the document has been disposed.</exception>
        /// <exception cref="PdfException">Thrown if structured extraction fails.</exception>
        public string ExtractStructured(int page)
        {
            using var scope = EnterRead();
            if (page < 0 || page >= PageCount)
                throw new ArgumentOutOfRangeException(nameof(page));
            var ptr = NativeMethods.PdfDocumentExtractStructuredToJson(_handle, page, out var errorCode);
            return ExceptionMapper.TakeString(ptr, errorCode);
        }

        /// <summary>Cheap per-page text-vs-OCR classification → JSON
        /// PageClassification (the frozen cross-binding envelope).</summary>
        public string ClassifyPage(int pageIndex)
        {
            using var scope = EnterRead();
            if (pageIndex < 0 || pageIndex >= PageCount)
                throw new ArgumentOutOfRangeException(nameof(pageIndex));
            var ptr = NativeMethods.PdfDocumentClassifyPage(_handle, pageIndex, out var errorCode);
            return ExceptionMapper.TakeString(ptr, errorCode);
        }

        /// <summary>Cheap whole-document classification → JSON
        /// DocumentClassification (per-page kinds + pages_needing_ocr).</summary>
        public string ClassifyDocument()
        {
            using var scope = EnterRead();
            var ptr = NativeMethods.PdfDocumentClassifyDocument(_handle, out var errorCode);
            return ExceptionMapper.TakeString(ptr, errorCode);
        }

        /// <summary>The document's structured diagnostics as the raw C ABI JSON
        /// array ("[]" when there are none). Prefer <see cref="StructuredWarnings"/>,
        /// which returns records; this is for callers forwarding the wire format
        /// verbatim. Non-destructive: a later call returns the same entries plus
        /// any raised since. Each entry's snake_case <c>category</c> token is
        /// open-ended — tolerate unknown ones.</summary>
        public string StructuredWarningsJson()
        {
            using var scope = EnterRead();
            var ptr = NativeMethods.PdfDocumentStructuredWarnings(_handle, out var errorCode);
            return ExceptionMapper.TakeString(ptr, errorCode);
        }

        /// <summary>As <see cref="StructuredWarningsJson"/>, but drains: the returned
        /// entries are removed, so a batch pipeline can read per document without
        /// the sink growing across the run.</summary>
        public string TakeStructuredWarningsJson()
        {
            using var scope = EnterRead();
            var ptr = NativeMethods.PdfDocumentTakeStructuredWarnings(_handle, out var errorCode);
            return ExceptionMapper.TakeString(ptr, errorCode);
        }

        /// <summary>The document's structured diagnostics as records.
        /// Non-destructive: a later call returns the same entries plus any
        /// raised since.</summary>
        /// <remarks>Each <see cref="PdfWarning.Category"/> is an open string, not
        /// an enum: the underlying category set gains variants in minor releases,
        /// and an unrecognised token is returned verbatim rather than rejected.</remarks>
        public System.Collections.Generic.IReadOnlyList<PdfWarning> StructuredWarnings() =>
            WarningParser.Parse(StructuredWarningsJson());

        /// <summary>As <see cref="StructuredWarnings"/>, but drains: the returned
        /// entries are removed, so a batch pipeline can read per document without
        /// the sink growing across the run.</summary>
        public System.Collections.Generic.IReadOnlyList<PdfWarning> TakeStructuredWarnings() =>
            WarningParser.Parse(TakeStructuredWarningsJson());

        /// <summary>One-shot auto text extraction — graceful
        /// native fallback (never an opaque OCR error).</summary>
        public string ExtractTextAuto(int pageIndex)
        {
            using var scope = EnterRead();
            if (pageIndex < 0 || pageIndex >= PageCount)
                throw new ArgumentOutOfRangeException(nameof(pageIndex));
            var ptr = NativeMethods.PdfDocumentExtractTextAuto(_handle, pageIndex, out var errorCode);
            return ExceptionMapper.TakeString(ptr, errorCode);
        }

        /// <summary>Rich per-page extraction → JSON PageExtraction
        /// (per-region bbox + typed reason). <paramref name="optionsJson"/>
        /// is `{}`-tolerant AutoExtractOptions; null/empty → defaults.</summary>
        public string ExtractPageAuto(int pageIndex, string? optionsJson = null)
        {
            using var scope = EnterRead();
            if (pageIndex < 0 || pageIndex >= PageCount)
                throw new ArgumentOutOfRangeException(nameof(pageIndex));
            var ptr = NativeMethods.PdfDocumentExtractPageAuto(
                _handle, pageIndex, optionsJson ?? string.Empty, out var errorCode);
            return ExceptionMapper.TakeString(ptr, errorCode);
        }

        /// <summary>
        /// Asynchronously extracts text from a page.
        /// </summary>
        /// <remarks>
        /// This runs the blocking native call on a thread-pool thread for the whole
        /// call, so budget pool threads when many run at once. The token is checked
        /// before the call starts only: the library has no cancellation, so a call
        /// that has begun runs to completion and its result is then discarded.
        /// </remarks>
        /// <param name="pageIndex">The page index (0-based).</param>
        /// <param name="cancellationToken">A cancellation token.</param>
        /// <returns>A task that yields the extracted text.</returns>
        /// <exception cref="ArgumentOutOfRangeException">Thrown if <paramref name="pageIndex"/> is out of range.</exception>
        /// <exception cref="OperationCanceledException">Thrown if the operation is cancelled.</exception>
        public Task<string> ExtractTextAsync(int pageIndex, CancellationToken cancellationToken = default)
        {
            return Task.Run(() =>
            {
                cancellationToken.ThrowIfCancellationRequested();
                return ExtractText(pageIndex);
            }, cancellationToken);
        }

        /// <summary>
        /// Converts a page to Markdown format.
        /// </summary>
        /// <param name="pageIndex">The page index (0-based).</param>
        /// <returns>The page content as Markdown.</returns>
        /// <exception cref="ArgumentOutOfRangeException">Thrown if <paramref name="pageIndex"/> is out of range.</exception>
        /// <exception cref="ObjectDisposedException">Thrown if the document has been disposed.</exception>
        /// <exception cref="PdfException">Thrown if conversion fails.</exception>
        public string ToMarkdown(int pageIndex)
        {
            // A read: the C ABI takes the document shared (handle_ref), and the caches
            // Markdown fills (structure tree, fonts, page objects) are behind locks.
            using var scope = EnterRead();
            if (pageIndex < 0 || pageIndex >= PageCount)
                throw new ArgumentOutOfRangeException(nameof(pageIndex));
            var ptr = NativeMethods.PdfDocumentToMarkdown(_handle, pageIndex, out var errorCode);
            return ExceptionMapper.TakeString(ptr, errorCode);
        }

        /// <summary>
        /// Converts all pages to Markdown format.
        /// </summary>
        /// <returns>The document content as Markdown.</returns>
        /// <exception cref="ObjectDisposedException">Thrown if the document has been disposed.</exception>
        /// <exception cref="PdfException">Thrown if conversion fails.</exception>
        public string ToMarkdownAll()
        {
            // A read, as ToMarkdown.
            using var scope = EnterRead();
            var ptr = NativeMethods.PdfDocumentToMarkdownAll(_handle, out var errorCode);
            return ExceptionMapper.TakeString(ptr, errorCode);
        }

        /// <summary>
        /// Converts a page to HTML format.
        /// </summary>
        /// <param name="pageIndex">The page index (0-based).</param>
        /// <returns>The page content as HTML.</returns>
        /// <exception cref="ArgumentOutOfRangeException">Thrown if <paramref name="pageIndex"/> is out of range.</exception>
        /// <exception cref="ObjectDisposedException">Thrown if the document has been disposed.</exception>
        /// <exception cref="PdfException">Thrown if conversion fails.</exception>
        public string ToHtml(int pageIndex)
        {
            using var scope = EnterRead();
            if (pageIndex < 0 || pageIndex >= PageCount)
                throw new ArgumentOutOfRangeException(nameof(pageIndex));
            var ptr = NativeMethods.PdfDocumentToHtml(_handle, pageIndex, out var errorCode);
            return ExceptionMapper.TakeString(ptr, errorCode);
        }

        /// <summary>
        /// Converts a page to plain text format.
        /// </summary>
        /// <param name="pageIndex">The page index (0-based).</param>
        /// <returns>The page content as plain text.</returns>
        /// <exception cref="ArgumentOutOfRangeException">Thrown if <paramref name="pageIndex"/> is out of range.</exception>
        /// <exception cref="ObjectDisposedException">Thrown if the document has been disposed.</exception>
        /// <exception cref="PdfException">Thrown if conversion fails.</exception>
        public string ToPlainText(int pageIndex)
        {
            using var scope = EnterRead();
            if (pageIndex < 0 || pageIndex >= PageCount)
                throw new ArgumentOutOfRangeException(nameof(pageIndex));
            var ptr = NativeMethods.PdfDocumentToPlainText(_handle, pageIndex, out var errorCode);
            return ExceptionMapper.TakeString(ptr, errorCode);
        }

        // ================================================================
        // v0.3.23 New Methods
        // ================================================================

        /// <summary>Extracts text from all pages.</summary>
        public string ExtractAllText()
        {
            using var scope = EnterRead();
            var ptr = NativeMethods.pdf_document_extract_all_text(_handle.Ptr, out var errorCode);
            return ExceptionMapper.TakeString(ptr, errorCode);
        }

        /// <summary>Converts all pages to HTML.</summary>
        public string ToHtmlAll()
        {
            using var scope = EnterRead();
            var ptr = NativeMethods.pdf_document_to_html_all(_handle.Ptr, out var errorCode);
            return ExceptionMapper.TakeString(ptr, errorCode);
        }

        /// <summary>Converts all pages to plain text.</summary>
        public string ToPlainTextAll()
        {
            using var scope = EnterRead();
            var ptr = NativeMethods.pdf_document_to_plain_text_all(_handle.Ptr, out var errorCode);
            return ExceptionMapper.TakeString(ptr, errorCode);
        }

        private delegate IntPtr ConvertToBytesNative(NativeHandle handle, out nuint dataLen, out int errorCode);

        // Holds the shared lock for the whole native call so Dispose cannot free the
        // handle while the conversion is running.
        private byte[] ConvertToBytes(ConvertToBytesNative convert)
        {
            using var scope = EnterRead();
            var data = convert(_handle, out var dataLen, out var errorCode);
            ExceptionMapper.ThrowIfError(errorCode);
            if (data == IntPtr.Zero) return Array.Empty<byte>();
            var len = checked((int)dataLen);
            var bytes = new byte[len];
            System.Runtime.InteropServices.Marshal.Copy(data, bytes, 0, len);
            NativeMethods.FreeBytes(data);
            return bytes;
        }

        /// <summary>Converts the entire PDF to DOCX bytes.</summary>
        public byte[] ToDocxBytes() => ConvertToBytes(NativeMethods.PdfDocumentToDocx);

        /// <summary>Converts the entire PDF to PPTX bytes.</summary>
        public byte[] ToPptxBytes() => ConvertToBytes(NativeMethods.PdfDocumentToPptx);

        /// <summary>Converts the entire PDF to XLSX bytes.</summary>
        public byte[] ToXlsxBytes() => ConvertToBytes(NativeMethods.PdfDocumentToXlsx);

        /// <summary>Opens a PDF document converted from DOCX bytes.</summary>
        public static PdfDocument OpenFromDocxBytes(byte[] data)
        {
            ArgumentNullException.ThrowIfNull(data);
            var handle = NativeMethods.PdfDocumentOpenFromDocxBytes(data, (nuint)data.Length, out var errorCode);
            ExceptionMapper.ThrowIfError(errorCode);
            return new PdfDocument(handle);
        }

        /// <summary>Opens a PDF document converted from PPTX bytes.</summary>
        public static PdfDocument OpenFromPptxBytes(byte[] data)
        {
            ArgumentNullException.ThrowIfNull(data);
            var handle = NativeMethods.PdfDocumentOpenFromPptxBytes(data, (nuint)data.Length, out var errorCode);
            ExceptionMapper.ThrowIfError(errorCode);
            return new PdfDocument(handle);
        }

        /// <summary>Opens a PDF document converted from XLSX bytes.</summary>
        public static PdfDocument OpenFromXlsxBytes(byte[] data)
        {
            ArgumentNullException.ThrowIfNull(data);
            var handle = NativeMethods.PdfDocumentOpenFromXlsxBytes(data, (nuint)data.Length, out var errorCode);
            ExceptionMapper.ThrowIfError(errorCode);
            return new PdfDocument(handle);
        }

        /// <summary>Checks if the document is encrypted.</summary>
        public bool IsEncrypted
        {
            get
            {
                using var scope = EnterRead();
                return NativeMethods.pdf_document_is_encrypted(_handle.Ptr);
            }
        }

        /// <summary>Authenticates with a password. Returns true if successful.</summary>
        public bool Authenticate(string password)
        {
            ArgumentNullException.ThrowIfNull(password);
            using var scope = EnterWrite();
            var accepted = NativeMethods.pdf_document_authenticate(_handle.Ptr, password, out var errorCode);
            ExceptionMapper.ThrowIfError(errorCode);
            return accepted;
        }

        /// <summary>Checks if the document has XFA forms.</summary>
        public bool HasXfa
        {
            get
            {
                using var scope = EnterRead();
                return NativeMethods.pdf_document_has_xfa(_handle.Ptr);
            }
        }

        /// <summary>Extracts text from a rectangular region on a page.</summary>
        public string ExtractTextInRect(int pageIndex, float x, float y, float width, float height)
        {
            using var scope = EnterRead();
            var ptr = NativeMethods.pdf_document_extract_text_in_rect(_handle.Ptr, pageIndex, x, y, width, height, out var errorCode);
            return ExceptionMapper.TakeString(ptr, errorCode);
        }

        /// <summary>Removes repeated headers across pages. Returns count removed.</summary>
        public int RemoveHeaders(float threshold = 0.8f)
        {
            using var scope = EnterWrite();
            var n = NativeMethods.pdf_document_remove_headers(_handle.Ptr, threshold, out var errorCode);
            ExceptionMapper.ThrowIfError(errorCode);
            return n;
        }

        /// <summary>Removes repeated footers across pages. Returns count removed.</summary>
        public int RemoveFooters(float threshold = 0.8f)
        {
            using var scope = EnterWrite();
            var n = NativeMethods.pdf_document_remove_footers(_handle.Ptr, threshold, out var errorCode);
            ExceptionMapper.ThrowIfError(errorCode);
            return n;
        }

        /// <summary>Removes headers and footers. Returns count removed.</summary>
        public int RemoveArtifacts(float threshold = 0.8f)
        {
            using var scope = EnterWrite();
            var n = NativeMethods.pdf_document_remove_artifacts(_handle.Ptr, threshold, out var errorCode);
            ExceptionMapper.ThrowIfError(errorCode);
            return n;
        }

        /// <summary>Opens a PDF with password.</summary>
        /// <exception cref="PdfOxide.Exceptions.InvalidPassword">The password does not open the document.</exception>
        public static PdfDocument OpenWithPassword(string path, string password)
        {
            var doc = Open(path);
            try
            {
                if (!doc.Authenticate(password))
                {
                    throw new PdfOxide.Exceptions.InvalidPassword("The password does not open the document.");
                }
                return doc;
            }
            catch
            {
                doc.Dispose();
                throw;
            }
        }

        /// <summary>Extracts words from a page. Returns handle-based results (use NativeMethods directly for now).</summary>
        public (string Text, float X, float Y, float W, float H, long Sequence, float RotationDegrees)[] ExtractWords(int pageIndex)
        {
            using var scope = EnterRead();
            var handle = NativeMethods.pdf_document_extract_words(_handle.Ptr, pageIndex, out var errorCode);
            ExceptionMapper.ThrowIfError(errorCode);
            if (handle == IntPtr.Zero) return Array.Empty<(string, float, float, float, float, long, float)>();
            try
            {
                return WordRecords(handle);
            }
            finally { NativeMethods.pdf_oxide_word_list_free(handle); }
        }

        /// <summary>Every word of a native word list, read in one call.</summary>
        private static unsafe (string Text, float X, float Y, float W, float H, long Sequence, float RotationDegrees)[] WordRecords(IntPtr handle)
        {
            var records = NativeMethods.pdf_oxide_word_list_records(handle, out var count, out var errorCode);
            ExceptionMapper.ThrowIfError(errorCode);
            var results = new (string, float, float, float, float, long, float)[count];
            for (int i = 0; i < count; i++)
            {
                ref readonly var r = ref records[i];
                results[i] = (r.Text.ToManaged(), r.X, r.Y, r.Width, r.Height, r.Sequence, r.RotationDegrees);
            }
            return results;
        }

        /// <summary>Extracts text lines from a page.</summary>
        public (string Text, float X, float Y, float W, float H)[] ExtractTextLines(int pageIndex)
        {
            using var scope = EnterRead();
            var handle = NativeMethods.pdf_document_extract_text_lines(_handle.Ptr, pageIndex, out var errorCode);
            ExceptionMapper.ThrowIfError(errorCode);
            if (handle == IntPtr.Zero) return Array.Empty<(string, float, float, float, float)>();
            try
            {
                unsafe
                {
                    var records = NativeMethods.pdf_oxide_line_list_records(handle, out var count, out var code);
                    ExceptionMapper.ThrowIfError(code);
                    var results = new (string, float, float, float, float)[count];
                    for (int i = 0; i < count; i++)
                    {
                        ref readonly var r = ref records[i];
                        results[i] = (r.Text.ToManaged(), r.X, r.Y, r.Width, r.Height);
                    }
                    return results;
                }
            }
            finally { NativeMethods.pdf_oxide_line_list_free(handle); }
        }

        /// <summary>Extracts tables from a page. Returns row/col counts per table.</summary>
        public Table[] ExtractTables(int pageIndex)
        {
            using var scope = EnterRead();
            var handle = NativeMethods.pdf_document_extract_tables(_handle.Ptr, pageIndex, out var errorCode);
            ExceptionMapper.ThrowIfError(errorCode);
            if (handle == IntPtr.Zero) return Array.Empty<Table>();
            try
            {
                unsafe
                {
                    var records = NativeMethods.pdf_oxide_table_list_records(handle, out var count, out var code);
                    ExceptionMapper.ThrowIfError(code);
                    var results = new Table[count];
                    for (int i = 0; i < count; i++)
                    {
                        ref readonly var t = ref records[i];
                        var rows = t.RowCount;
                        var cols = t.ColCount;
                        var cells = new string[rows, cols];
                        for (int r = 0; r < rows; r++)
                            for (int c = 0; c < cols; c++)
                                // A cell past the end of its row is absent: empty.
                                cells[r, c] = t.Cells == null ? string.Empty : t.Cells[(long)r * cols + c].ToManaged();
                        results[i] = new Table(rows, cols, t.HasHeader != 0, cells);
                    }
                    return results;
                }
            }
            finally { NativeMethods.pdf_oxide_table_list_free(handle); }
        }

        /// <summary>Searches all pages for text. Returns results with page index and bounding box.</summary>
        public (int Page, string Text, float X, float Y, float W, float H)[] SearchAll(string text, bool caseSensitive = false)
        {
            ArgumentNullException.ThrowIfNull(text);
            using var scope = EnterRead();
            var resultsHandle = NativeMethods.pdf_document_search_all(_handle.Ptr, text, caseSensitive, out var errorCode);
            ExceptionMapper.ThrowIfError(errorCode);
            if (resultsHandle == IntPtr.Zero) return Array.Empty<(int, string, float, float, float, float)>();
            try
            {
                return DecodeSearchResults(resultsHandle);
            }
            finally { NativeMethods.pdf_oxide_search_result_free(resultsHandle); }
        }

        /// <summary>Searches a specific page for text.</summary>
        public (int Page, string Text, float X, float Y, float W, float H)[] SearchPage(int pageIndex, string text, bool caseSensitive = false)
        {
            ArgumentNullException.ThrowIfNull(text);
            using var scope = EnterRead();
            var resultsHandle = NativeMethods.pdf_document_search_page(_handle.Ptr, pageIndex, text, caseSensitive, out var errorCode);
            ExceptionMapper.ThrowIfError(errorCode);
            if (resultsHandle == IntPtr.Zero) return Array.Empty<(int, string, float, float, float, float)>();
            try
            {
                return DecodeSearchResults(resultsHandle);
            }
            finally { NativeMethods.pdf_oxide_search_result_free(resultsHandle); }
        }

        /// <summary>
        /// Searches all pages for text, giving each match the box of every text
        /// run it touches (<see cref="SearchMatch.SpanBoxes"/>) and whether
        /// those boxes were measured from the glyphs.
        /// </summary>
        public SearchMatch[] SearchAllMatches(string text, bool caseSensitive = false)
        {
            ArgumentNullException.ThrowIfNull(text);
            using var scope = EnterRead();
            var resultsHandle = NativeMethods.pdf_document_search_all(_handle.Ptr, text, caseSensitive, out var errorCode);
            ExceptionMapper.ThrowIfError(errorCode);
            if (resultsHandle == IntPtr.Zero) return Array.Empty<SearchMatch>();
            try
            {
                return DecodeSearchMatches(resultsHandle);
            }
            finally { NativeMethods.pdf_oxide_search_result_free(resultsHandle); }
        }

        /// <summary>
        /// Searches one page for text, as <see cref="SearchAllMatches"/> does.
        /// </summary>
        public SearchMatch[] SearchPageMatches(int pageIndex, string text, bool caseSensitive = false)
        {
            ArgumentNullException.ThrowIfNull(text);
            using var scope = EnterRead();
            var resultsHandle = NativeMethods.pdf_document_search_page(_handle.Ptr, pageIndex, text, caseSensitive, out var errorCode);
            ExceptionMapper.ThrowIfError(errorCode);
            if (resultsHandle == IntPtr.Zero) return Array.Empty<SearchMatch>();
            try
            {
                return DecodeSearchMatches(resultsHandle);
            }
            finally { NativeMethods.pdf_oxide_search_result_free(resultsHandle); }
        }

        private static SearchMatch[] DecodeSearchMatches(IntPtr handle)
        {
            int count = NativeMethods.pdf_oxide_search_result_count(handle);
            var matches = new SearchMatch[Math.Max(count, 0)];
            for (int i = 0; i < matches.Length; i++)
            {
                var textPtr = NativeMethods.pdf_oxide_search_result_get_text(handle, i, out var err);
                ExceptionMapper.ThrowIfError(err);
                var matchText = StringMarshaler.PtrToStringAndFree(textPtr);
                int page = NativeMethods.pdf_oxide_search_result_get_page(handle, i, out err);
                ExceptionMapper.ThrowIfError(err);
                NativeMethods.pdf_oxide_search_result_get_bbox(handle, i, out var x, out var y, out var w, out var h, out err);
                ExceptionMapper.ThrowIfError(err);
                int boxCount = NativeMethods.pdf_oxide_search_result_get_span_box_count(handle, i, out err);
                ExceptionMapper.ThrowIfError(err);
                var boxes = new SearchBox[Math.Max(boxCount, 0)];
                for (int b = 0; b < boxes.Length; b++)
                {
                    NativeMethods.pdf_oxide_search_result_get_span_box(handle, i, b, out var bx, out var by, out var bw, out var bh, out err);
                    ExceptionMapper.ThrowIfError(err);
                    boxes[b] = new SearchBox(bx, by, bw, bh);
                }
                bool measured = NativeMethods.pdf_oxide_search_result_get_bbox_from_glyphs(handle, i, out err);
                ExceptionMapper.ThrowIfError(err);
                matches[i] = new SearchMatch(page, matchText, x, y, w, h, boxes, measured);
            }
            return matches;
        }

        /// <summary>
        /// Builds the search index for every page up front, instead of the lazy
        /// per-page build <see cref="SearchAll"/>/<see cref="SearchPage"/> otherwise do on first use.
        /// </summary>
        public void PrepareSearch()
        {
            using var scope = EnterRead();
            NativeMethods.pdf_document_prepare_search(_handle.Ptr, out var errorCode);
            ExceptionMapper.ThrowIfError(errorCode);
        }

        /// <summary>
        /// Drops the cached search index, if any, freeing its memory.
        /// <see cref="SearchAll"/>/<see cref="SearchPage"/> rebuild it lazily on next use.
        /// </summary>
        public void ClearSearchIndex()
        {
            using var scope = EnterRead();
            NativeMethods.pdf_document_clear_search_index(_handle.Ptr, out var errorCode);
            ExceptionMapper.ThrowIfError(errorCode);
        }

        // One FFI crossing → Rust serializes the entire result list to JSON →
        // System.Text.Json decodes it. Matches the Go binding pattern and is
        // O(1) FFI calls instead of O(count × 4) per-field calls.
        private static (int Page, string Text, float X, float Y, float W, float H)[] DecodeSearchResults(IntPtr handle)
        {
            var jsonPtr = NativeMethods.PdfOxideSearchResultsToJson(handle, out var jsonErr);
            ExceptionMapper.ThrowIfError(jsonErr);
            if (jsonPtr == IntPtr.Zero) return Array.Empty<(int, string, float, float, float, float)>();

            string json;
            try
            {
                json = StringMarshaler.PtrToString(jsonPtr);
            }
            finally
            {
                NativeMethods.FreeString(jsonPtr);
            }

            using var doc = System.Text.Json.JsonDocument.Parse(json);
            var arr = doc.RootElement;
            var results = new (int, string, float, float, float, float)[arr.GetArrayLength()];
            int idx = 0;
            foreach (var el in arr.EnumerateArray())
            {
                results[idx++] = (
                    el.GetProperty("page").GetInt32(),
                    el.GetProperty("text").GetString() ?? string.Empty,
                    el.GetProperty("x").GetSingle(),
                    el.GetProperty("y").GetSingle(),
                    el.GetProperty("width").GetSingle(),
                    el.GetProperty("height").GetSingle());
            }
            return results;
        }

        /// <summary>Gets page labels as JSON.</summary>
        public string GetPageLabels()
        {
            using var scope = EnterRead();
            var ptr = NativeMethods.pdf_document_get_page_labels(_handle.Ptr, out var errorCode);
            return ExceptionMapper.TakeString(ptr, errorCode);
        }

        /// <summary>Gets XMP metadata as JSON.</summary>
        public string GetXmpMetadata()
        {
            using var scope = EnterRead();
            var ptr = NativeMethods.pdf_document_get_xmp_metadata(_handle.Ptr, out var errorCode);
            return ExceptionMapper.TakeString(ptr, errorCode);
        }

        /// <summary>
        /// Gets the document information dictionary (<c>/Info</c>): title,
        /// author, subject, keywords, creator, producer, creation and
        /// modification dates. Entries the document does not carry are <c>null</c>.
        /// </summary>
        public DocumentInfo GetDocumentInfo()
        {
            using var scope = EnterRead();
            var ptr = NativeMethods.pdf_document_get_info_json(_handle.Ptr, out var errorCode);
            return DocumentInfo.FromJson(ExceptionMapper.TakeString(ptr, errorCode));
        }

        /// <summary>
        /// Gets the catalog's viewer settings (ISO 32000-1 §7.7.2 Table 28,
        /// §12.2 Table 150) as a JSON object: <c>page_mode</c>,
        /// <c>page_layout</c>, <c>preferences</c> (<c>hide_toolbar</c>,
        /// <c>fit_window</c>, <c>right_to_left</c>, ...), <c>uri_base</c>,
        /// <c>needs_rendering</c>, <c>requirements</c>, <c>permissions</c>,
        /// <c>legal</c> and <c>collection</c>. An entry the document leaves
        /// out reads as its default.
        /// </summary>
        public System.Text.Json.JsonElement GetViewerSettings()
        {
            using var scope = EnterRead();
            var ptr = NativeMethods.pdf_document_get_viewer_settings(_handle.Ptr, out var errorCode);
            using var json = System.Text.Json.JsonDocument.Parse(ExceptionMapper.TakeString(ptr, errorCode));
            return json.RootElement.Clone();
        }

        /// <summary>
        /// Gets the page's <c>/MediaBox</c>: the bounds of the physical medium, clipped to the media box, in default user space units.
        /// </summary>
        /// <exception cref="PdfOxide.Exceptions.PdfException">The page index is out of range or the page cannot be read.</exception>
        public PdfOxide.Geometry.Rect GetMediaBox(int pageIndex)
        {
            using var scope = EnterRead();
            NativeMethods.pdf_page_get_media_box(_handle.Ptr, pageIndex, out var x, out var y, out var w, out var h, out var errorCode);
            ExceptionMapper.ThrowIfError(errorCode);
            return new PdfOxide.Geometry.Rect(x, y, w, h);
        }

        /// <summary>
        /// Gets the page's <c>/CropBox</c>, the region shown or printed (default: the media box), clipped to the media box, in default user space units.
        /// </summary>
        /// <exception cref="PdfOxide.Exceptions.PdfException">The page index is out of range or the page cannot be read.</exception>
        public PdfOxide.Geometry.Rect GetCropBox(int pageIndex)
        {
            using var scope = EnterRead();
            NativeMethods.pdf_page_get_crop_box(_handle.Ptr, pageIndex, out var x, out var y, out var w, out var h, out var errorCode);
            ExceptionMapper.ThrowIfError(errorCode);
            return new PdfOxide.Geometry.Rect(x, y, w, h);
        }

        /// <summary>
        /// Gets the page's <c>/ArtBox</c>, the meaningful content (default: the crop box), clipped to the media box, in default user space units.
        /// </summary>
        /// <exception cref="PdfOxide.Exceptions.PdfException">The page index is out of range or the page cannot be read.</exception>
        public PdfOxide.Geometry.Rect GetArtBox(int pageIndex)
        {
            using var scope = EnterRead();
            NativeMethods.pdf_page_get_art_box(_handle.Ptr, pageIndex, out var x, out var y, out var w, out var h, out var errorCode);
            ExceptionMapper.ThrowIfError(errorCode);
            return new PdfOxide.Geometry.Rect(x, y, w, h);
        }

        /// <summary>
        /// Gets the page's <c>/BleedBox</c>, the clip for production output (default: the crop box), clipped to the media box, in default user space units.
        /// </summary>
        /// <exception cref="PdfOxide.Exceptions.PdfException">The page index is out of range or the page cannot be read.</exception>
        public PdfOxide.Geometry.Rect GetBleedBox(int pageIndex)
        {
            using var scope = EnterRead();
            NativeMethods.pdf_page_get_bleed_box(_handle.Ptr, pageIndex, out var x, out var y, out var w, out var h, out var errorCode);
            ExceptionMapper.ThrowIfError(errorCode);
            return new PdfOxide.Geometry.Rect(x, y, w, h);
        }

        /// <summary>
        /// Gets the page's <c>/TrimBox</c>, the finished page after trimming (default: the crop box), clipped to the media box, in default user space units.
        /// </summary>
        /// <exception cref="PdfOxide.Exceptions.PdfException">The page index is out of range or the page cannot be read.</exception>
        public PdfOxide.Geometry.Rect GetTrimBox(int pageIndex)
        {
            using var scope = EnterRead();
            NativeMethods.pdf_page_get_trim_box(_handle.Ptr, pageIndex, out var x, out var y, out var w, out var h, out var errorCode);
            ExceptionMapper.ThrowIfError(errorCode);
            return new PdfOxide.Geometry.Rect(x, y, w, h);
        }

        /// <summary>
        /// Gets what the document does when opened (the catalog's
        /// <c>/OpenAction</c>) as a JSON object, or <c>null</c> when it has
        /// none: <c>kind</c> is <c>destination</c> (with a <c>destination</c>
        /// whose <c>type</c> is <c>explicit</c>, with a 0-based <c>page</c>,
        /// <c>fit</c> and <c>params</c>, or <c>named</c>, with a <c>name</c>)
        /// or <c>action</c> (with an <c>action</c> whose <c>type</c> is the
        /// PDF action name, e.g. <c>URI</c>).
        /// </summary>
        public System.Text.Json.JsonElement? GetOpenAction()
        {
            using var scope = EnterRead();
            var ptr = NativeMethods.pdf_document_get_open_action(_handle.Ptr, out var errorCode);
            using var json = System.Text.Json.JsonDocument.Parse(ExceptionMapper.TakeString(ptr, errorCode));
            return json.RootElement.ValueKind == System.Text.Json.JsonValueKind.Null
                ? null
                : json.RootElement.Clone();
        }

        /// <summary>
        /// One read of the C ABI's <c>pdf_document_read_json</c>, parsed; null for a
        /// JSON null. Byte strings are base64 text.
        /// </summary>
        private System.Text.Json.JsonElement? ReadJson(string name, int pageIndex, string? arg)
        {
            using var scope = EnterRead();
            var ptr = NativeMethods.pdf_document_read_json(_handle.Ptr, name, pageIndex, arg, out var errorCode);
            using var json = System.Text.Json.JsonDocument.Parse(ExceptionMapper.TakeString(ptr, errorCode));
            return json.RootElement.ValueKind == System.Text.Json.JsonValueKind.Null
                ? null
                : json.RootElement.Clone();
        }

        /// <summary>The document information with the XMP metadata's precedence applied.</summary>
        public System.Text.Json.JsonElement? GetEffectiveMetadata() => ReadJson("effective_metadata", -1, null);

        /// <summary>The trailer /ID pair as two base64 strings, or null.</summary>
        public System.Text.Json.JsonElement? GetFileIdentifier() => ReadJson("file_identifier", -1, null);

        /// <summary>The optional content properties (/OCProperties), or null.</summary>
        public System.Text.Json.JsonElement? GetOptionalContent() => ReadJson("optional_content", -1, null);

        /// <summary>The catalog's additional actions (/AA) as [{event, action}].</summary>
        public System.Text.Json.JsonElement? GetDocumentAdditionalActions() => ReadJson("document_actions", -1, null);

        /// <summary>The /Lock and /SV entries of each signature field.</summary>
        public System.Text.Json.JsonElement? GetSignatureFieldConstraints() => ReadJson("signature_field_constraints", -1, null);

        /// <summary>The developer extensions the catalog declares (/Extensions).</summary>
        public System.Text.Json.JsonElement? GetPdfExtensions() => ReadJson("extensions", -1, null);

        /// <summary>The items of a portable collection.</summary>
        public System.Text.Json.JsonElement? GetCollectionItems() => ReadJson("collection_items", -1, null);

        /// <summary>The alternate presentations (slide shows).</summary>
        public System.Text.Json.JsonElement? GetAlternatePresentations() => ReadJson("alternate_presentations", -1, null);

        /// <summary>The related-files arrays (/RF) of the embedded files.</summary>
        public System.Text.Json.JsonElement? GetRelatedFiles() => ReadJson("related_files", -1, null);

        /// <summary>The document-level JavaScript as [{name, script}].</summary>
        public System.Text.Json.JsonElement? GetDocumentJavascript() => ReadJson("document_javascript", -1, null);

        /// <summary>The web capture information, or null.</summary>
        public System.Text.Json.JsonElement? GetWebCapture() => ReadJson("web_capture", -1, null);

        /// <summary>The entries of one name tree, by its key (Dests, AP, JavaScript, Pages, Templates, IDS, URLS, EmbeddedFiles, AlternatePresentations, Renditions).</summary>
        public System.Text.Json.JsonElement? GetNameTree(string tree) => ReadJson("name_tree", -1, tree);

        /// <summary>The structure element with this /ID, or null.</summary>
        public System.Text.Json.JsonElement? GetStructureElementById(string id) => ReadJson("structure_element", -1, id);

        /// <summary>The associated files (/AF) of a page, or of the document when no page is given.</summary>
        public System.Text.Json.JsonElement? GetAssociatedFiles(int? pageIndex = null) => ReadJson("associated_files", pageIndex ?? -1, null);

        /// <summary>The page-piece data (/PieceInfo) of a page, or of the document when no page is given.</summary>
        public System.Text.Json.JsonElement? GetPieceInfo(int? pageIndex = null) => ReadJson("piece_info", pageIndex ?? -1, null);

        /// <summary>The page's own XMP metadata, or null.</summary>
        public System.Text.Json.JsonElement? GetPageXmpMetadata(int pageIndex) => ReadJson("xmp_metadata", pageIndex, null);

        /// <summary>The page's thumbnail as {width, height, png}, or null.</summary>
        public System.Text.Json.JsonElement? GetPageThumbnail(int pageIndex) => ReadJson("thumbnail", pageIndex, null);

        /// <summary>The page's transition (/Trans), or null.</summary>
        public System.Text.Json.JsonElement? GetPageTransition(int pageIndex) => ReadJson("transition", pageIndex, null);

        /// <summary>The page's user unit (/UserUnit, 1 when absent).</summary>
        public System.Text.Json.JsonElement? GetPageUserUnit(int pageIndex) => ReadJson("user_unit", pageIndex, null);

        /// <summary>The page's tab order (/Tabs), or null.</summary>
        public System.Text.Json.JsonElement? GetPageTabOrder(int pageIndex) => ReadJson("tab_order", pageIndex, null);

        /// <summary>The page's display duration in seconds (/Dur), or null.</summary>
        public System.Text.Json.JsonElement? GetPageDisplayDuration(int pageIndex) => ReadJson("display_duration", pageIndex, null);

        /// <summary>The page's modification date (/LastModified), or null.</summary>
        public System.Text.Json.JsonElement? GetPageLastModified(int pageIndex) => ReadJson("last_modified", pageIndex, null);

        /// <summary>The font descriptors of the page's fonts.</summary>
        public System.Text.Json.JsonElement? GetPageFontDescriptors(int pageIndex) => ReadJson("font_descriptors", pageIndex, null);

        /// <summary>The page's viewports (/VP) and their measures.</summary>
        public System.Text.Json.JsonElement? GetPageViewports(int pageIndex) => ReadJson("viewports", pageIndex, null);

        /// <summary>The page's separation information, or null.</summary>
        public System.Text.Json.JsonElement? GetSeparationInfo(int pageIndex) => ReadJson("separation_info", pageIndex, null);

        /// <summary>The page's box colour information, or null.</summary>
        public System.Text.Json.JsonElement? GetPageBoxColorInfo(int pageIndex) => ReadJson("box_color_info", pageIndex, null);

        /// <summary>The page's additional actions (/AA) as [{event, action}].</summary>
        public System.Text.Json.JsonElement? GetPageAdditionalActions(int pageIndex) => ReadJson("page_actions", pageIndex, null);

        /// <summary>The page's 3D annotations.</summary>
        public System.Text.Json.JsonElement? GetThreeD(int pageIndex) => ReadJson("three_d", pageIndex, null);

        /// <summary>The page's rich media annotations.</summary>
        public System.Text.Json.JsonElement? GetRichMedia(int pageIndex) => ReadJson("rich_media", pageIndex, null);

        /// <summary>
        /// The text spans of a page in <paramref name="order"/>, as the C ABI's element
        /// JSON (<c>type</c>, <c>text</c>, <c>x</c>, <c>y</c>, <c>width</c>, <c>height</c>,
        /// the page-space box and <c>sequence</c>). <see cref="ReadingOrder.ContentStream"/>
        /// gives one span per text run, unmerged, in drawing order.
        /// </summary>
        public System.Text.Json.JsonElement GetPageElements(int pageIndex, ReadingOrder order = ReadingOrder.TopToBottom)
        {
            using var scope = EnterRead();
            var list = NativeMethods.pdf_page_get_elements_with_reading_order(_handle.Ptr, pageIndex, (int)order, out var errorCode);
            ExceptionMapper.ThrowIfError(errorCode);
            try
            {
                var ptr = NativeMethods.PdfOxideElementsToJson(list, out var jsonCode);
                using var json = System.Text.Json.JsonDocument.Parse(ExceptionMapper.TakeString(ptr, jsonCode));
                return json.RootElement.Clone();
            }
            finally { NativeMethods.pdf_oxide_elements_free(list); }
        }

        // The options as a JSON object; a value that is not null, a boolean, a
        // string or a number is refused here rather than sent as something else.
        private static string OptionsJson(System.Collections.Generic.IReadOnlyDictionary<string, object?> options)
        {
            ArgumentNullException.ThrowIfNull(options);
            using var buffer = new MemoryStream();
            using (var writer = new System.Text.Json.Utf8JsonWriter(buffer))
            {
                writer.WriteStartObject();
                foreach (var (key, value) in options)
                {
                    switch (value)
                    {
                        case null: writer.WriteNull(key); break;
                        case bool b: writer.WriteBoolean(key, b); break;
                        case string s: writer.WriteString(key, s); break;
                        case int i: writer.WriteNumber(key, i); break;
                        case long l: writer.WriteNumber(key, l); break;
                        case ulong u: writer.WriteNumber(key, u); break;
                        case double d: writer.WriteNumber(key, d); break;
                        default:
                            throw new ArgumentException(
                                $"conversion option '{key}' must be null, a boolean, a string or a number", nameof(options));
                    }
                }
                writer.WriteEndObject();
            }
            return System.Text.Encoding.UTF8.GetString(buffer.ToArray());
        }

        /// <summary>
        /// Converts a page to Markdown with <paramref name="options"/>, the
        /// <c>ConversionOptions</c> fields by their Rust names (e.g.
        /// <c>include_artifacts</c>); an unknown key throws.
        /// </summary>
        public string ToMarkdown(int pageIndex, System.Collections.Generic.IReadOnlyDictionary<string, object?> options)
        {
            using var scope = EnterRead();
            var ptr = NativeMethods.pdf_document_to_markdown_with_options(_handle.Ptr, pageIndex, OptionsJson(options), out var errorCode);
            return ExceptionMapper.TakeString(ptr, errorCode);
        }

        /// <summary>Converts a page to HTML with <paramref name="options"/> (see <see cref="ToMarkdown(int, System.Collections.Generic.IReadOnlyDictionary{string, object})"/>).</summary>
        public string ToHtml(int pageIndex, System.Collections.Generic.IReadOnlyDictionary<string, object?> options)
        {
            using var scope = EnterRead();
            var ptr = NativeMethods.pdf_document_to_html_with_options(_handle.Ptr, pageIndex, OptionsJson(options), out var errorCode);
            return ExceptionMapper.TakeString(ptr, errorCode);
        }

        /// <summary>Converts a page to plain text with <paramref name="options"/>.</summary>
        public string ToPlainText(int pageIndex, System.Collections.Generic.IReadOnlyDictionary<string, object?> options)
        {
            using var scope = EnterRead();
            var ptr = NativeMethods.pdf_document_to_plain_text_with_options(_handle.Ptr, pageIndex, OptionsJson(options), out var errorCode);
            return ExceptionMapper.TakeString(ptr, errorCode);
        }

        /// <summary>Converts every page to Markdown with <paramref name="options"/>.</summary>
        public string ToMarkdownAll(System.Collections.Generic.IReadOnlyDictionary<string, object?> options)
        {
            using var scope = EnterRead();
            var ptr = NativeMethods.pdf_document_to_markdown_all_with_options(_handle.Ptr, OptionsJson(options), out var errorCode);
            return ExceptionMapper.TakeString(ptr, errorCode);
        }

        /// <summary>Converts every page to HTML with <paramref name="options"/>.</summary>
        public string ToHtmlAll(System.Collections.Generic.IReadOnlyDictionary<string, object?> options)
        {
            using var scope = EnterRead();
            var ptr = NativeMethods.pdf_document_to_html_all_with_options(_handle.Ptr, OptionsJson(options), out var errorCode);
            return ExceptionMapper.TakeString(ptr, errorCode);
        }

        /// <summary>Converts every page to plain text with <paramref name="options"/>.</summary>
        public string ToPlainTextAll(System.Collections.Generic.IReadOnlyDictionary<string, object?> options)
        {
            using var scope = EnterRead();
            var ptr = NativeMethods.pdf_document_to_plain_text_all_with_options(_handle.Ptr, OptionsJson(options), out var errorCode);
            return ExceptionMapper.TakeString(ptr, errorCode);
        }

        /// <summary>Gets document outline/bookmarks as JSON.</summary>
        public string GetOutline()
        {
            using var scope = EnterRead();
            var ptr = NativeMethods.pdf_document_get_outline(_handle.Ptr, out var errorCode);
            return ExceptionMapper.TakeString(ptr, errorCode);
        }

        /// <summary>
        /// Plans a split of the document at outline/bookmark boundaries.
        /// Returns a JSON array of segment objects
        /// (index, start_page, end_page, title, file_stem, page_label) —
        /// the same raw-JSON convention as <see cref="GetOutline"/>.
        /// Throws if the document has no outline or nothing resolves.
        /// </summary>
        /// <param name="titlePrefix">Only split at bookmarks whose title starts with this.</param>
        /// <param name="ignoreCase">Case-insensitive prefix match.</param>
        /// <param name="level">0 = all depths, 1 = top-level (default), n = up to depth n.</param>
        /// <param name="includeFrontMatter">Emit a leading front-matter segment when non-empty.</param>
        public string PlanSplitByBookmarks(
            string? titlePrefix = null,
            bool ignoreCase = false,
            int level = 1,
            bool includeFrontMatter = true)
        {
            using var scope = EnterRead();
            // Hand-built (AOT/trim-safe — no reflection-based
            // JsonSerializer); only titlePrefix is user-controlled
            // and is escaped via JsonEncodedText.
            var prefixJson = titlePrefix is null
                ? "null"
                : $"\"{System.Text.Json.JsonEncodedText.Encode(titlePrefix)}\"";
            var optionsJson =
                $"{{\"title_prefix\":{prefixJson}," +
                $"\"ignore_case\":{(ignoreCase ? "true" : "false")}," +
                $"\"level\":{level}," +
                $"\"include_front_matter\":{(includeFrontMatter ? "true" : "false")}}}";
            var ptr = NativeMethods.pdf_document_plan_split_by_bookmarks(
                _handle.Ptr, optionsJson, out var errorCode);
            return ExceptionMapper.TakeString(ptr, errorCode);
        }

        /// <summary>Extracts individual characters from a page.</summary>
        public (char Char, float X, float Y, float W, float H)[] ExtractChars(int pageIndex)
        {
            using var scope = EnterRead();
            var handle = NativeMethods.pdf_document_extract_chars(_handle.Ptr, pageIndex, out var errorCode);
            ExceptionMapper.ThrowIfError(errorCode);
            if (handle == IntPtr.Zero) return Array.Empty<(char, float, float, float, float)>();
            try
            {
                unsafe
                {
                    var records = NativeMethods.pdf_oxide_char_list_records(handle, out var count, out var code);
                    ExceptionMapper.ThrowIfError(code);
                    var results = new (char, float, float, float, float)[count];
                    for (int i = 0; i < count; i++)
                    {
                        ref readonly var r = ref records[i];
                        results[i] = ((char)r.Character, r.X, r.Y, r.Width, r.Height);
                    }
                    return results;
                }
            }
            finally { NativeMethods.pdf_oxide_char_list_free(handle); }
        }

        /// <summary>
        /// Extracts individual characters from a page with their font and whether the
        /// library inserted them. <see cref="ExtractChars(int)"/> returns the position
        /// only.
        /// </summary>
        public CharRecord[] ExtractCharRecords(int pageIndex) =>
            ExtractCharRecords(pageIndex, ReadingOrder.TopToBottom);

        /// <summary>
        /// Extracts a page's characters in <paramref name="order"/>:
        /// <see cref="ReadingOrder.TopToBottom"/> or <see cref="ReadingOrder.ContentStream"/>
        /// (sorted by <see cref="CharRecord.Sequence"/>); any other order throws, as
        /// characters have no column or structure order.
        /// </summary>
        public CharRecord[] ExtractCharRecords(int pageIndex, ReadingOrder order) =>
            ExtractCharRecords(pageIndex, order, useToUnicode: true);

        /// <summary>
        /// Extracts a page's characters in <paramref name="order"/>, as
        /// <see cref="ExtractCharRecords(int, ReadingOrder)"/> does. When
        /// <paramref name="useToUnicode"/> is <c>false</c>, every font is read as one
        /// that has no <c>/ToUnicode</c>: by its encoding and by the tables of its own
        /// program. It is for a file whose <c>/ToUnicode</c> is known to be wrong; where
        /// the map is right, the text read without it is poorer.
        /// </summary>
        public CharRecord[] ExtractCharRecords(int pageIndex, ReadingOrder order, bool useToUnicode)
        {
            using var scope = EnterRead();
            var handle = NativeMethods.pdf_document_extract_chars_with_options(_handle.Ptr, pageIndex, (int)order, useToUnicode, out var errorCode);
            ExceptionMapper.ThrowIfError(errorCode);
            if (handle == IntPtr.Zero) return Array.Empty<CharRecord>();
            try
            {
                unsafe
                {
                    var records = NativeMethods.pdf_oxide_char_list_records(handle, out var count, out var code);
                    ExceptionMapper.ThrowIfError(code);
                    var results = new CharRecord[count];
                    for (int i = 0; i < count; i++)
                    {
                        ref var r = ref records[i];
                        float[]? matrix = null;
                        if (r.HasMatrix != 0)
                        {
                            matrix = new float[6];
                            for (int k = 0; k < 6; k++) matrix[k] = r.Matrix[k];
                        }
                        var color = new float[3];
                        for (int k = 0; k < 3; k++) color[k] = r.Color[k];
                        float[]? strokeColor = null;
                        if (r.HasStrokeColor != 0)
                        {
                            strokeColor = new float[3];
                            for (int k = 0; k < 3; k++) strokeColor[k] = r.StrokeColor[k];
                        }
                        results[i] = new CharRecord((int)r.Character, r.X, r.Y, r.Width, r.Height,
                            r.FontName.ToManaged(), r.FontSize, r.Synthetic != 0)
                        {
                            Ascent = r.Ascent,
                            Descent = r.Descent,
                            RenderedAdvance = r.RenderedAdvance,
                            Sequence = r.Sequence,
                            Matrix = matrix,
                            FontAscent = r.HasFontAscent != 0 ? r.FontAscent : null,
                            FontDescent = r.HasFontDescent != 0 ? r.FontDescent : null,
                            Color = color,
                            StrokeColor = strokeColor,
                            RenderMode = r.RenderMode,
                        };
                    }
                    return results;
                }
            }
            finally { NativeMethods.pdf_oxide_char_list_free(handle); }
        }

        /// <summary>Extracts paths from a page.</summary>
        public (float X, float Y, float W, float H, float StrokeWidth, float RenderedX, float RenderedY, float RenderedW, float RenderedH)[] ExtractPaths(int pageIndex)
        {
            using var scope = EnterRead();
            var handle = NativeMethods.pdf_document_extract_paths(_handle.Ptr, pageIndex, out var errorCode);
            ExceptionMapper.ThrowIfError(errorCode);
            if (handle == IntPtr.Zero) return Array.Empty<(float, float, float, float, float, float, float, float, float)>();
            try
            {
                var count = NativeMethods.pdf_oxide_path_count(handle);
                var results = new (float, float, float, float, float, float, float, float, float)[count];
                for (int i = 0; i < count; i++)
                {
                    NativeMethods.pdf_oxide_path_get_bbox(handle, i, out var x, out var y, out var w, out var h, out _);
                    var sw = NativeMethods.pdf_oxide_path_get_stroke_width(handle, i, out _);
                    NativeMethods.pdf_oxide_path_get_rendered_bbox(handle, i, out var rx, out var ry, out var rw, out var rh, out _);
                    results[i] = (x, y, w, h, sw, rx, ry, rw, rh);
                }
                return results;
            }
            finally { NativeMethods.pdf_oxide_path_list_free(handle); }
        }

        /// <summary>Extracts words from a rectangular region.</summary>
        public (string Text, float X, float Y, float W, float H, long Sequence, float RotationDegrees)[] ExtractWordsInRect(int pageIndex, float x, float y, float width, float height)
        {
            using var scope = EnterRead();
            var handle = NativeMethods.pdf_document_extract_words_in_rect(_handle.Ptr, pageIndex, x, y, width, height, out var errorCode);
            ExceptionMapper.ThrowIfError(errorCode);
            if (handle == IntPtr.Zero) return Array.Empty<(string, float, float, float, float, long, float)>();
            try
            {
                return WordRecords(handle);
            }
            finally { NativeMethods.pdf_oxide_word_list_free(handle); }
        }

        /// <summary>Gets font names from a page.</summary>
        public string[] GetFonts(int pageIndex)
        {
            using var scope = EnterRead();
            var handle = NativeMethods.pdf_document_get_embedded_fonts(_handle.Ptr, pageIndex, out var errorCode);
            ExceptionMapper.ThrowIfError(errorCode);
            if (handle == IntPtr.Zero) return Array.Empty<string>();
            try
            {
                var count = NativeMethods.pdf_oxide_font_count(handle);
                var results = new string[count];
                for (int i = 0; i < count; i++)
                {
                    var namePtr = NativeMethods.pdf_oxide_font_get_name(handle, i, out _);
                    results[i] = StringMarshaler.PtrToStringAndFree(namePtr);
                }
                return results;
            }
            finally { NativeMethods.pdf_oxide_font_list_free(handle); }
        }

        /// <summary>Renders a page to PNG bytes at the default resolution.</summary>
        public byte[] RenderPage(int pageIndex) => RenderPage(pageIndex, RenderImageFormat.Png);

        /// <summary>Renders a page to encoded image bytes in <paramref name="format"/>.</summary>
        public byte[] RenderPage(int pageIndex, RenderImageFormat format)
        {
            using var scope = EnterRead();
            var imgHandle = NativeMethods.pdf_render_page(_handle.Ptr, pageIndex, (int)format, out var errorCode);
            return TakeRenderedImage(imgHandle, errorCode);
        }

        /// <summary>Renders a page to image bytes. format: 0=PNG, 1=JPEG.</summary>
        [Obsolete("Pass a RenderImageFormat instead of an int format code. Removed in 0.4.0.")]
        public byte[] RenderPage(int pageIndex, int format = 0) => RenderPage(pageIndex, (RenderImageFormat)format);

        /// <summary>
        /// Renders a page with the full <see cref="RenderOptions"/> surface:
        /// DPI, output format, background colour or transparency,
        /// annotation toggle, and JPEG quality. The simpler
        /// <see cref="RenderPage(int, RenderImageFormat)"/> overload only exposes the
        /// format knob.
        /// </summary>
        /// <param name="pageIndex">Page index, 0-based.</param>
        /// <param name="options">Render options; see <see cref="RenderOptions"/>.</param>
        /// <exception cref="ArgumentNullException">If <paramref name="options"/> is null.</exception>
        public byte[] RenderPage(int pageIndex, RenderOptions options)
        {
            ArgumentNullException.ThrowIfNull(options);
            options.Validate();
            using var scope = EnterRead();
            var imgHandle = NativeMethods.PdfRenderPageWithOptions(
                _handle.Ptr,
                pageIndex,
                options.Dpi,
                (int)options.Format,
                options.Background.R,
                options.Background.G,
                options.Background.B,
                options.Background.A,
                options.TransparentBackground ? 1 : 0,
                options.RenderAnnotations ? 1 : 0,
                options.JpegQuality,
                out var errorCode);
            return TakeRenderedImage(imgHandle, errorCode);
        }

        /// <summary>Renders a page with zoom factor. Returns PNG bytes.</summary>
        public byte[] RenderPageZoom(int pageIndex, float zoom) => RenderPageZoom(pageIndex, zoom, RenderImageFormat.Png);

        /// <summary>Renders a page with zoom factor to encoded image bytes in <paramref name="format"/>.</summary>
        public byte[] RenderPageZoom(int pageIndex, float zoom, RenderImageFormat format)
        {
            using var scope = EnterRead();
            var imgHandle = NativeMethods.pdf_render_page_zoom(_handle.Ptr, pageIndex, zoom, (int)format, out var errorCode);
            return TakeRenderedImage(imgHandle, errorCode);
        }

        /// <summary>Renders a page with zoom factor. format: 0=PNG, 1=JPEG.</summary>
        [Obsolete("Pass a RenderImageFormat instead of an int format code. Removed in 0.4.0.")]
        public byte[] RenderPageZoom(int pageIndex, float zoom, int format = 0) =>
            RenderPageZoom(pageIndex, zoom, (RenderImageFormat)format);

        /// <summary>
        /// Renders a page to fit inside a <paramref name="fitWidth"/> × <paramref name="fitHeight"/>
        /// pixel box, preserving aspect ratio. Picks the largest DPI such that
        /// both rendered dimensions are ≤ the target box, so the output may be
        /// smaller than the requested box on one axis.
        /// </summary>
        /// <param name="pageIndex">Zero-based page index.</param>
        /// <param name="fitWidth">Target box width in pixels (must be &gt; 0).</param>
        /// <param name="fitHeight">Target box height in pixels (must be &gt; 0).</param>
        public byte[] RenderPageFit(int pageIndex, int fitWidth, int fitHeight) =>
            RenderPageFit(pageIndex, fitWidth, fitHeight, RenderImageFormat.Png);

        /// <summary>
        /// Same as <see cref="RenderPageFit(int, int, int)"/>, encoded in <paramref name="format"/>.
        /// </summary>
        public byte[] RenderPageFit(int pageIndex, int fitWidth, int fitHeight, RenderImageFormat format)
        {
            if (fitWidth <= 0)
                throw new ArgumentOutOfRangeException(nameof(fitWidth), fitWidth, $"fitWidth must be > 0, got {fitWidth}");
            if (fitHeight <= 0)
                throw new ArgumentOutOfRangeException(nameof(fitHeight), fitHeight, $"fitHeight must be > 0, got {fitHeight}");
            using var scope = EnterRead();
            var imgHandle = NativeMethods.pdf_render_page_fit(_handle.Ptr, pageIndex, fitWidth, fitHeight, (int)format, out var errorCode);
            return TakeRenderedImage(imgHandle, errorCode);
        }

        /// <summary>Renders a page to fit a pixel box. format: 0=PNG, 1=JPEG.</summary>
        [Obsolete("Pass a RenderImageFormat instead of an int format code. Removed in 0.4.0.")]
        public byte[] RenderPageFit(int pageIndex, int fitWidth, int fitHeight, int format = 0) =>
            RenderPageFit(pageIndex, fitWidth, fitHeight, (RenderImageFormat)format);

        /// <summary>Renders a page thumbnail (72 DPI). Returns PNG bytes.</summary>
        public byte[] RenderThumbnail(int pageIndex) => RenderThumbnail(pageIndex, RenderImageFormat.Png);

        /// <summary>Renders a page thumbnail (72 DPI) encoded in <paramref name="format"/>.</summary>
        public byte[] RenderThumbnail(int pageIndex, RenderImageFormat format)
        {
            using var scope = EnterRead();
            var imgHandle = NativeMethods.pdf_render_page_thumbnail(_handle.Ptr, pageIndex, 72, (int)format, out var errorCode);
            return TakeRenderedImage(imgHandle, errorCode);
        }

        /// <summary>Renders a page thumbnail (72 DPI). format: 0=PNG, 1=JPEG.</summary>
        [Obsolete("Pass a RenderImageFormat instead of an int format code. Removed in 0.4.0.")]
        public byte[] RenderThumbnail(int pageIndex, int format = 0) => RenderThumbnail(pageIndex, (RenderImageFormat)format);

        // Copies a rendered image's encoded bytes out and frees the native image.
        private static byte[] TakeRenderedImage(IntPtr imgHandle, int errorCode,
            [System.Runtime.CompilerServices.CallerMemberName] string operation = "")
        {
            ExceptionMapper.ThrowIfError(errorCode, operation);
            if (imgHandle == IntPtr.Zero) return Array.Empty<byte>();
            try { return CopyRenderedImageData(imgHandle, operation) ?? Array.Empty<byte>(); }
            finally { NativeMethods.pdf_rendered_image_free(imgHandle); }
        }

        /// <summary>
        /// Refuses, with the library's invalid-argument error, image bytes a
        /// managed array cannot hold (more than <see cref="Array.MaxLength"/>,
        /// just under 2 GiB), as every binding refuses an image of 2 GiB or
        /// more: checked before the array is allocated, so such an image is
        /// not left to fail with <see cref="OutOfMemoryException"/>.
        /// </summary>
        internal static void RefuseOversizedImage(nuint dataLen, string operation)
        {
            if (dataLen > (nuint)Array.MaxLength)
                ExceptionMapper.ThrowIfError(1, operation);
        }

        // Copies a rendered image's bytes out (null when it has none), straight
        // from the image: one copy, into the managed array. The bytes are
        // borrowed from the image, which the caller frees after this returns.
        private static byte[]? CopyRenderedImageData(IntPtr imgHandle, string operation)
        {
            var data = NativeMethods.pdf_get_rendered_image_data_borrowed(imgHandle, out var dataLen, out var dataError);
            ExceptionMapper.ThrowIfError(dataError, operation);
            RefuseOversizedImage(dataLen, operation);
            if (data == IntPtr.Zero) return null;
            var bytes = new byte[(int)dataLen];
            System.Runtime.InteropServices.Marshal.Copy(data, bytes, 0, bytes.Length);
            return bytes;
        }

        /// <summary>
        /// Renders a page as premultiplied RGBA8888 pixels without encoding to PNG or JPEG.
        /// Useful when passing pixel data directly to image-processing libraries (e.g. System.Drawing,
        /// ImageSharp, SkiaSharp). Data layout: row-major, top-left origin, 4 bytes per pixel,
        /// width × height × 4 bytes total. Alpha is premultiplied (PDF spec §11 transparency model).
        /// </summary>
        /// <param name="pageIndex">Zero-based page index.</param>
        /// <param name="dpi">Resolution in dots per inch (default 150).</param>
        /// <returns><see cref="RgbaPixmap"/> with the raw pixel bytes and dimensions.</returns>
        /// <exception cref="UnsupportedFeatureException">Native lib compiled without rendering feature.</exception>
        public RgbaPixmap RenderToRgba(int pageIndex, int dpi = 150)
        {
            if (dpi <= 0)
                throw new ArgumentOutOfRangeException(nameof(dpi), dpi, "dpi must be > 0");
            using var scope = EnterRead();
            var imgHandle = NativeMethods.pdf_render_page_raw(
                _handle.Ptr, pageIndex, dpi, out int w, out int h, out var errorCode);
            ExceptionMapper.ThrowIfError(errorCode);
            if (imgHandle == IntPtr.Zero) return new RgbaPixmap(ReadOnlyMemory<byte>.Empty, 0, 0);
            try
            {
                var bytes = CopyRenderedImageData(imgHandle, nameof(RenderToRgba));
                return bytes is null
                    ? new RgbaPixmap(ReadOnlyMemory<byte>.Empty, w, h)
                    : new RgbaPixmap(bytes, w, h);
            }
            finally { NativeMethods.pdf_rendered_image_free(imgHandle); }
        }

        /// <summary>Renders a page and writes it to <paramref name="filePath"/> as PNG.</summary>
        public void SaveRenderedImage(int pageIndex, string filePath) =>
            SaveRenderedImage(pageIndex, filePath, RenderImageFormat.Png);

        /// <summary>Renders a page and writes it to <paramref name="filePath"/> in <paramref name="format"/>.</summary>
        /// <exception cref="PdfException">Thrown if rendering or writing the file fails.</exception>
        public void SaveRenderedImage(int pageIndex, string filePath, RenderImageFormat format)
        {
            ArgumentNullException.ThrowIfNull(filePath);
            using var scope = EnterRead();
            var imgHandle = NativeMethods.pdf_render_page(_handle.Ptr, pageIndex, (int)format, out var errorCode);
            ExceptionMapper.ThrowIfError(errorCode);
            if (imgHandle == IntPtr.Zero) return;
            try
            {
                NativeMethods.pdf_save_rendered_image(imgHandle, filePath, out var saveError);
                ExceptionMapper.ThrowIfError(saveError);
            }
            finally { NativeMethods.pdf_rendered_image_free(imgHandle); }
        }

        /// <summary>Saves a rendered page to a file. format: 0=PNG, 1=JPEG.</summary>
        [Obsolete("Pass a RenderImageFormat instead of an int format code. Removed in 0.4.0.")]
        public void SaveRenderedImage(int pageIndex, string filePath, int format = 0) =>
            SaveRenderedImage(pageIndex, filePath, (RenderImageFormat)format);

        /// <summary>
        /// Disposes the document and releases native resources.
        /// Thread-safe: acquires a write lock to prevent concurrent access during disposal.
        /// </summary>
        public void Dispose()
        {
            _lock.EnterWriteLock();
            try
            {
                if (!_disposed)
                {
                    _handle?.Dispose();
                    _disposed = true;
                }
            }
            finally
            {
                _lock.ExitWriteLock();
            }
        }

        /// <summary>
        /// Extracts embedded images from a page. Returns an empty array when the page has no images.
        /// </summary>
        /// <param name="pageIndex">Zero-based page index.</param>
        /// <returns>Array of embedded images with their pixel data and metadata.</returns>
        /// <exception cref="PdfException">Thrown if the native call fails.</exception>
        public ExtractedImage[] ExtractImages(int pageIndex)
        {
            using var scope = EnterRead();
            var list = NativeMethods.pdf_document_get_embedded_images(_handle.Ptr, pageIndex, out int err);
            ExceptionMapper.ThrowIfError(err);
            if (list == IntPtr.Zero)
                return Array.Empty<ExtractedImage>();
            try
            {
                int count = NativeMethods.pdf_oxide_image_count_ptr(list);
                var images = new ExtractedImage[count];
                for (int i = 0; i < count; i++)
                {
                    int w = NativeMethods.pdf_oxide_image_get_width_ptr(list, i, out int e1);
                    int h = NativeMethods.pdf_oxide_image_get_height_ptr(list, i, out int e2);
                    int bpc = NativeMethods.pdf_oxide_image_get_bits_per_component_ptr(list, i, out int e3);
                    string format = StringMarshaler.PtrToStringAndFree(NativeMethods.pdf_oxide_image_get_format_ptr(list, i, out int e4));
                    string colorspace = StringMarshaler.PtrToStringAndFree(NativeMethods.pdf_oxide_image_get_colorspace_ptr(list, i, out int e5));
                    // The bytes are borrowed from the list and copied once, into
                    // the managed array.
                    var dataPtr = NativeMethods.pdf_oxide_image_get_data_borrowed(list, i, out nuint dataLen, out int e6);
                    ExceptionMapper.ThrowIfError(e6);
                    RefuseOversizedImage(dataLen, "ExtractImages");
                    byte[] data = Array.Empty<byte>();
                    if (dataPtr != IntPtr.Zero && dataLen > 0)
                    {
                        data = new byte[(int)dataLen];
                        System.Runtime.InteropServices.Marshal.Copy(dataPtr, data, 0, data.Length);
                    }
                    PdfOxide.Geometry.Rect? bbox = null;
                    if (NativeMethods.pdf_oxide_image_get_bbox_ptr(list, i, out float bx, out float by, out float bw, out float bh, out int e7))
                        bbox = new PdfOxide.Geometry.Rect(bx, by, bw, bh);
                    ExceptionMapper.ThrowIfError(e7);
                    int rotation = NativeMethods.pdf_oxide_image_get_rotation_ptr(list, i, out int e8);
                    ExceptionMapper.ThrowIfError(e8);
                    var matrix = new float[6];
                    NativeMethods.pdf_oxide_image_get_matrix_ptr(list, i, matrix, out int e9);
                    ExceptionMapper.ThrowIfError(e9);
                    images[i] = new ExtractedImage(w, h, format, colorspace, bpc, data, bbox, rotation, matrix);
                }
                return images;
            }
            finally
            {
                NativeMethods.pdf_oxide_image_list_free_ptr(list);
            }
        }

        /// <summary>
        /// Lists the images a page paints, in paint order, without decoding any of them:
        /// the size, colour space and depth each image dictionary declares and where the
        /// page paints it, as <see cref="ExtractImages(int)"/> reports them. An Indexed
        /// image reports the colour space "Indexed", and images ExtractImages leaves out
        /// as too small are listed.
        /// </summary>
        /// <param name="pageIndex">Zero-based page index.</param>
        /// <exception cref="PdfException">Thrown if the native call fails.</exception>
        public ImageHandle[] PageImageHandles(int pageIndex)
        {
            using var scope = EnterRead();
            var list = NativeMethods.pdf_document_get_image_handles(_handle.Ptr, pageIndex, out int err);
            ExceptionMapper.ThrowIfError(err);
            if (list == IntPtr.Zero)
                throw new PdfException("pdf_document_get_image_handles returned no list");
            try
            {
                int count = NativeMethods.pdf_oxide_image_handle_count(list);
                var handles = new ImageHandle[count];
                for (int i = 0; i < count; i++)
                {
                    int w = NativeMethods.pdf_oxide_image_handle_get_width(list, i, out int e1);
                    ExceptionMapper.ThrowIfError(e1);
                    int h = NativeMethods.pdf_oxide_image_handle_get_height(list, i, out int e2);
                    ExceptionMapper.ThrowIfError(e2);
                    string colorspace = StringMarshaler.PtrToStringAndFree(NativeMethods.pdf_oxide_image_handle_get_colorspace(list, i, out int e3));
                    ExceptionMapper.ThrowIfError(e3);
                    int bpc = NativeMethods.pdf_oxide_image_handle_get_bits_per_component(list, i, out int e4);
                    ExceptionMapper.ThrowIfError(e4);
                    NativeMethods.pdf_oxide_image_handle_get_bbox(list, i, out float bx, out float by, out float bw, out float bh, out int e5);
                    ExceptionMapper.ThrowIfError(e5);
                    int rotation = NativeMethods.pdf_oxide_image_handle_get_rotation(list, i, out int e6);
                    ExceptionMapper.ThrowIfError(e6);
                    var matrix = new float[6];
                    NativeMethods.pdf_oxide_image_handle_get_matrix(list, i, matrix, out int e7);
                    ExceptionMapper.ThrowIfError(e7);
                    bool isInline = NativeMethods.pdf_oxide_image_handle_is_inline(list, i, out int e8);
                    ExceptionMapper.ThrowIfError(e8);
                    handles[i] = new ImageHandle(w, h, colorspace, bpc, new PdfOxide.Geometry.Rect(bx, by, bw, bh), rotation, matrix, isInline);
                }
                return handles;
            }
            finally
            {
                NativeMethods.pdf_oxide_image_handle_list_free(list);
            }
        }

        /// <summary>
        /// Reads all form (AcroForm) fields from the document.
        /// </summary>
        /// <returns>Array of form fields. Empty if the document has no form fields.</returns>
        /// <exception cref="PdfException">Thrown if the native call fails.</exception>
        public FormField[] GetFormFields()
        {
            using var scope = EnterRead();
            var list = NativeMethods.pdf_document_get_form_fields(_handle.Ptr, out int err);
            ExceptionMapper.ThrowIfError(err);
            if (list == IntPtr.Zero)
                return Array.Empty<FormField>();
            try
            {
                int count = NativeMethods.pdf_oxide_form_field_count(list);
                var fields = new FormField[count];
                for (int i = 0; i < count; i++)
                {
                    string name = StringMarshaler.PtrToStringAndFree(NativeMethods.pdf_oxide_form_field_get_name(list, i, out _));
                    string type = StringMarshaler.PtrToStringAndFree(NativeMethods.pdf_oxide_form_field_get_type(list, i, out _));
                    string value = StringMarshaler.PtrToStringAndFree(NativeMethods.pdf_oxide_form_field_get_value(list, i, out _));
                    fields[i] = new FormField(name, type, value);
                }
                return fields;
            }
            finally
            {
                NativeMethods.pdf_oxide_form_field_list_free(list);
            }
        }

        /// <summary>
        /// The pages as a lazy read-only list: <c>foreach</c> and LINQ work on it, and each
        /// <see cref="Page"/> is made only when it is reached, so
        /// <c>doc.Pages.Where(p => ...).Take(2)</c> makes only the pages it reads. The page
        /// count is read once, when the list is made; <c>Count</c> and indexing make no
        /// native call and keep working after the document is disposed, while the pages
        /// then raise <see cref="ObjectDisposedException"/>. The list is not a
        /// <c>Page[]</c>, and an index out of range raises
        /// <see cref="ArgumentOutOfRangeException"/>.
        /// </summary>
        public IReadOnlyList<Page> Pages
        {
            get
            {
                ThrowIfDisposed();
                return new PdfOxide.Internal.PageList(this);
            }
        }

        /// <summary>Returns the page at the given zero-based index.</summary>
        public Page this[int pageIndex]
        {
            get
            {
                ThrowIfDisposed();
                if (pageIndex < 0 || pageIndex >= PageCount)
                    throw new ArgumentOutOfRangeException(nameof(pageIndex));
                return new Page(this, pageIndex);
            }
        }

        private void ThrowIfDisposed()
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
        }

        // Every member that touches the native handle holds the lock for the whole call and
        // checks for disposal under it: readers share the lock, mutating calls and Dispose
        // take it exclusively. The lock is reentrant, so members may call each other.
        // The scope also leases the handle: the lock does not hold back a finalizer, which
        // could otherwise free the document during a call that is the last use of it.
        private ReadScope EnterRead()
        {
            _lock.EnterReadLock();
            try
            {
                ThrowIfDisposed();
                return new ReadScope(_lock, _handle.LeasePointer());
            }
            catch
            {
                _lock.ExitReadLock();
                throw;
            }
        }

        private WriteScope EnterWrite()
        {
            _lock.EnterWriteLock();
            try
            {
                ThrowIfDisposed();
                return new WriteScope(_lock, _handle.LeasePointer());
            }
            catch
            {
                _lock.ExitWriteLock();
                throw;
            }
        }

        // The lease ends before the lock does, so a Dispose waiting for the lock is the one
        // that frees the document.
        private readonly struct ReadScope : IDisposable
        {
            private readonly ReaderWriterLockSlim _owner;
            private readonly NativeHandle.Lease _lease;

            internal ReadScope(ReaderWriterLockSlim owner, NativeHandle.Lease lease)
            {
                _owner = owner;
                _lease = lease;
            }

            public void Dispose()
            {
                _lease.Dispose();
                _owner.ExitReadLock();
            }
        }

        private readonly struct WriteScope : IDisposable
        {
            private readonly ReaderWriterLockSlim _owner;
            private readonly NativeHandle.Lease _lease;

            internal WriteScope(ReaderWriterLockSlim owner, NativeHandle.Lease lease)
            {
                _owner = owner;
                _lease = lease;
            }

            public void Dispose()
            {
                _lease.Dispose();
                _owner.ExitWriteLock();
            }
        }

        /// <summary>
        /// Sets the global log level for the native pdf_oxide library.
        /// </summary>
        /// <param name="level">Log level: 0=Off, 1=Error, 2=Warn, 3=Info, 4=Debug, 5=Trace</param>
        /// <exception cref="ArgumentOutOfRangeException">Thrown if level is not between 0 and 5.</exception>
        public static void SetLogLevel(int level)
        {
            if (level < 0 || level > 5)
                throw new ArgumentOutOfRangeException(nameof(level), "Log level must be between 0 (Off) and 5 (Trace).");
            NativeMethods.PdfOxideSetLogLevel(level);
        }

        /// <summary>
        /// Gets the current log level of the native pdf_oxide library.
        /// </summary>
        /// <returns>Current log level (0=Off, 1=Error, 2=Warn, 3=Info, 4=Debug, 5=Trace).</returns>
        public static int GetLogLevel()
        {
            return NativeMethods.PdfOxideGetLogLevel();
        }

        /// <summary>
        /// Build-time / first-run OCR model provisioning. Downloads
        /// the shared detector + the recognition model and dictionary
        /// for each requested language code (e.g. <c>"english"</c>,
        /// <c>"chinese"</c>, <c>"arabic"</c>) into the model cache dir
        /// (<c>$PDF_OXIDE_MODEL_DIR</c> / the platform cache) and returns
        /// that dir. No languages → English. Unknown codes are skipped.
        /// Idempotent. Actual download requires the native library built
        /// with the <c>ocr</c> feature; without it the cache dir is still
        /// created (no fetch) — query <see cref="PrefetchAvailable"/>.
        /// </summary>
        public static string PrefetchModels(params string[] languages)
        {
            var csv = languages is { Length: > 0 } ? string.Join(",", languages) : string.Empty;
            var ptr = NativeMethods.PdfOxidePrefetchModels(csv, out var errorCode);
            return ExceptionMapper.TakeString(ptr, errorCode);
        }

        /// <summary>
        /// Air-gapped OCR model manifest as JSON (detector + every
        /// supported language's cache filenames and source URLs). Never
        /// errors.
        /// </summary>
        public static string ModelManifest()
        {
            var ptr = NativeMethods.PdfOxideModelManifest();
            return StringMarshaler.PtrToStringAndFree(ptr);
        }

        /// <summary>
        /// Whether this build can actually download models
        /// (compiled with the <c>ocr</c> feature). When <c>false</c>,
        /// <see cref="PrefetchModels"/> only creates the cache dir
        /// (no fetch).
        /// </summary>
        public static bool PrefetchAvailable()
        {
            return NativeMethods.PdfOxidePrefetchAvailable() != 0;
        }

        /// <summary>
        /// Returns the name of the active cryptographic provider —
        /// <c>"rust-crypto"</c> for the default permissive provider,
        /// or <c>"aws-lc-rs"</c> for the FIPS-validated provider once
        /// installed via <see cref="UseFipsCryptoProvider"/>. See
        /// <see href="https://github.com/yfedoseev/pdf_oxide/issues/236"/>.
        /// </summary>
        public static string GetActiveCryptoProvider()
        {
            var ptr = NativeMethods.PdfOxideCryptoActiveProvider();
            if (ptr == IntPtr.Zero) return "unknown";
            try
            {
                return Marshal.PtrToStringUTF8(ptr) ?? "unknown";
            }
            finally
            {
                NativeMethods.FreeString(ptr);
            }
        }

        /// <summary>
        /// Whether the FIPS-validated <c>aws-lc-rs</c> provider was
        /// compiled into the native library. Build the native lib
        /// with <c>--features fips</c> to enable.
        /// </summary>
        public static bool IsFipsCryptoAvailable()
        {
            return NativeMethods.PdfOxideCryptoFipsAvailable() != 0;
        }

        /// <summary>
        /// Install the FIPS-validated <c>aws-lc-rs</c> provider as
        /// the process-wide active cryptographic backend. Must be
        /// called before any PDF operation that uses crypto.
        /// </summary>
        /// <exception cref="InvalidOperationException">
        /// FIPS provider not compiled in, or a provider has already
        /// been installed.
        /// </exception>
        public static void UseFipsCryptoProvider()
        {
            var code = NativeMethods.PdfOxideCryptoUseFips();
            switch (code)
            {
                case 0: return;
                case 1:
                    throw new InvalidOperationException(
                        "FIPS provider not compiled into pdf_oxide native lib; " +
                        "rebuild with `cargo build --features fips`.");
                case 2:
                    throw new InvalidOperationException(
                        "Cryptographic provider already installed — " +
                        "UseFipsCryptoProvider must be called before any PDF operation.");
                default:
                    throw new InvalidOperationException(
                        $"pdf_oxide_crypto_use_fips returned unknown error code {code}.");
            }
        }

        /// <summary>
        /// Installs the process-wide runtime crypto-governance policy
        /// from its grammar string, e.g. <c>"strict"</c>,
        /// <c>"fips-strict"</c>, or <c>"compat;deny:rc4@write"</c>.
        /// Set-once; treat any exception as fatal (the policy is not
        /// installed on failure — fail-closed).
        /// </summary>
        /// <exception cref="ArgumentException">Spec is null/non-UTF-8 or rejected.</exception>
        /// <exception cref="InvalidOperationException">A policy is already set.</exception>
        public static void SetCryptoPolicy(string spec)
        {
            var code = NativeMethods.PdfOxideCryptoSetPolicy(spec);
            switch (code)
            {
                case 0: return;
                case 1:
                    throw new ArgumentException(
                        "Invalid crypto policy spec (not valid UTF-8).", nameof(spec));
                case 2:
                    throw new ArgumentException(
                        $"Crypto policy spec rejected (parse error): '{spec}'.", nameof(spec));
                case 3:
                    throw new InvalidOperationException(
                        "Crypto policy already set — SetCryptoPolicy must be called once " +
                        "before any PDF crypto operation.");
                default:
                    throw new InvalidOperationException(
                        $"pdf_oxide_crypto_set_policy returned unknown error code {code}.");
            }
        }

        /// <summary>The active crypto policy as its canonical grammar string.</summary>
        public static string CryptoPolicy()
        {
            var ptr = NativeMethods.PdfOxideCryptoPolicy();
            if (ptr == IntPtr.Zero) return "compat";
            try { return Marshal.PtrToStringUTF8(ptr) ?? "compat"; }
            finally { NativeMethods.FreeString(ptr); }
        }

        /// <summary>
        /// The cryptographic algorithm tokens exercised so far this
        /// process (governance report); empty when nothing exercised.
        /// </summary>
        public static string[] CryptoInventory()
        {
            var ptr = NativeMethods.PdfOxideCryptoInventory();
            if (ptr == IntPtr.Zero) return Array.Empty<string>();
            try
            {
                var s = Marshal.PtrToStringUTF8(ptr) ?? "";
                return s.Length == 0 ? Array.Empty<string>() : s.Split(',');
            }
            finally { NativeMethods.FreeString(ptr); }
        }

        /// <summary>
        /// A CycloneDX 1.6 Cryptographic Bill of Materials (JSON string)
        /// of the algorithms exercised so far this process.
        /// </summary>
        public static string CryptoCbom()
        {
            var ptr = NativeMethods.PdfOxideCryptoCbom();
            if (ptr == IntPtr.Zero) return "{}";
            try
            {
                return Marshal.PtrToStringUTF8(ptr) ?? "{}";
            }
            finally { NativeMethods.FreeString(ptr); }
        }
    }

    /// <summary>
    /// Premultiplied RGBA8888 pixel buffer returned by <see cref="PdfDocument.RenderToRgba"/>.
    /// Layout: row-major, top-left origin, 4 bytes (R,G,B,A) per pixel.
    /// <c>Data.Length == Width * Height * 4</c>.
    /// </summary>
    public sealed record RgbaPixmap(ReadOnlyMemory<byte> Data, int Width, int Height);

    /// <summary>
    /// A table extracted from a PDF page, with row/column dimensions and per-cell text.
    /// </summary>
    public sealed class Table
    {
        private readonly string[,] _cells;

        /// <summary>Number of rows.</summary>
        public int RowCount { get; }

        /// <summary>Number of columns.</summary>
        public int ColCount { get; }

        /// <summary>True if the first row is a header row.</summary>
        public bool HasHeader { get; }

        internal Table(int rowCount, int colCount, bool hasHeader, string[,] cells)
        {
            RowCount = rowCount;
            ColCount = colCount;
            HasHeader = hasHeader;
            _cells = cells;
        }

        /// <summary>Returns the text of the cell at (row, col). Both indices are zero-based.</summary>
        public string CellText(int row, int col) => _cells[row, col];
    }

    /// <summary>
    /// An embedded image extracted from a PDF page.
    /// </summary>
    public sealed class ExtractedImage
    {
        /// <summary>Image width in pixels.</summary>
        public int Width { get; }

        /// <summary>Image height in pixels.</summary>
        public int Height { get; }

        /// <summary>How <see cref="Data"/> is encoded: "jpeg" for a JPEG stream, "raw" for decoded samples.</summary>
        public string Format { get; }

        /// <summary>Color space string (e.g. "DeviceRGB", "DeviceGray", "DeviceCMYK").</summary>
        public string Colorspace { get; }

        /// <summary>Bits per component (typically 1, 8, or 16).</summary>
        public int BitsPerComponent { get; }

        /// <summary>Raw image bytes. Interpretation depends on <see cref="Format"/>.</summary>
        public byte[] Data { get; }

        /// <summary>
        /// Where the image is drawn on the page, in PDF user space, as origin
        /// (X, Y) and size (Width, Height); <c>null</c> when the image has no placement.
        /// </summary>
        public PdfOxide.Geometry.Rect? Bbox { get; }

        /// <summary>Rotation on the page in degrees, from the placement matrix; 0 when drawn upright.</summary>
        public int Rotation { get; }

        /// <summary>The transformation matrix [a b c d e f] in force when the image was painted.</summary>
        public float[] Matrix { get; }

        internal ExtractedImage(int width, int height, string format, string colorspace, int bitsPerComponent, byte[] data,
            PdfOxide.Geometry.Rect? bbox, int rotation, float[] matrix)
        {
            Width = width;
            Height = height;
            Format = format;
            Colorspace = colorspace;
            BitsPerComponent = bitsPerComponent;
            Data = data;
            Bbox = bbox;
            Rotation = rotation;
            Matrix = matrix;
        }
    }

    /// <summary>
    /// An image a page paints, read without decoding it (<see cref="PdfDocument.PageImageHandles(int)"/>).
    /// </summary>
    public sealed class ImageHandle
    {
        /// <summary>The image's /Width in samples.</summary>
        public int Width { get; }

        /// <summary>The image's /Height in samples.</summary>
        public int Height { get; }

        /// <summary>Colour space name (e.g. "DeviceRGB", "ICCBased", "Indexed").</summary>
        public string Colorspace { get; }

        /// <summary>Bits per component.</summary>
        public int BitsPerComponent { get; }

        /// <summary>Where the image is drawn on the page, in PDF user space.</summary>
        public PdfOxide.Geometry.Rect Bbox { get; }

        /// <summary>Rotation on the page in degrees, from the matrix; 0 when drawn upright.</summary>
        public int Rotation { get; }

        /// <summary>The transformation matrix [a b c d e f] the image is painted under.</summary>
        public float[] Matrix { get; }

        /// <summary>Whether the image is an inline image (BI ... EI).</summary>
        public bool IsInline { get; }

        internal ImageHandle(int width, int height, string colorspace, int bitsPerComponent,
            PdfOxide.Geometry.Rect bbox, int rotation, float[] matrix, bool isInline)
        {
            Width = width;
            Height = height;
            Colorspace = colorspace;
            BitsPerComponent = bitsPerComponent;
            Bbox = bbox;
            Rotation = rotation;
            Matrix = matrix;
            IsInline = isInline;
        }
    }

    /// <summary>
    /// An AcroForm field read from a PDF document.
    /// </summary>
    public sealed class FormField
    {
        /// <summary>Fully-qualified field name (e.g. "employee.name").</summary>
        public string Name { get; }

        /// <summary>Field type string (e.g. "Text", "Button", "Choice", "Signature").</summary>
        public string FieldType { get; }

        /// <summary>Current value of the field as a string (empty for unset fields).</summary>
        public string Value { get; }

        internal FormField(string name, string fieldType, string value)
        {
            Name = name;
            FieldType = fieldType;
            Value = value;
        }
    }

    /// <summary>
    /// Represents a single page of a <see cref="PdfDocument"/>.
    /// All extraction methods dispatch to the parent document.
    /// </summary>
    public sealed class Page
    {
        private readonly PdfDocument _doc;

        /// <summary>Zero-based page index.</summary>
        public int Index { get; }

        internal Page(PdfDocument doc, int index)
        {
            _doc = doc;
            Index = index;
        }

        /// <summary>Extracts plain text from the page.</summary>
        public string ExtractText() => _doc.ExtractText(Index);

        /// <summary>Extracts plain text asynchronously.</summary>
        /// <remarks>Runs the blocking native call on a thread-pool thread for its whole duration; the token is checked before the call starts only (the library has no cancellation), so a call that has begun runs to completion.</remarks>
        public Task<string> ExtractTextAsync(CancellationToken ct = default) =>
            _doc.ExtractTextAsync(Index, ct);

        /// <summary>Converts the page to Markdown.</summary>
        public string ToMarkdown() => _doc.ToMarkdown(Index);

        /// <summary>Converts the page to Markdown asynchronously.</summary>
        /// <remarks>Runs the blocking native call on a thread-pool thread for its whole duration; the token is checked before the call starts only (the library has no cancellation), so a call that has begun runs to completion.</remarks>
        public Task<string> ToMarkdownAsync(CancellationToken ct = default) =>
            _doc.ToMarkdownAsync(Index, ct);

        /// <summary>Converts the page to HTML.</summary>
        public string ToHtml() => _doc.ToHtml(Index);

        /// <summary>Converts the page to HTML asynchronously.</summary>
        /// <remarks>Runs the blocking native call on a thread-pool thread for its whole duration; the token is checked before the call starts only (the library has no cancellation), so a call that has begun runs to completion.</remarks>
        public Task<string> ToHtmlAsync(CancellationToken ct = default) =>
            _doc.ToHtmlAsync(Index, ct);

        /// <summary>Converts the page to plain text.</summary>
        public string ToPlainText() => _doc.ToPlainText(Index);

        /// <summary>Converts the page to plain text asynchronously.</summary>
        /// <remarks>Runs the blocking native call on a thread-pool thread for its whole duration; the token is checked before the call starts only (the library has no cancellation), so a call that has begun runs to completion.</remarks>
        public Task<string> ToPlainTextAsync(CancellationToken ct = default) =>
            _doc.ToPlainTextAsync(Index, ct);

        /// <summary>Extracts words with bounding boxes.</summary>
        public (string Text, float X, float Y, float W, float H, long Sequence, float RotationDegrees)[] ExtractWords() =>
            _doc.ExtractWords(Index);

        /// <summary>Extracts text lines with bounding boxes.</summary>
        public (string Text, float X, float Y, float W, float H)[] ExtractLines() =>
            _doc.ExtractTextLines(Index);

        /// <summary>Extracts tables from the page.</summary>
        public Table[] ExtractTables() => _doc.ExtractTables(Index);

        /// <summary>Extracts embedded images from the page.</summary>
        public ExtractedImage[] ExtractImages() => _doc.ExtractImages(Index);

        /// <summary>Extracts characters with bounding boxes.</summary>
        public (char Char, float X, float Y, float W, float H)[] ExtractChars() =>
            _doc.ExtractChars(Index);

        /// <summary>Extracts characters with font, size and whether the library inserted them.</summary>
        public CharRecord[] ExtractCharRecords() => _doc.ExtractCharRecords(Index);

        /// <summary>Extracts path geometries from the page.</summary>
        public (float X, float Y, float W, float H, float StrokeWidth, float RenderedX, float RenderedY, float RenderedW, float RenderedH)[] ExtractPaths() =>
            _doc.ExtractPaths(Index);

        /// <summary>Returns font names used on the page.</summary>
        public string[] GetFonts() => _doc.GetFonts(Index);

        /// <summary>Searches for text on the page.</summary>
        public (int Page, string Text, float X, float Y, float W, float H)[] Search(
            string text, bool caseSensitive = false) =>
            _doc.SearchPage(Index, text, caseSensitive);

        /// <summary>Renders the page to PNG bytes.</summary>
        public byte[] Render() => _doc.RenderPage(Index, RenderImageFormat.Png);

        /// <summary>Renders the page to image bytes in <paramref name="format"/>.</summary>
        public byte[] Render(RenderImageFormat format) => _doc.RenderPage(Index, format);

        /// <summary>Renders the page to image bytes. format: 0=PNG, 1=JPEG.</summary>
        [Obsolete("Pass a RenderImageFormat instead of an int format code. Removed in 0.4.0.")]
        public byte[] Render(int format = 0) => _doc.RenderPage(Index, (RenderImageFormat)format);

        /// <summary>Renders a PNG thumbnail of the page.</summary>
        public byte[] RenderThumbnail() => _doc.RenderThumbnail(Index, RenderImageFormat.Png);

        /// <summary>Renders a thumbnail of the page in <paramref name="format"/>.</summary>
        public byte[] RenderThumbnail(RenderImageFormat format) => _doc.RenderThumbnail(Index, format);

        /// <summary>Renders a thumbnail of the page. format: 0=PNG, 1=JPEG.</summary>
        [Obsolete("Pass a RenderImageFormat instead of an int format code. Removed in 0.4.0.")]
        public byte[] RenderThumbnail(int format = 0) => _doc.RenderThumbnail(Index, (RenderImageFormat)format);

        /// <inheritdoc/>
        public override string ToString() => $"Page(index={Index})";
    }
}
