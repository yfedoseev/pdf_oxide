using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace PdfOxide.Internal
{
    // PdfDocument and page-level reading, extraction, search and metadata.
    internal static partial class NativeMethods
    {
        /// <summary>
        /// Opens a PDF document from a file path.
        /// </summary>
        /// <param name="path">UTF-8 null-terminated file path.</param>
        /// <param name="errorCode">Output parameter for error code.</param>
        /// <returns>Opaque handle to the PDF document, or null on error.</returns>
        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial NativeHandle PdfDocumentOpen(
            string path,
            out int errorCode);

        /// <summary>
        /// Opens a PDF document from a memory buffer.
        /// </summary>
        /// <param name="data">Pointer to PDF bytes.</param>
        /// <param name="length">Length of the data buffer.</param>
        /// <param name="errorCode">Output parameter for error code.</param>
        /// <returns>Opaque handle to the PDF document, or null on error.</returns>
        [LibraryImport(LibName, EntryPoint = "pdf_document_open_from_bytes", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial NativeHandle PdfDocumentOpenFromBytes(
            [In] byte[] data,
            nuint length,
            out int errorCode);

        /// <summary>
        /// Zero-copy overload of <c>pdf_document_open_from_bytes</c> that accepts a
        /// pinned-byte reference instead of a managed array. Used by
        /// <see cref="PdfOxide.Core.PdfDocument.Open(System.ReadOnlySpan{byte})"/>
        /// to forward a <see cref="System.ReadOnlySpan{T}"/> without the
        /// <see cref="System.IO.MemoryStream"/> hop the Stream overload takes.
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "pdf_document_open_from_bytes", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial NativeHandle PdfDocumentOpenFromBytesRef(
            ref byte data,
            nuint length,
            out int errorCode);

        /// <summary>
        /// Frees a PdfDocument handle.
        /// </summary>
        /// <param name="handle">The handle to free.</param>
        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial void PdfDocumentFree(IntPtr handle);

        /// <summary>
        /// Gets the PDF version.
        /// </summary>
        /// <param name="handle">The document handle.</param>
        /// <param name="major">Output parameter for major version number.</param>
        /// <param name="minor">Output parameter for minor version number.</param>
        [LibraryImport(LibName, EntryPoint = "pdf_document_get_version", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial void PdfDocumentGetVersion(
            NativeHandle handle,
            out byte major,
            out byte minor);

        /// <summary>
        /// Gets the number of pages in the document.
        /// </summary>
        /// <param name="handle">The document handle.</param>
        /// <param name="errorCode">Output parameter for error code.</param>
        /// <returns>The page count, or -1 on error.</returns>
        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int PdfDocumentGetPageCount(
            NativeHandle handle,
            out int errorCode);

        /// <summary>
        /// Checks if the document has a structure tree (Tagged PDF).
        /// </summary>
        /// <param name="handle">The document handle.</param>
        /// <returns>True if the document has a structure tree, false otherwise.</returns>
        [LibraryImport(LibName, EntryPoint = "pdf_document_has_structure_tree", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        [return: MarshalAs(UnmanagedType.I1)]
        public static partial bool PdfDocumentHasStructureTree(NativeHandle handle);

        /// <summary>
        /// Extracts text from a page.
        /// </summary>
        /// <param name="handle">The document handle.</param>
        /// <param name="pageIndex">The page index (0-based).</param>
        /// <param name="errorCode">Output parameter for error code.</param>
        /// <returns>UTF-8 null-terminated string pointer (must be freed with FreeString).</returns>
        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr PdfDocumentExtractText(
            NativeHandle handle,
            int pageIndex,
            out int errorCode);

        // Comprehensive auto extraction (frozen JSON envelope).
        [LibraryImport(LibName, EntryPoint = "pdf_document_classify_page", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr PdfDocumentClassifyPage(
            NativeHandle handle,
            int pageIndex,
            out int errorCode);

        [LibraryImport(LibName, EntryPoint = "pdf_document_classify_document", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr PdfDocumentClassifyDocument(
            NativeHandle handle,
            out int errorCode);

        // Structured diagnostics — JSON array; `category` tokens are open-ended.
        [LibraryImport(LibName, EntryPoint = "pdf_document_structured_warnings", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr PdfDocumentStructuredWarnings(
            NativeHandle handle,
            out int errorCode);

        [LibraryImport(LibName, EntryPoint = "pdf_document_take_structured_warnings", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr PdfDocumentTakeStructuredWarnings(
            NativeHandle handle,
            out int errorCode);

        [LibraryImport(LibName, EntryPoint = "pdf_document_extract_text_auto", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr PdfDocumentExtractTextAuto(
            NativeHandle handle,
            int pageIndex,
            out int errorCode);

        // Structured layout extraction → JSON StructuredPage envelope.
        [LibraryImport(LibName, EntryPoint = "pdf_document_extract_structured_to_json", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr PdfDocumentExtractStructuredToJson(
            NativeHandle handle,
            int pageIndex,
            out int errorCode);

        [LibraryImport(LibName, EntryPoint = "pdf_document_extract_page_auto", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr PdfDocumentExtractPageAuto(
            NativeHandle handle,
            int pageIndex,
            string optionsJson,
            out int errorCode);

        /// <summary>
        /// Converts a page to Markdown format.
        /// </summary>
        /// <param name="handle">The document handle.</param>
        /// <param name="pageIndex">The page index (0-based).</param>
        /// <param name="errorCode">Output parameter for error code.</param>
        /// <returns>UTF-8 null-terminated string pointer (must be freed with FreeString).</returns>
        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr PdfDocumentToMarkdown(
            NativeHandle handle,
            int pageIndex,
            out int errorCode);

        /// <summary>
        /// Converts all pages to Markdown format.
        /// </summary>
        /// <param name="handle">The document handle.</param>
        /// <param name="errorCode">Output parameter for error code.</param>
        /// <returns>UTF-8 null-terminated string pointer (must be freed with FreeString).</returns>
        [LibraryImport(LibName, EntryPoint = "pdf_document_to_markdown_all", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr PdfDocumentToMarkdownAll(
            NativeHandle handle,
            out int errorCode);

        /// <summary>
        /// Converts a page to HTML format.
        /// </summary>
        /// <param name="handle">The document handle.</param>
        /// <param name="pageIndex">The page index (0-based).</param>
        /// <param name="errorCode">Output parameter for error code.</param>
        /// <returns>UTF-8 null-terminated string pointer (must be freed with FreeString).</returns>
        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr PdfDocumentToHtml(
            NativeHandle handle,
            int pageIndex,
            out int errorCode);

        /// <summary>
        /// Converts a page to plain text format.
        /// </summary>
        /// <param name="handle">The document handle.</param>
        /// <param name="pageIndex">The page index (0-based).</param>
        /// <param name="errorCode">Output parameter for error code.</param>
        /// <returns>UTF-8 null-terminated string pointer (must be freed with FreeString).</returns>
        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr PdfDocumentToPlainText(
            NativeHandle handle,
            int pageIndex,
            out int errorCode);

        /// <summary>Converts the entire PDF to DOCX bytes. Free with FreeBytes.</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_document_to_docx")]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr PdfDocumentToDocx(
            NativeHandle handle,
            out nuint outLen,
            out int errorCode);

        /// <summary>Converts the entire PDF to PPTX bytes. Free with FreeBytes.</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_document_to_pptx")]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr PdfDocumentToPptx(
            NativeHandle handle,
            out nuint outLen,
            out int errorCode);

        /// <summary>Converts the entire PDF to XLSX bytes. Free with FreeBytes.</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_document_to_xlsx")]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr PdfDocumentToXlsx(
            NativeHandle handle,
            out nuint outLen,
            out int errorCode);

        /// <summary>Opens a PDF from DOCX bytes.</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_document_open_from_docx_bytes")]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial NativeHandle PdfDocumentOpenFromDocxBytes(
            [In] byte[] data,
            nuint length,
            out int errorCode);

        /// <summary>Opens a PDF from PPTX bytes.</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_document_open_from_pptx_bytes")]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial NativeHandle PdfDocumentOpenFromPptxBytes(
            [In] byte[] data,
            nuint length,
            out int errorCode);

        /// <summary>Opens a PDF from XLSX bytes.</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_document_open_from_xlsx_bytes")]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial NativeHandle PdfDocumentOpenFromXlsxBytes(
            [In] byte[] data,
            nuint length,
            out int errorCode);

        // ── OCR model provisioning ────────────────────────────

        /// <summary>
        /// Downloads the shared OCR detector + per-language recognition
        /// model and dictionary into the model cache dir and returns
        /// that dir as a native UTF-8 string (caller frees with
        /// FreeString). <paramref name="languagesCsv"/> is comma-joined
        /// language codes; NULL/empty → English.
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "pdf_oxide_prefetch_models", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial nint PdfOxidePrefetchModels(
            string languagesCsv,
            out int errorCode);

        /// <summary>
        /// Air-gapped OCR model manifest as a UTF-8 JSON string; caller
        /// frees with FreeString. Never errors.
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "pdf_oxide_model_manifest")]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial nint PdfOxideModelManifest();

        /// <summary>
        /// 1 if this build can actually download models (compiled with
        /// the ocr feature); 0 otherwise.
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "pdf_oxide_prefetch_available")]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int PdfOxidePrefetchAvailable();

        // ── Crypto provider ─────────────────────────────

        /// <summary>
        /// Returns the name of the active cryptographic provider as
        /// a native UTF-8 string. Caller must free with FreeString.
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "pdf_oxide_crypto_active_provider")]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial nint PdfOxideCryptoActiveProvider();

        /// <summary>
        /// 1 if the FIPS-validated aws-lc-rs provider was compiled
        /// into this binary; 0 otherwise.
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "pdf_oxide_crypto_fips_available")]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int PdfOxideCryptoFipsAvailable();

        /// <summary>
        /// Install the FIPS-validated aws-lc-rs provider as the
        /// process-wide active backend. Returns 0 on success, 1 if
        /// FIPS not compiled in, 2 if a provider is already set.
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "pdf_oxide_crypto_use_fips")]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int PdfOxideCryptoUseFips();

        /// <summary>
        /// Install the runtime crypto-governance policy from its
        /// grammar string. 0 = ok, 1 = invalid arg, 2 = parse error
        /// (not installed), 3 = already set.
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "pdf_oxide_crypto_set_policy", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int PdfOxideCryptoSetPolicy(string spec);

        /// <summary>Active crypto policy as a UTF-8 grammar string; caller frees with FreeString.</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_oxide_crypto_policy")]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial nint PdfOxideCryptoPolicy();

        /// <summary>Comma-joined exercised-algorithm tokens; caller frees with FreeString.</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_oxide_crypto_inventory")]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial nint PdfOxideCryptoInventory();

        /// <summary>CycloneDX 1.6 crypto BOM (JSON); caller frees with FreeString.</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_oxide_crypto_cbom")]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial nint PdfOxideCryptoCbom();

        /// <summary>
        /// Gets the width of a page in PDF points.
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "pdf_page_get_width", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial float pdf_page_get_width(
            NativeHandle handle,
            int pageIndex,
            out int errorCode);

        /// <summary>
        /// Gets the height of a page in PDF points.
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "pdf_page_get_height", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial float pdf_page_get_height(
            NativeHandle handle,
            int pageIndex,
            out int errorCode);

        // Phase 2 declarations moved to existing regions above (Barcode API, Digital Signature API, Rendering API)

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        [return: MarshalAs(UnmanagedType.I1)]
        public static partial bool pdf_document_is_encrypted(NativeHandle handle);

        // pdf_has_form_fields is defined in Form Field API region above - removed duplicate

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int pdf_document_search_all(NativeHandle handle, [MarshalAs(UnmanagedType.LPUTF8Str)] string query, [MarshalAs(UnmanagedType.I1)] bool caseSensitive, out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int pdf_document_search_page(NativeHandle handle, int pageIndex, [MarshalAs(UnmanagedType.LPUTF8Str)] string query, [MarshalAs(UnmanagedType.I1)] bool caseSensitive, out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_document_export_form_data_to_bytes(IntPtr documentHandle, int formatType, out UIntPtr outLen, out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_document_extract_all_text(IntPtr handle, out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_document_to_html_all(IntPtr handle, out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_document_to_plain_text_all(IntPtr handle, out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        [return: MarshalAs(UnmanagedType.I1)]
        public static partial bool pdf_document_is_encrypted(IntPtr handle);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        [return: MarshalAs(UnmanagedType.I1)]
        public static partial bool pdf_document_authenticate(IntPtr handle, [MarshalAs(UnmanagedType.LPUTF8Str)] string password, out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_document_extract_words(IntPtr handle, int pageIndex, out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_document_extract_text_lines(IntPtr handle, int pageIndex, out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_document_extract_tables(IntPtr handle, int pageIndex, out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_document_extract_text_in_rect(IntPtr handle, int pageIndex, float x, float y, float w, float h, out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_document_get_form_fields(IntPtr handle, out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int pdf_document_remove_headers(IntPtr handle, float threshold, out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int pdf_document_remove_footers(IntPtr handle, float threshold, out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int pdf_document_remove_artifacts(IntPtr handle, float threshold, out int errorCode);

        // Search
        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_document_search_all(IntPtr handle, [MarshalAs(UnmanagedType.LPUTF8Str)] string searchTerm, [MarshalAs(UnmanagedType.I1)] bool caseSensitive, out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_document_search_page(IntPtr handle, int pageIndex, [MarshalAs(UnmanagedType.LPUTF8Str)] string searchTerm, [MarshalAs(UnmanagedType.I1)] bool caseSensitive, out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int pdf_document_prepare_search(IntPtr handle, out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int pdf_document_clear_search_index(IntPtr handle, out int errorCode);

        // Paths
        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_document_extract_paths(IntPtr handle, int pageIndex, out int errorCode);

        // Metadata
        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_document_get_page_labels(IntPtr handle, out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_document_get_xmp_metadata(IntPtr handle, out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_document_get_info_json(IntPtr handle, out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_document_get_viewer_settings(IntPtr handle, out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial void pdf_page_get_media_box(IntPtr handle, int pageIndex, out float x, out float y, out float width, out float height, out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial void pdf_page_get_crop_box(IntPtr handle, int pageIndex, out float x, out float y, out float width, out float height, out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial void pdf_page_get_art_box(IntPtr handle, int pageIndex, out float x, out float y, out float width, out float height, out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial void pdf_page_get_bleed_box(IntPtr handle, int pageIndex, out float x, out float y, out float width, out float height, out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial void pdf_page_get_trim_box(IntPtr handle, int pageIndex, out float x, out float y, out float width, out float height, out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_document_get_open_action(IntPtr handle, out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_document_get_outline(IntPtr handle, out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_document_plan_split_by_bookmarks(
            IntPtr handle, string optionsJson, out int errorCode);

        // Chars
        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_document_extract_chars(IntPtr handle, int pageIndex, out int errorCode);

        // Fonts
        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_document_get_embedded_fonts(IntPtr handle, int pageIndex, out int errorCode);

        // Region extraction
        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_document_extract_words_in_rect(IntPtr handle, int pageIndex, float x, float y, float w, float h, out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_document_extract_images_in_rect(IntPtr handle, int pageIndex, float x, float y, float w, float h, out int errorCode);

        /// <summary>
        /// Opens a PDF document with a password.
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "pdf_document_open_with_password", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial NativeHandle pdf_document_open_with_password(
            string path,
            string password,
            out int errorCode);

        /// <summary>
        /// Gets embedded images from a page.
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "pdf_document_get_embedded_images", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial NativeHandle pdf_document_get_embedded_images(
            NativeHandle handle,
            int pageIndex,
            out int errorCode);

        /// <summary>
        /// Erases the header on a specific page.
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "pdf_document_erase_header", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int pdf_document_erase_header(
            NativeHandle handle,
            int pageIndex,
            out int errorCode);

        /// <summary>
        /// Erases the footer on a specific page.
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "pdf_document_erase_footer", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int pdf_document_erase_footer(
            NativeHandle handle,
            int pageIndex,
            out int errorCode);

        /// <summary>
        /// Erases artifacts on a specific page.
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "pdf_document_erase_artifacts", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int pdf_document_erase_artifacts(
            NativeHandle handle,
            int pageIndex,
            out int errorCode);

        /// <summary>
        /// Extracts text lines within a rectangular region on a page.
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "pdf_document_extract_lines_in_rect", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial NativeHandle pdf_document_extract_lines_in_rect(
            NativeHandle handle,
            int pageIndex,
            float x,
            float y,
            float w,
            float h,
            out int errorCode);

        /// <summary>
        /// Extracts tables within a rectangular region on a page.
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "pdf_document_extract_tables_in_rect", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial NativeHandle pdf_document_extract_tables_in_rect(
            NativeHandle handle,
            int pageIndex,
            float x,
            float y,
            float w,
            float h,
            out int errorCode);

        /// <summary>
        /// Gets page elements (text spans) for a page.
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "pdf_page_get_elements", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial NativeHandle pdf_page_get_elements(
            NativeHandle handle,
            int pageIndex,
            out int errorCode);

        /// <summary>
        /// Gets the rotation of a page in degrees.
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "pdf_page_get_rotation", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int pdf_page_get_rotation(
            NativeHandle handle,
            int pageIndex,
            out int errorCode);

        [LibraryImport(LibName, EntryPoint = "pdf_document_get_embedded_images", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_document_get_embedded_images(
            IntPtr handle,
            int pageIndex,
            out int errorCode);

        // These bindings target the canonical snake_case C-ABI symbols exported
        // by the cdylib (the PascalCase methods above bind PascalCase aliases).
        // They are additive raw declarations so every documented C symbol has a
        // direct P/Invoke; the high-level lifetime/SafeHandle logic is unchanged.

        [LibraryImport(LibName, EntryPoint = "pdf_document_open", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_document_open(string path, out int errorCode);

        [LibraryImport(LibName, EntryPoint = "pdf_document_free")]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial void pdf_document_free(IntPtr handle);

        [LibraryImport(LibName, EntryPoint = "pdf_document_get_page_count")]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int pdf_document_get_page_count(IntPtr handle, out int errorCode);

        [LibraryImport(LibName, EntryPoint = "pdf_document_extract_text")]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_document_extract_text(IntPtr handle, int pageIndex, out int errorCode);

        [LibraryImport(LibName, EntryPoint = "pdf_document_to_markdown")]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_document_to_markdown(IntPtr handle, int pageIndex, out int errorCode);

        [LibraryImport(LibName, EntryPoint = "pdf_document_to_html")]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_document_to_html(IntPtr handle, int pageIndex, out int errorCode);

        [LibraryImport(LibName, EntryPoint = "pdf_document_to_plain_text")]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_document_to_plain_text(IntPtr handle, int pageIndex, out int errorCode);

        [LibraryImport(LibName, EntryPoint = "pdf_document_get_source_bytes")]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_document_get_source_bytes(IntPtr document, out nuint outLen, out int errorCode);
    }
}
