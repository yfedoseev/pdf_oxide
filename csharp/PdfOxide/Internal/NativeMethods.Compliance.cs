using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace PdfOxide.Internal
{
    // PDF/A, PDF/X, PDF/UA validation, OCR, accessibility, optimization and enterprise operations.
    internal static partial class NativeMethods
    {
        // v0.3.27: replaced hallucinated P/Invoke declarations with the real
        // FFI bridge added to src/ffi.rs. These 4 functions match the Rust
        // OcrEngine API and the Go/Node.js bindings. When the crate is built
        // without --features ocr (the default), each function returns
        // ERR_UNSUPPORTED (6).

        /// <summary>
        /// Creates an OCR engine from ONNX model file paths.
        /// Returns ERR_UNSUPPORTED when the native library was built without OCR support.
        /// </summary>
        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Custom, StringMarshallingCustomType = typeof(CStringMarshaller))]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_ocr_engine_create(
            string detModelPath,
            string recModelPath,
            string dictPath,
            out int errorCode);

        /// <summary>
        /// Frees an OCR engine handle created by pdf_ocr_engine_create.
        /// </summary>
        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial void pdf_ocr_engine_free(IntPtr engine);

        /// <summary>
        /// Checks whether a page would benefit from OCR (scanned image, no text layer).
        /// </summary>
        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        [return: MarshalAs(UnmanagedType.I1)]
        public static partial bool pdf_ocr_page_needs_ocr(
            NativeHandle documentHandle,
            int pageIndex,
            out int errorCode);

        /// <summary>
        /// Runs OCR on a page and returns the recognized text as a UTF-8 C string.
        /// The engine parameter may be IntPtr.Zero, in which case the function returns an error.
        /// Caller must free the returned string with FreeString().
        /// </summary>
        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_ocr_extract_text(
            NativeHandle documentHandle,
            int pageIndex,
            IntPtr engine,
            out int errorCode);

        /// <summary>
        /// Validates document against PDF/UA standard.
        /// </summary>
        /// <param name="handle">The document handle.</param>
        /// <param name="level">PDF/UA level (0=1, 1=2).</param>
        /// <param name="errorCode">Output parameter for error code.</param>
        /// <returns>Validation result handle, or null on error.</returns>
        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial NativeHandle pdf_validate_pdf_ua(
            NativeHandle handle,
            int level,
            out int errorCode);

        /// <summary>
        /// Converts document to PDF/A compliance.
        /// </summary>
        /// <param name="handle">The document handle.</param>
        /// <param name="level">Target PDF/A level.</param>
        /// <param name="errorCode">Output parameter for error code.</param>
        /// <returns>True on success, false on error.</returns>
        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        [return: MarshalAs(UnmanagedType.I1)]
        public static partial bool pdf_convert_to_pdf_a(
            NativeHandle handle,
            int level,
            out int errorCode);

        // PdfValidator wrappers (Pascal-case, consistent IntPtr handles).
        // EntryPoint overrides let these coexist with the divergent legacy
        // declarations earlier in the file.
        [LibraryImport(LibName, EntryPoint = "pdf_validate_pdf_a_level", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr PdfValidatePdfALevel(IntPtr document, int level, out int errorCode);

        [LibraryImport(LibName, EntryPoint = "pdf_pdf_a_is_compliant", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        [return: MarshalAs(UnmanagedType.I1)]
        public static partial bool PdfPdfAIsCompliant(IntPtr results, out int errorCode);

        [LibraryImport(LibName, EntryPoint = "pdf_pdf_a_error_count", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int PdfPdfAErrorCount(IntPtr results);

        [LibraryImport(LibName, EntryPoint = "pdf_pdf_a_warning_count", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int PdfPdfAWarningCount(IntPtr results);

        [LibraryImport(LibName, EntryPoint = "pdf_pdf_a_get_error", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr PdfPdfAGetError(IntPtr results, int index, out int errorCode);

        // The C ABI also has pdf_pdf_a_get_warning; this binding reads only
        // the count today and leaves the list empty.

        [LibraryImport(LibName, EntryPoint = "pdf_pdf_a_results_free", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial void PdfPdfAResultsFree(IntPtr results);

        [LibraryImport(LibName, EntryPoint = "pdf_validate_pdf_x_level", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr PdfValidatePdfXLevel(IntPtr document, int level, out int errorCode);

        [LibraryImport(LibName, EntryPoint = "pdf_pdf_x_is_compliant", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        [return: MarshalAs(UnmanagedType.I1)]
        public static partial bool PdfPdfXIsCompliant(IntPtr results, out int errorCode);

        [LibraryImport(LibName, EntryPoint = "pdf_pdf_x_error_count", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int PdfPdfXErrorCount(IntPtr results);

        [LibraryImport(LibName, EntryPoint = "pdf_pdf_x_get_error", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr PdfPdfXGetError(IntPtr results, int index, out int errorCode);

        [LibraryImport(LibName, EntryPoint = "pdf_pdf_x_results_free", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial void PdfPdfXResultsFree(IntPtr results);

        [LibraryImport(LibName, EntryPoint = "pdf_pdf_x_warning_count", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int PdfPdfXWarningCount(IntPtr results);

        [LibraryImport(LibName, EntryPoint = "pdf_pdf_x_get_warning", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr PdfPdfXGetWarning(IntPtr results, int index, out int errorCode);

        [LibraryImport(LibName, EntryPoint = "pdf_pdf_x_unchecked_rule_count", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int PdfPdfXUncheckedRuleCount(IntPtr results);

        [LibraryImport(LibName, EntryPoint = "pdf_pdf_x_get_unchecked_rule", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr PdfPdfXGetUncheckedRule(IntPtr results, int index, out int errorCode);

        [LibraryImport(LibName, EntryPoint = "pdf_validate_pdf_ua", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr PdfValidatePdfUa(IntPtr document, int level, out int errorCode);

        [LibraryImport(LibName, EntryPoint = "pdf_pdf_ua_is_accessible", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        [return: MarshalAs(UnmanagedType.I1)]
        public static partial bool PdfPdfUaIsAccessible(IntPtr results, out int errorCode);

        [LibraryImport(LibName, EntryPoint = "pdf_pdf_ua_error_count", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int PdfPdfUaErrorCount(IntPtr results);

        [LibraryImport(LibName, EntryPoint = "pdf_pdf_ua_warning_count", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int PdfPdfUaWarningCount(IntPtr results);

        [LibraryImport(LibName, EntryPoint = "pdf_pdf_ua_get_error", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr PdfPdfUaGetError(IntPtr results, int index, out int errorCode);

        [LibraryImport(LibName, EntryPoint = "pdf_pdf_ua_get_warning", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr PdfPdfUaGetWarning(IntPtr results, int index, out int errorCode);

        [LibraryImport(LibName, EntryPoint = "pdf_pdf_ua_results_free", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial void PdfPdfUaResultsFree(IntPtr results);

        // OCR wrappers that take an IntPtr document handle (Core/OcrEngine.cs
        // uses IntPtr throughout). Parallel entries above use NativeHandle
        // and can't be called from the IntPtr code path directly.
        [LibraryImport(LibName, EntryPoint = "pdf_ocr_page_needs_ocr", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        [return: MarshalAs(UnmanagedType.I1)]
        public static partial bool OcrPageNeedsOcrByPtr(NativeHandle documentHandle, int pageIndex, out int errorCode);

        [LibraryImport(LibName, EntryPoint = "pdf_ocr_extract_text", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr OcrExtractTextByPtr(NativeHandle documentHandle, int pageIndex, IntPtr engine, out int errorCode);

        // PAdES Level Enforcement

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int pdf_pdf_ua_warning_count(IntPtr resultsHandle);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_pdf_ua_get_warning(IntPtr resultsHandle, int index, out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        [return: MarshalAs(UnmanagedType.I1)]
        public static partial bool pdf_pdf_ua_get_stats(
            IntPtr resultsHandle,
            out int outStructElements, out int outImages, out int outTables,
            out int outForms, out int outAnnotations, out int outPages,
            out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        [return: MarshalAs(UnmanagedType.I1)]
        public static partial bool pdf_document_has_xfa(IntPtr handle);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_validate_pdf_a_level(IntPtr document, int level, out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        [return: MarshalAs(UnmanagedType.I1)]
        public static partial bool pdf_pdf_a_is_compliant(IntPtr results, out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int pdf_pdf_a_error_count(IntPtr results);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_pdf_a_get_error(IntPtr results, int index, out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial void pdf_pdf_a_results_free(IntPtr results);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_validate_pdf_x_level(IntPtr document, int level, out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        [return: MarshalAs(UnmanagedType.I1)]
        public static partial bool pdf_pdf_x_is_compliant(IntPtr results, out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int pdf_pdf_x_error_count(IntPtr results);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_pdf_x_get_error(IntPtr results, int index, out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial void pdf_pdf_x_results_free(IntPtr results);

        /// <summary>Queues an explicit destructive redaction rectangle.</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_redaction_add")]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int pdf_redaction_add(
            NativeHandle handle,
            nuint page,
            double x1,
            double y1,
            double x2,
            double y2,
            double r,
            double g,
            double b,
            out int errorCode);

        /// <summary>Number of queued redaction regions for a page.</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_redaction_count")]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int pdf_redaction_count(
            NativeHandle handle,
            nuint page,
            out int errorCode);

        /// <summary>Destructively applies all queued redactions; returns glyphs removed.</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_redaction_apply")]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int pdf_redaction_apply(
            NativeHandle handle,
            [MarshalAs(UnmanagedType.U1)] bool scrubMetadata,
            double r,
            double g,
            double b,
            out int errorCode);

        /// <summary>
        /// Standalone document sanitization: strips /Info, the catalog XMP
        /// /Metadata stream, document JavaScript and /Names/EmbeddedFiles
        /// without any geometric redaction. Returns the annotation count
        /// removed, or -1 on error.
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "pdf_redaction_scrub_metadata")]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int pdf_redaction_scrub_metadata(
            NativeHandle handle,
            out int errorCode);

        /// <summary>
        /// Gets the number of warnings from PDF/A validation results.
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "pdf_pdf_a_warning_count", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int pdf_pdf_a_warning_count(NativeHandle results);

        /// <summary>
        /// Gets the number of errors from PDF/UA validation results.
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "pdf_pdf_ua_error_count", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int pdf_pdf_ua_error_count(NativeHandle results);

        /// <summary>
        /// Gets an error message from PDF/UA validation results by index.
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "pdf_pdf_ua_get_error", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_pdf_ua_get_error(
            NativeHandle results,
            int index,
            out int errorCode);

        /// <summary>
        /// Checks if the document is accessible according to PDF/UA validation.
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "pdf_pdf_ua_is_accessible", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        [return: MarshalAs(UnmanagedType.I1)]
        public static partial bool pdf_pdf_ua_is_accessible(
            NativeHandle results,
            out int errorCode);

        /// <summary>
        /// Frees PDF/UA validation results.
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "pdf_pdf_ua_results_free", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial void pdf_pdf_ua_results_free(IntPtr results);
    }
}
