using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace PdfOxide.Internal
{
    // Creating documents: Pdf from Markdown/HTML/text/images, DocumentBuilder, PageBuilder, embedded fonts.
    internal static partial class NativeMethods
    {
        /// <summary>
        /// Creates a PDF from Markdown content.
        /// </summary>
        /// <param name="markdown">UTF-8 null-terminated Markdown content.</param>
        /// <param name="errorCode">Output parameter for error code.</param>
        /// <returns>Opaque handle to Pdf, or null on error.</returns>
        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Custom, StringMarshallingCustomType = typeof(CStringMarshaller))]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial NativeHandle PdfFromMarkdown(
            string markdown,
            out int errorCode);

        /// <summary>
        /// Creates a PDF from HTML content.
        /// </summary>
        /// <param name="html">UTF-8 null-terminated HTML content.</param>
        /// <param name="errorCode">Output parameter for error code.</param>
        /// <returns>Opaque handle to Pdf, or null on error.</returns>
        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Custom, StringMarshallingCustomType = typeof(CStringMarshaller))]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial NativeHandle PdfFromHtml(
            string html,
            out int errorCode);

        /// <summary>
        /// Creates a PDF from plain text content.
        /// </summary>
        /// <param name="text">UTF-8 null-terminated text content.</param>
        /// <param name="errorCode">Output parameter for error code.</param>
        /// <returns>Opaque handle to Pdf, or null on error.</returns>
        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Custom, StringMarshallingCustomType = typeof(CStringMarshaller))]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial NativeHandle PdfFromText(
            string text,
            out int errorCode);

        /// <summary>
        /// Saves a PDF to file.
        /// </summary>
        /// <param name="handle">The PDF handle.</param>
        /// <param name="path">UTF-8 null-terminated output file path.</param>
        /// <param name="errorCode">Output parameter for error code.</param>
        /// <returns>0 on success, non-zero on error.</returns>
        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Custom, StringMarshallingCustomType = typeof(CStringMarshaller))]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int PdfSave(
            NativeHandle handle,
            string path,
            out int errorCode);

        /// <summary>
        /// Saves a PDF to memory buffer.
        /// </summary>
        /// <param name="handle">The PDF handle.</param>
        /// <param name="dataLen">Output parameter for buffer length.</param>
        /// <param name="errorCode">Output parameter for error code.</param>
        /// <returns>Pointer to the PDF byte buffer — must be freed with <see cref="FreeBytes"/>, or <see cref="IntPtr.Zero"/> on error.</returns>
        [LibraryImport(LibName, EntryPoint = "pdf_save_to_bytes", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr PdfSaveToBytes(
            NativeHandle handle,
            out int dataLen,
            out int errorCode);

        /// <summary>
        /// Gets the page count from a Pdf handle.
        /// </summary>
        /// <param name="handle">The PDF handle.</param>
        /// <param name="errorCode">Output parameter for error code.</param>
        /// <returns>The page count, or -1 on error.</returns>
        [LibraryImport(LibName, EntryPoint = "pdf_get_page_count", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int PdfGetPageCount(
            NativeHandle handle,
            out int errorCode);

        /// <summary>
        /// Frees a Pdf handle.
        /// </summary>
        /// <param name="handle">The handle to free.</param>
        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial void PdfFree(IntPtr handle);

        // PDF Creator from image (JPEG / PNG → single-page PDF wrapper).
        [LibraryImport(LibName, EntryPoint = "pdf_from_image", StringMarshalling = StringMarshalling.Custom, StringMarshallingCustomType = typeof(CStringMarshaller))]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial NativeHandle PdfFromImage(string path, out int errorCode);

        [LibraryImport(LibName, EntryPoint = "pdf_from_image_bytes", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial NativeHandle PdfFromImageBytes(
            [In] byte[] data,
            int dataLen,
            out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_merge(IntPtr paths, int pathCount, out int dataLen, out int errorCode);

        /// <summary>Load a TTF/OTF font from a file path. Returns an opaque handle or <see cref="IntPtr.Zero"/>.</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_embedded_font_from_file", StringMarshalling = StringMarshalling.Custom, StringMarshallingCustomType = typeof(CStringMarshaller))]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr PdfEmbeddedFontFromFile(string path, out int errorCode);

        /// <summary>Load a TTF/OTF font from raw bytes. <paramref name="name"/> may be null to use the PostScript name.</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_embedded_font_from_bytes", StringMarshalling = StringMarshalling.Custom, StringMarshallingCustomType = typeof(CStringMarshaller))]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr PdfEmbeddedFontFromBytes([In] byte[] data, nuint len, string? name, out int errorCode);

        /// <summary>Free an EmbeddedFont handle. No-op on null. Do not call after a successful <c>PdfDocumentBuilderRegisterEmbeddedFont</c>.</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_embedded_font_free", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial void PdfEmbeddedFontFree(IntPtr handle);

        /// <summary>Create a new DocumentBuilder.</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_document_builder_create", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr PdfDocumentBuilderCreate(out int errorCode);

        /// <summary>Free a DocumentBuilder handle. Safe to call after a terminal (<c>_build</c> / <c>_save</c> / etc.) consumed it.</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_document_builder_free", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial void PdfDocumentBuilderFree(IntPtr handle);

        /// <summary>Set document title.</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_document_builder_set_title", StringMarshalling = StringMarshalling.Custom, StringMarshallingCustomType = typeof(CStringMarshaller))]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int PdfDocumentBuilderSetTitle(IntPtr handle, string title, out int errorCode);

        /// <summary>Set document author.</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_document_builder_set_author", StringMarshalling = StringMarshalling.Custom, StringMarshallingCustomType = typeof(CStringMarshaller))]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int PdfDocumentBuilderSetAuthor(IntPtr handle, string author, out int errorCode);

        /// <summary>Set document subject.</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_document_builder_set_subject", StringMarshalling = StringMarshalling.Custom, StringMarshallingCustomType = typeof(CStringMarshaller))]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int PdfDocumentBuilderSetSubject(IntPtr handle, string subject, out int errorCode);

        /// <summary>Set document keywords.</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_document_builder_set_keywords", StringMarshalling = StringMarshalling.Custom, StringMarshallingCustomType = typeof(CStringMarshaller))]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int PdfDocumentBuilderSetKeywords(IntPtr handle, string keywords, out int errorCode);

        /// <summary>Set the creator application name.</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_document_builder_set_creator", StringMarshalling = StringMarshalling.Custom, StringMarshallingCustomType = typeof(CStringMarshaller))]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int PdfDocumentBuilderSetCreator(IntPtr handle, string creator, out int errorCode);

        /// <summary>Run JavaScript when the document is opened (/OpenAction).</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_document_builder_on_open", StringMarshalling = StringMarshalling.Custom, StringMarshallingCustomType = typeof(CStringMarshaller))]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int PdfDocumentBuilderOnOpen(IntPtr handle, string script, out int errorCode);

        /// <summary>Enable PDF/UA-1 tagged PDF mode (Bundle F-1/F-2).</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_document_builder_tagged_pdf_ua1", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int PdfDocumentBuilderTaggedPdfUa1(IntPtr handle, out int errorCode);

        /// <summary>Set the document's natural language tag, e.g. "en-US" (Bundle F-2).</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_document_builder_language", StringMarshalling = StringMarshalling.Custom, StringMarshallingCustomType = typeof(CStringMarshaller))]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int PdfDocumentBuilderLanguage(IntPtr handle, string lang, out int errorCode);

        /// <summary>Add a role-map entry: custom structure type → standard PDF type (Bundle F-4).</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_document_builder_role_map", StringMarshalling = StringMarshalling.Custom, StringMarshallingCustomType = typeof(CStringMarshaller))]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int PdfDocumentBuilderRoleMap(IntPtr handle, string custom, string standard, out int errorCode);

        /// <summary>Register a TTF/OTF font. CONSUMES <paramref name="font"/> on success.</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_document_builder_register_embedded_font", StringMarshalling = StringMarshalling.Custom, StringMarshallingCustomType = typeof(CStringMarshaller))]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int PdfDocumentBuilderRegisterEmbeddedFont(IntPtr handle, string name, IntPtr font, out int errorCode);

        /// <summary>Start a new A4 page. Returns a page sub-handle. Only one page may be open per builder.</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_document_builder_a4_page", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr PdfDocumentBuilderA4Page(IntPtr handle, out int errorCode);

        /// <summary>Start a new US Letter page.</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_document_builder_letter_page", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr PdfDocumentBuilderLetterPage(IntPtr handle, out int errorCode);

        /// <summary>Start a page with custom dimensions in PDF points.</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_document_builder_page", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr PdfDocumentBuilderPage(IntPtr handle, float width, float height, out int errorCode);

        // PageBuilder — content ops ---------------------------------------------

        /// <summary>Set the font + size for subsequent text on the page.</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_page_builder_font", StringMarshalling = StringMarshalling.Custom, StringMarshallingCustomType = typeof(CStringMarshaller))]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int PdfPageBuilderFont(IntPtr page, string name, float size, out int errorCode);

        /// <summary>Move the cursor to absolute coordinates.</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_page_builder_at", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int PdfPageBuilderAt(IntPtr page, float x, float y, out int errorCode);

        /// <summary>Emit a line of text at the current cursor position.</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_page_builder_text", StringMarshalling = StringMarshalling.Custom, StringMarshallingCustomType = typeof(CStringMarshaller))]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int PdfPageBuilderText(IntPtr page, string text, out int errorCode);

        /// <summary>Emit a heading at the current cursor position.</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_page_builder_heading", StringMarshalling = StringMarshalling.Custom, StringMarshallingCustomType = typeof(CStringMarshaller))]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int PdfPageBuilderHeading(IntPtr page, byte level, string text, out int errorCode);

        /// <summary>Emit a paragraph with automatic line wrapping.</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_page_builder_paragraph", StringMarshalling = StringMarshalling.Custom, StringMarshallingCustomType = typeof(CStringMarshaller))]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int PdfPageBuilderParagraph(IntPtr page, string text, out int errorCode);

        /// <summary>Advance the cursor by the given number of points.</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_page_builder_space", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int PdfPageBuilderSpace(IntPtr page, float points, out int errorCode);

        /// <summary>Draw a horizontal rule across the page.</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_page_builder_horizontal_rule", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int PdfPageBuilderHorizontalRule(IntPtr page, out int errorCode);

        // PageBuilder — annotations (Phase 3) -----------------------------------

        /// <summary>Attach a URL link to the previously-emitted text element.</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_page_builder_link_url", StringMarshalling = StringMarshalling.Custom, StringMarshallingCustomType = typeof(CStringMarshaller))]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int PdfPageBuilderLinkUrl(IntPtr page, string url, out int errorCode);

        /// <summary>Link the previous text to an internal page (zero-based).</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_page_builder_link_page", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int PdfPageBuilderLinkPage(IntPtr page, nuint targetPage, out int errorCode);

        /// <summary>Link the previous text to a named destination.</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_page_builder_link_named", StringMarshalling = StringMarshalling.Custom, StringMarshallingCustomType = typeof(CStringMarshaller))]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int PdfPageBuilderLinkNamed(IntPtr page, string destination, out int errorCode);

        /// <summary>Register a named destination: <c>name</c> goes to page <c>pageIndex</c> (0-based).</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_document_builder_named_destination", StringMarshalling = StringMarshalling.Custom, StringMarshallingCustomType = typeof(CStringMarshaller))]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int PdfDocumentBuilderNamedDestination(IntPtr handle, string name, nuint pageIndex, out int errorCode);

        /// <summary>Link the previous text to a JavaScript action.</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_page_builder_link_javascript", StringMarshalling = StringMarshalling.Custom, StringMarshallingCustomType = typeof(CStringMarshaller))]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int PdfPageBuilderLinkJavascript(IntPtr page, string script, out int errorCode);

        /// <summary>Run JavaScript when this page is opened (/AA /O).</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_page_builder_on_open", StringMarshalling = StringMarshalling.Custom, StringMarshallingCustomType = typeof(CStringMarshaller))]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int PdfPageBuilderOnOpen(IntPtr page, string script, out int errorCode);

        /// <summary>Run JavaScript when this page is closed (/AA /C).</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_page_builder_on_close", StringMarshalling = StringMarshalling.Custom, StringMarshallingCustomType = typeof(CStringMarshaller))]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int PdfPageBuilderOnClose(IntPtr page, string script, out int errorCode);

        /// <summary>Set a keystroke JS action (/AA /K) on the last form field.</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_page_builder_field_keystroke", StringMarshalling = StringMarshalling.Custom, StringMarshallingCustomType = typeof(CStringMarshaller))]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int PdfPageBuilderFieldKeystroke(IntPtr page, string script, out int errorCode);

        /// <summary>Set a format JS action (/AA /F) on the last form field.</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_page_builder_field_format", StringMarshalling = StringMarshalling.Custom, StringMarshallingCustomType = typeof(CStringMarshaller))]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int PdfPageBuilderFieldFormat(IntPtr page, string script, out int errorCode);

        /// <summary>Set a validate JS action (/AA /V) on the last form field.</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_page_builder_field_validate", StringMarshalling = StringMarshalling.Custom, StringMarshallingCustomType = typeof(CStringMarshaller))]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int PdfPageBuilderFieldValidate(IntPtr page, string script, out int errorCode);

        /// <summary>Set a calculate JS action (/AA /C) on the last form field.</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_page_builder_field_calculate", StringMarshalling = StringMarshalling.Custom, StringMarshallingCustomType = typeof(CStringMarshaller))]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int PdfPageBuilderFieldCalculate(IntPtr page, string script, out int errorCode);

        /// <summary>Highlight the previous text (RGB channels 0–1).</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_page_builder_highlight", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int PdfPageBuilderHighlight(IntPtr page, float r, float g, float b, out int errorCode);

        /// <summary>Underline the previous text.</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_page_builder_underline", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int PdfPageBuilderUnderline(IntPtr page, float r, float g, float b, out int errorCode);

        /// <summary>Strikeout the previous text.</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_page_builder_strikeout", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int PdfPageBuilderStrikeout(IntPtr page, float r, float g, float b, out int errorCode);

        /// <summary>Squiggly-underline the previous text.</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_page_builder_squiggly", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int PdfPageBuilderSquiggly(IntPtr page, float r, float g, float b, out int errorCode);

        /// <summary>Attach a sticky-note annotation to the previous text.</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_page_builder_sticky_note", StringMarshalling = StringMarshalling.Custom, StringMarshallingCustomType = typeof(CStringMarshaller))]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int PdfPageBuilderStickyNote(IntPtr page, string text, out int errorCode);

        /// <summary>Place a sticky note at an absolute position on the page.</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_page_builder_sticky_note_at", StringMarshalling = StringMarshalling.Custom, StringMarshallingCustomType = typeof(CStringMarshaller))]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int PdfPageBuilderStickyNoteAt(IntPtr page, float x, float y, string text, out int errorCode);

        /// <summary>Apply a text watermark to the page.</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_page_builder_watermark", StringMarshalling = StringMarshalling.Custom, StringMarshallingCustomType = typeof(CStringMarshaller))]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int PdfPageBuilderWatermark(IntPtr page, string text, out int errorCode);

        /// <summary>Apply the standard "CONFIDENTIAL" diagonal watermark.</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_page_builder_watermark_confidential", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int PdfPageBuilderWatermarkConfidential(IntPtr page, out int errorCode);

        /// <summary>Apply the standard "DRAFT" diagonal watermark.</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_page_builder_watermark_draft", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int PdfPageBuilderWatermarkDraft(IntPtr page, out int errorCode);

        /// <summary>Attach a standard stamp annotation at the cursor (150×50 default).</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_page_builder_stamp", StringMarshalling = StringMarshalling.Custom, StringMarshallingCustomType = typeof(CStringMarshaller))]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int PdfPageBuilderStamp(IntPtr page, string typeName, out int errorCode);

        /// <summary>Place a free-flowing text annotation inside a rectangle.</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_page_builder_freetext", StringMarshalling = StringMarshalling.Custom, StringMarshallingCustomType = typeof(CStringMarshaller))]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int PdfPageBuilderFreetext(IntPtr page, float x, float y, float w, float h, string text, out int errorCode);

        // Form fields

        /// <summary>Add a single-line text form field widget.</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_page_builder_text_field", StringMarshalling = StringMarshalling.Custom, StringMarshallingCustomType = typeof(CStringMarshaller))]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int PdfPageBuilderTextField(
            IntPtr page, string name, float x, float y, float w, float h,
            string? defaultValue, out int errorCode);

        /// <summary>Add a checkbox form field widget.</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_page_builder_checkbox", StringMarshalling = StringMarshalling.Custom, StringMarshallingCustomType = typeof(CStringMarshaller))]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int PdfPageBuilderCheckbox(
            IntPtr page, string name, float x, float y, float w, float h,
            [MarshalAs(UnmanagedType.I4)] bool checkedState, out int errorCode);

        /// <summary>Add a dropdown combo-box form field.</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_page_builder_combo_box", StringMarshalling = StringMarshalling.Custom, StringMarshallingCustomType = typeof(CStringMarshaller))]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static unsafe partial int PdfPageBuilderComboBox(
            IntPtr page, string name, float x, float y, float w, float h,
            byte** options, nuint optionsCount, string? selected,
            out int errorCode);

        /// <summary>Add a radio-button group.</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_page_builder_radio_group", StringMarshalling = StringMarshalling.Custom, StringMarshallingCustomType = typeof(CStringMarshaller))]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static unsafe partial int PdfPageBuilderRadioGroup(
            IntPtr page, string name,
            byte** values, float* xs, float* ys, float* ws, float* hs,
            nuint count, string? selected,
            out int errorCode);

        /// <summary>Add a push-button form field.</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_page_builder_push_button", StringMarshalling = StringMarshalling.Custom, StringMarshallingCustomType = typeof(CStringMarshaller))]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int PdfPageBuilderPushButton(
            IntPtr page, string name, float x, float y, float w, float h,
            string caption, out int errorCode);

        /// <summary>Add an unsigned signature placeholder field.</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_page_builder_signature_field", StringMarshalling = StringMarshalling.Custom, StringMarshallingCustomType = typeof(CStringMarshaller))]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int PdfPageBuilderSignatureField(
            IntPtr page, string name, float x, float y, float w, float h, out int errorCode);

        /// <summary>Add a footnote reference mark inline and record the body for page-end placement.</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_page_builder_footnote", StringMarshalling = StringMarshalling.Custom, StringMarshallingCustomType = typeof(CStringMarshaller))]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int PdfPageBuilderFootnote(
            IntPtr page, string refMark, string noteText, out int errorCode);

        /// <summary>Lay out text as balanced multi-column flow.</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_page_builder_columns", StringMarshalling = StringMarshalling.Custom, StringMarshallingCustomType = typeof(CStringMarshaller))]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int PdfPageBuilderColumns(
            IntPtr page, uint columnCount, float gapPt, string text, out int errorCode);

        /// <summary>Inline text run (advances cursorX only).</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_page_builder_inline", StringMarshalling = StringMarshalling.Custom, StringMarshallingCustomType = typeof(CStringMarshaller))]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int PdfPageBuilderInline(IntPtr page, string text, out int errorCode);

        /// <summary>Inline bold run.</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_page_builder_inline_bold", StringMarshalling = StringMarshalling.Custom, StringMarshallingCustomType = typeof(CStringMarshaller))]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int PdfPageBuilderInlineBold(IntPtr page, string text, out int errorCode);

        /// <summary>Inline italic run.</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_page_builder_inline_italic", StringMarshalling = StringMarshalling.Custom, StringMarshallingCustomType = typeof(CStringMarshaller))]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int PdfPageBuilderInlineItalic(IntPtr page, string text, out int errorCode);

        /// <summary>Inline colored run (RGB 0.0–1.0).</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_page_builder_inline_color", StringMarshalling = StringMarshalling.Custom, StringMarshallingCustomType = typeof(CStringMarshaller))]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int PdfPageBuilderInlineColor(
            IntPtr page, float r, float g, float b, string text, out int errorCode);

        /// <summary>Advance cursorY one line-height; reset cursorX to 72 pt.</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_page_builder_newline")]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int PdfPageBuilderNewline(IntPtr page, out int errorCode);

        /// <summary>Place a 1-D barcode image on the page.
        /// barcodeType: 0=Code128 1=Code39 2=EAN13 3=EAN8 4=UPCA 5=ITF 6=Code93 7=Codabar.</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_page_builder_barcode_1d", StringMarshalling = StringMarshalling.Custom, StringMarshallingCustomType = typeof(CStringMarshaller))]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int PdfPageBuilderBarcode1d(
            IntPtr page, int barcodeType, string data,
            float x, float y, float w, float h, out int errorCode);

        /// <summary>Place a QR-code image on the page (square: size × size).</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_page_builder_barcode_qr", StringMarshalling = StringMarshalling.Custom, StringMarshallingCustomType = typeof(CStringMarshaller))]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int PdfPageBuilderBarcodeQr(
            IntPtr page, string data, float x, float y, float size, out int errorCode);

        /// <summary>Embed an image at (x, y, w, h) without accessibility wrapper.</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_page_builder_image", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static unsafe partial int PdfPageBuilderImage(
            IntPtr page, byte* bytes, nuint len,
            float x, float y, float w, float h, out int errorCode);

        /// <summary>Embed an image with accessibility alt text (PDF/UA-1 Figure).</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_page_builder_image_with_alt", StringMarshalling = StringMarshalling.Custom, StringMarshallingCustomType = typeof(CStringMarshaller))]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static unsafe partial int PdfPageBuilderImageWithAlt(
            IntPtr page, byte* bytes, nuint len,
            float x, float y, float w, float h,
            string altText, out int errorCode);

        /// <summary>Embed a decorative image as an /Artifact (no alt text, PDF/UA-1).</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_page_builder_image_artifact", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static unsafe partial int PdfPageBuilderImageArtifact(
            IntPtr page, byte* bytes, nuint len,
            float x, float y, float w, float h, out int errorCode);

        /// <summary>Draw a stroked rectangle outline.</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_page_builder_rect", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int PdfPageBuilderRect(IntPtr page, float x, float y, float w, float h, out int errorCode);

        /// <summary>Draw a filled rectangle in RGB colour.</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_page_builder_filled_rect", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int PdfPageBuilderFilledRect(IntPtr page, float x, float y, float w, float h, float r, float g, float b, out int errorCode);

        /// <summary>Draw a line from (x1, y1) to (x2, y2).</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_page_builder_line", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int PdfPageBuilderLine(IntPtr page, float x1, float y1, float x2, float y2, out int errorCode);

        // v0.3.39 primitives — buffered Table surface ------------------

        /// <summary>Draw a stroked rectangle with caller-supplied width + RGB colour.</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_page_builder_stroke_rect", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int PdfPageBuilderStrokeRect(
            IntPtr page, float x, float y, float w, float h,
            float width, float r, float g, float b,
            out int errorCode);

        /// <summary>Draw a straight line with caller-supplied width + RGB colour.</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_page_builder_stroke_line", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int PdfPageBuilderStrokeLine(
            IntPtr page, float x1, float y1, float x2, float y2,
            float width, float r, float g, float b,
            out int errorCode);

        /// <summary>Draw a dashed rectangle border. dashArray is alternating on/off lengths in points.</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_page_builder_stroke_rect_dashed")]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static unsafe partial int PdfPageBuilderStrokeRectDashed(
            IntPtr page, float x, float y, float w, float h,
            float width, float r, float g, float b,
            float* dashArray, nuint nDash, float phase,
            out int errorCode);

        /// <summary>Draw a dashed line. dashArray is alternating on/off lengths in points.</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_page_builder_stroke_line_dashed")]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static unsafe partial int PdfPageBuilderStrokeLineDashed(
            IntPtr page, float x1, float y1, float x2, float y2,
            float width, float r, float g, float b,
            float* dashArray, nuint nDash, float phase,
            out int errorCode);

        /// <summary>Place wrapped text inside a rectangle with horizontal alignment (0=Left,1=Center,2=Right).</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_page_builder_text_in_rect", StringMarshalling = StringMarshalling.Custom, StringMarshallingCustomType = typeof(CStringMarshaller))]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int PdfPageBuilderTextInRect(
            IntPtr page, float x, float y, float w, float h,
            string text, int align, out int errorCode);

        /// <summary>Transition to a new page with the same dimensions as the current one.</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_page_builder_new_page_same_size", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int PdfPageBuilderNewPageSameSize(IntPtr page, out int errorCode);

        /// <summary>
        /// Place a buffered table at the current cursor. <c>cellStrings</c>
        /// is a row-major array of UTF-8 C strings of length <c>nRows * nColumns</c>.
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "pdf_page_builder_table", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static unsafe partial int PdfPageBuilderTable(
            IntPtr page,
            nuint nColumns,
            float* widths,
            int* aligns,
            nuint nRows,
            byte** cellStrings,
            int hasHeader,
            out int errorCode);

        [LibraryImport(LibName, EntryPoint = "pdf_page_builder_streaming_table_begin_v2")]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static unsafe partial int PdfPageBuilderStreamingTableBeginV2(
            IntPtr page,
            nuint nColumns,
            byte** headers,
            float* widths,
            int* aligns,
            int repeatHeader,
            int mode,
            nuint sampleRows,
            float minColWidthPt,
            float maxColWidthPt,
            nuint maxRowspan,
            out int errorCode);

        [LibraryImport(LibName, EntryPoint = "pdf_page_builder_streaming_table_push_row")]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static unsafe partial int PdfPageBuilderStreamingTablePushRow(
            IntPtr page,
            nuint nCells,
            byte** cells,
            out int errorCode);

        [LibraryImport(LibName, EntryPoint = "pdf_page_builder_streaming_table_push_row_v2")]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static unsafe partial int PdfPageBuilderStreamingTablePushRowV2(
            IntPtr page,
            nuint nCells,
            byte** cells,
            nuint* rowspans,
            out int errorCode);

        [LibraryImport(LibName, EntryPoint = "pdf_page_builder_streaming_table_set_batch_size")]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int PdfPageBuilderStreamingTableSetBatchSize(IntPtr page, nuint batchSize, out int errorCode);

        [LibraryImport(LibName, EntryPoint = "pdf_page_builder_streaming_table_pending_row_count")]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial nuint PdfPageBuilderStreamingTablePendingRowCount(IntPtr page);

        [LibraryImport(LibName, EntryPoint = "pdf_page_builder_streaming_table_batch_count")]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial nuint PdfPageBuilderStreamingTableBatchCount(IntPtr page);

        [LibraryImport(LibName, EntryPoint = "pdf_page_builder_streaming_table_flush")]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int PdfPageBuilderStreamingTableFlush(IntPtr page, out int errorCode);

        [LibraryImport(LibName, EntryPoint = "pdf_page_builder_streaming_table_finish")]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int PdfPageBuilderStreamingTableFinish(IntPtr page, out int errorCode);

        /// <summary>Commit the page and CONSUME the page handle.</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_page_builder_done", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int PdfPageBuilderDone(IntPtr page, out int errorCode);

        /// <summary>Drop an uncommitted page handle (error-recovery).</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_page_builder_free", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial void PdfPageBuilderFree(IntPtr page);

        // DocumentBuilder — finalisation (each CONSUMES the handle) ------------

        /// <summary>Build the PDF and return the bytes. CONSUMES the handle. Free the output with <see cref="FreeBytes"/>.</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_document_builder_build", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr PdfDocumentBuilderBuild(IntPtr handle, out nuint outLen, out int errorCode);

        /// <summary>Build and save the PDF to a file. CONSUMES the handle.</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_document_builder_save", StringMarshalling = StringMarshalling.Custom, StringMarshallingCustomType = typeof(CStringMarshaller))]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int PdfDocumentBuilderSave(IntPtr handle, string path, out int errorCode);

        /// <summary>Build and save with AES-256 encryption. CONSUMES the handle.</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_document_builder_save_encrypted", StringMarshalling = StringMarshalling.Custom, StringMarshallingCustomType = typeof(CStringMarshaller))]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int PdfDocumentBuilderSaveEncrypted(IntPtr handle, string path, string userPassword, string ownerPassword, out int errorCode);

        /// <summary>Build encrypted bytes. CONSUMES the handle.</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_document_builder_to_bytes_encrypted", StringMarshalling = StringMarshalling.Custom, StringMarshallingCustomType = typeof(CStringMarshaller))]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr PdfDocumentBuilderToBytesEncrypted(IntPtr handle, string userPassword, string ownerPassword, out nuint outLen, out int errorCode);

        // HTML+CSS pipeline -----------------------------------------------------

        /// <summary>Build a PDF by rendering HTML + CSS with a single embedded font.</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_from_html_css", StringMarshalling = StringMarshalling.Custom, StringMarshallingCustomType = typeof(CStringMarshaller))]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr PdfFromHtmlCss(string html, string css, [In] byte[] fontBytes, nuint fontLen, out int errorCode);

        /// <summary>Build a PDF from HTML+CSS with a multi-font cascade. Parallel arrays of length <paramref name="count"/>.</summary>
        // Arrays of pointers cross the boundary as `IntPtr*` rather
        // than `byte**` so the managed-side pinning of `IntPtr[]`
        // doesn't have to reinterpret element type. ABI is identical
        // on every supported platform (`sizeof(IntPtr) ==
        // sizeof(void*)`); the change just lets the caller skip the
        // pointer-type cast.
        [LibraryImport(LibName, EntryPoint = "pdf_from_html_css_with_fonts", StringMarshalling = StringMarshalling.Custom, StringMarshallingCustomType = typeof(CStringMarshaller))]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static unsafe partial IntPtr PdfFromHtmlCssWithFonts(
            string html, string css,
            IntPtr* families, IntPtr* fontBytes, nuint* fontLens,
            nuint count, out int errorCode);

        [LibraryImport(LibName, EntryPoint = "pdf_from_markdown", StringMarshalling = StringMarshalling.Custom, StringMarshallingCustomType = typeof(CStringMarshaller))]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_from_markdown(string markdown, out int errorCode);

        [LibraryImport(LibName, EntryPoint = "pdf_from_html", StringMarshalling = StringMarshalling.Custom, StringMarshallingCustomType = typeof(CStringMarshaller))]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_from_html(string html, out int errorCode);

        [LibraryImport(LibName, EntryPoint = "pdf_from_text", StringMarshalling = StringMarshalling.Custom, StringMarshallingCustomType = typeof(CStringMarshaller))]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_from_text(string text, out int errorCode);

        [LibraryImport(LibName, EntryPoint = "pdf_save", StringMarshalling = StringMarshalling.Custom, StringMarshallingCustomType = typeof(CStringMarshaller))]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int pdf_save(IntPtr handle, string path, out int errorCode);

        [LibraryImport(LibName, EntryPoint = "pdf_free")]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial void pdf_free(IntPtr handle);

        [LibraryImport(LibName, EntryPoint = "pdf_page_builder_streaming_table_begin")]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static unsafe partial int pdf_page_builder_streaming_table_begin(
            IntPtr handle,
            nuint nColumns,
            byte** headers,
            float* widths,
            int* aligns,
            int repeatHeader,
            out int errorCode);
    }
}
