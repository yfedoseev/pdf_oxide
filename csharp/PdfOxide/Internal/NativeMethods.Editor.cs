using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace PdfOxide.Internal
{
    // DocumentEditor: mutation, save, forms and FDF/XFDF import/export.
    internal static partial class NativeMethods
    {
        /// <summary>
        /// Opens a PDF document for editing.
        /// </summary>
        /// <param name="path">UTF-8 null-terminated file path.</param>
        /// <param name="errorCode">Output parameter for error code.</param>
        /// <returns>Opaque handle to DocumentEditor, or null on error.</returns>
        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Custom, StringMarshallingCustomType = typeof(CStringMarshaller))]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial NativeHandle DocumentEditorOpen(
            string path,
            out int errorCode);

        /// <summary>
        /// Frees a DocumentEditor handle.
        /// </summary>
        /// <param name="handle">The handle to free.</param>
        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial void DocumentEditorFree(IntPtr handle);

        /// <summary>
        /// Checks if the document has been modified.
        /// </summary>
        /// <param name="handle">The editor handle.</param>
        /// <returns>True if modified, false otherwise.</returns>
        [LibraryImport(LibName, EntryPoint = "document_editor_is_modified", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        [return: MarshalAs(UnmanagedType.I1)]
        public static partial bool DocumentEditorIsModified(NativeHandle handle);

        /// <summary>
        /// Gets the source file path.
        /// </summary>
        /// <param name="handle">The editor handle.</param>
        /// <param name="errorCode">Output parameter for error code.</param>
        /// <returns>UTF-8 null-terminated string pointer (must be freed with FreeString).</returns>
        [LibraryImport(LibName, EntryPoint = "document_editor_get_source_path", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr DocumentEditorGetSourcePath(
            NativeHandle handle,
            out int errorCode);

        /// <summary>
        /// Gets the PDF version.
        /// </summary>
        /// <param name="handle">The editor handle.</param>
        /// <param name="major">Output parameter for major version number.</param>
        /// <param name="minor">Output parameter for minor version number.</param>
        [LibraryImport(LibName, EntryPoint = "document_editor_get_version", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial void DocumentEditorGetVersion(
            NativeHandle handle,
            out byte major,
            out byte minor);

        /// <summary>
        /// Gets the number of pages in the document.
        /// </summary>
        /// <param name="handle">The editor handle.</param>
        /// <param name="errorCode">Output parameter for error code.</param>
        /// <returns>The page count, or -1 on error.</returns>
        [LibraryImport(LibName, EntryPoint = "document_editor_get_page_count", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int DocumentEditorGetPageCount(
            NativeHandle handle,
            out int errorCode);

        /// <summary>
        /// Gets the document title.
        /// </summary>
        /// <param name="handle">The editor handle.</param>
        /// <param name="errorCode">Output parameter for error code.</param>
        /// <returns>UTF-8 null-terminated string pointer (must be freed with FreeString), or null if not set.</returns>
        [LibraryImport(LibName, EntryPoint = "document_editor_get_title", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr DocumentEditorGetTitle(
            NativeHandle handle,
            out int errorCode);

        /// <summary>
        /// Sets the document title.
        /// </summary>
        /// <param name="handle">The editor handle.</param>
        /// <param name="title">UTF-8 null-terminated title string.</param>
        /// <param name="errorCode">Output parameter for error code.</param>
        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Custom, StringMarshallingCustomType = typeof(CStringMarshaller))]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial void DocumentEditorSetTitle(
            NativeHandle handle,
            string title,
            out int errorCode);

        /// <summary>
        /// Gets the document author.
        /// </summary>
        /// <param name="handle">The editor handle.</param>
        /// <param name="errorCode">Output parameter for error code.</param>
        /// <returns>UTF-8 null-terminated string pointer (must be freed with FreeString), or null if not set.</returns>
        [LibraryImport(LibName, EntryPoint = "document_editor_get_author", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr DocumentEditorGetAuthor(
            NativeHandle handle,
            out int errorCode);

        /// <summary>
        /// Sets the document author.
        /// </summary>
        /// <param name="handle">The editor handle.</param>
        /// <param name="author">UTF-8 null-terminated author string.</param>
        /// <param name="errorCode">Output parameter for error code.</param>
        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Custom, StringMarshallingCustomType = typeof(CStringMarshaller))]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial void DocumentEditorSetAuthor(
            NativeHandle handle,
            string author,
            out int errorCode);

        /// <summary>
        /// Gets the document subject.
        /// </summary>
        /// <param name="handle">The editor handle.</param>
        /// <param name="errorCode">Output parameter for error code.</param>
        /// <returns>UTF-8 null-terminated string pointer (must be freed with FreeString), or null if not set.</returns>
        [LibraryImport(LibName, EntryPoint = "document_editor_get_subject", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr DocumentEditorGetSubject(
            NativeHandle handle,
            out int errorCode);

        /// <summary>
        /// Sets the document subject.
        /// </summary>
        /// <param name="handle">The editor handle.</param>
        /// <param name="subject">UTF-8 null-terminated subject string.</param>
        /// <param name="errorCode">Output parameter for error code.</param>
        [LibraryImport(LibName, EntryPoint = "document_editor_set_subject", StringMarshalling = StringMarshalling.Custom, StringMarshallingCustomType = typeof(CStringMarshaller))]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial void DocumentEditorSetSubject(
            NativeHandle handle,
            string subject,
            out int errorCode);

        /// <summary>
        /// Saves the document to a file.
        /// </summary>
        /// <param name="handle">The editor handle.</param>
        /// <param name="path">UTF-8 null-terminated output file path.</param>
        /// <param name="errorCode">Output parameter for error code.</param>
        /// <returns>0 on success, non-zero on error.</returns>
        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Custom, StringMarshallingCustomType = typeof(CStringMarshaller))]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int DocumentEditorSave(
            NativeHandle handle,
            string path,
            out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int pdf_editor_import_fdf_bytes(NativeHandle documentHandle, byte[] data, UIntPtr dataLen, out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int pdf_editor_import_xfdf_bytes(NativeHandle documentHandle, byte[] data, UIntPtr dataLen, out int errorCode);

        // --- Cache functions used by CacheManager ---

        /// <summary>
        /// Gets the producer metadata from a DocumentEditor.
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "document_editor_get_producer", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr document_editor_get_producer(
            NativeHandle handle,
            out int errorCode);

        /// <summary>
        /// Sets the producer metadata on a DocumentEditor.
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "document_editor_set_producer", StringMarshalling = StringMarshalling.Custom, StringMarshallingCustomType = typeof(CStringMarshaller))]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int document_editor_set_producer(
            NativeHandle handle,
            string value,
            out int errorCode);

        /// <summary>
        /// Gets the creation date from a DocumentEditor.
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "document_editor_get_creation_date", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr document_editor_get_creation_date(
            NativeHandle handle,
            out int errorCode);

        /// <summary>
        /// Sets the creation date on a DocumentEditor.
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "document_editor_set_creation_date", StringMarshalling = StringMarshalling.Custom, StringMarshallingCustomType = typeof(CStringMarshaller))]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int document_editor_set_creation_date(
            NativeHandle handle,
            string dateStr,
            out int errorCode);

        /// <summary>
        /// Deletes a page from the document.
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "document_editor_delete_page", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int document_editor_delete_page(
            NativeHandle handle,
            int pageIndex,
            out int errorCode);

        /// <summary>
        /// Moves a page from one position to another.
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "document_editor_move_page", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int document_editor_move_page(
            NativeHandle handle,
            int from,
            int to,
            out int errorCode);

        /// <summary>
        /// Gets the rotation of a page in degrees.
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "document_editor_get_page_rotation", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int document_editor_get_page_rotation(
            NativeHandle handle,
            int page,
            out int errorCode);

        /// <summary>
        /// Sets the rotation of a page in degrees.
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "document_editor_set_page_rotation", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int document_editor_set_page_rotation(
            NativeHandle handle,
            int page,
            int degrees,
            out int errorCode);

        /// <summary>
        /// Erases content in a rectangular region on a page.
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "document_editor_erase_region", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int document_editor_erase_region(
            NativeHandle handle,
            int page,
            float x,
            float y,
            float w,
            float h,
            out int errorCode);

        /// <summary>
        /// Flattens annotations on a specific page.
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "document_editor_flatten_annotations", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int document_editor_flatten_annotations(
            NativeHandle handle,
            int page,
            out int errorCode);

        /// <summary>
        /// Flattens all annotations in the entire document.
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "document_editor_flatten_all_annotations", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int document_editor_flatten_all_annotations(
            NativeHandle handle,
            out int errorCode);

        /// <summary>
        /// Crops margins on all pages.
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "document_editor_crop_margins", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int document_editor_crop_margins(
            NativeHandle handle,
            float left,
            float right,
            float top,
            float bottom,
            out int errorCode);

        /// <summary>
        /// Merges pages from another PDF file into the current document.
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "document_editor_merge_from", StringMarshalling = StringMarshalling.Custom, StringMarshallingCustomType = typeof(CStringMarshaller))]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int document_editor_merge_from(
            NativeHandle handle,
            string sourcePath,
            out int errorCode);

        /// <summary>
        /// Saves the document with encryption (user and owner passwords).
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "document_editor_save_encrypted", StringMarshalling = StringMarshalling.Custom, StringMarshallingCustomType = typeof(CStringMarshaller))]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int document_editor_save_encrypted(
            NativeHandle handle,
            string path,
            string userPassword,
            string ownerPassword,
            out int errorCode);

        /// <summary>
        /// Sets a form field value by name.
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "document_editor_set_form_field_value", StringMarshalling = StringMarshalling.Custom, StringMarshallingCustomType = typeof(CStringMarshaller))]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int document_editor_set_form_field_value(
            NativeHandle handle,
            string name,
            string value,
            out int errorCode);

        /// <summary>
        /// Flattens all form fields in the document (bakes values into page content).
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "document_editor_flatten_forms", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int document_editor_flatten_forms(
            NativeHandle handle,
            out int errorCode);

        /// <summary>
        /// Flattens form fields on a specific page.
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "document_editor_flatten_forms_on_page", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int document_editor_flatten_forms_on_page(
            NativeHandle handle,
            int pageIndex,
            out int errorCode);

        /// <summary>
        /// Returns the number of flatten warnings from the last save.
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "document_editor_flatten_warnings_count")]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int document_editor_flatten_warnings_count(NativeHandle handle);

        /// <summary>
        /// Returns the index-th flatten warning as a native string (must be freed with free_string).
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "document_editor_flatten_warning")]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr document_editor_flatten_warning(
            NativeHandle handle,
            int index,
            out int errorCode);

        /// <summary>Opens a DocumentEditor from an in-memory byte buffer.</summary>
        [LibraryImport(LibName, EntryPoint = "document_editor_open_from_bytes")]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial NativeHandle document_editor_open_from_bytes(
            [In] byte[] data,
            nuint length,
            out int errorCode);

        /// <summary>Saves the editor to an in-memory byte buffer.</summary>
        [LibraryImport(LibName, EntryPoint = "document_editor_save_to_bytes")]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr document_editor_save_to_bytes(
            NativeHandle handle,
            out nuint outLen,
            out int errorCode);

        /// <summary>Extracts a subset of pages from the editor into a new in-memory PDF.</summary>
        [LibraryImport(LibName, EntryPoint = "document_editor_extract_pages_to_bytes")]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static unsafe partial IntPtr document_editor_extract_pages_to_bytes(
            NativeHandle handle, int* pages, nuint count, out nuint outLen, out int errorCode);

        /// <summary>Converts the document in-place to the given PDF/A conformance level.</summary>
        [LibraryImport(LibName, EntryPoint = "document_editor_convert_to_pdf_a")]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int document_editor_convert_to_pdf_a(
            NativeHandle handle, int level, out int errorCode);

        /// <summary>Saves the document with AES-256 encryption and returns the bytes.</summary>
        [LibraryImport(LibName, EntryPoint = "document_editor_save_encrypted_to_bytes", StringMarshalling = StringMarshalling.Custom, StringMarshallingCustomType = typeof(CStringMarshaller))]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr document_editor_save_encrypted_to_bytes(
            NativeHandle handle,
            string userPassword,
            string ownerPassword,
            out nuint outLen, out int errorCode);

        /// <summary>Saves the editor to bytes with compress / garbage-collect / linearize options.</summary>
        [LibraryImport(LibName, EntryPoint = "document_editor_save_to_bytes_with_options")]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr document_editor_save_to_bytes_with_options(
            NativeHandle handle,
            [MarshalAs(UnmanagedType.I1)] bool compress,
            [MarshalAs(UnmanagedType.I1)] bool garbageCollect,
            [MarshalAs(UnmanagedType.I1)] bool linearize,
            out nuint outLen,
            out int errorCode);

        /// <summary>Gets the keywords metadata from a DocumentEditor.</summary>
        [LibraryImport(LibName, EntryPoint = "document_editor_get_keywords", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr document_editor_get_keywords(
            NativeHandle handle,
            out int errorCode);

        /// <summary>Sets the keywords metadata on a DocumentEditor.</summary>
        [LibraryImport(LibName, EntryPoint = "document_editor_set_keywords", StringMarshalling = StringMarshalling.Custom, StringMarshallingCustomType = typeof(CStringMarshaller))]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int document_editor_set_keywords(
            NativeHandle handle,
            string keywords,
            out int errorCode);

        /// <summary>Merges pages from an in-memory PDF byte buffer.</summary>
        [LibraryImport(LibName, EntryPoint = "document_editor_merge_from_bytes")]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int document_editor_merge_from_bytes(
            NativeHandle handle,
            [In] byte[] data,
            nuint length,
            out int errorCode);

        /// <summary>Embeds a file attachment into the document.</summary>
        [LibraryImport(LibName, EntryPoint = "document_editor_embed_file", StringMarshalling = StringMarshalling.Custom, StringMarshallingCustomType = typeof(CStringMarshaller))]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int document_editor_embed_file(
            NativeHandle handle,
            string name,
            [In] byte[] data,
            nuint length,
            out int errorCode);

        /// <summary>Applies the redactions of a single page when the document is saved: what they cover is removed from the file.</summary>
        [LibraryImport(LibName, EntryPoint = "document_editor_apply_page_redactions")]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int document_editor_apply_page_redactions(
            NativeHandle handle,
            nuint page,
            out int errorCode);

        /// <summary>Applies the redactions of every page when the document is saved: what they cover is removed from the file.</summary>
        [LibraryImport(LibName, EntryPoint = "document_editor_apply_all_redactions")]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int document_editor_apply_all_redactions(
            NativeHandle handle,
            out int errorCode);

        /// <summary>Rotates all pages by degrees (additive).</summary>
        [LibraryImport(LibName, EntryPoint = "document_editor_rotate_all_pages")]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int document_editor_rotate_all_pages(
            NativeHandle handle,
            int degrees,
            out int errorCode);

        /// <summary>Rotates a single page by degrees (additive).</summary>
        [LibraryImport(LibName, EntryPoint = "document_editor_rotate_page_by")]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int document_editor_rotate_page_by(
            NativeHandle handle,
            nuint page,
            int degrees,
            out int errorCode);

        /// <summary>Gets the MediaBox of a page.</summary>
        [LibraryImport(LibName, EntryPoint = "document_editor_get_page_media_box")]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int document_editor_get_page_media_box(
            NativeHandle handle,
            nuint page,
            out double x, out double y, out double w, out double h,
            out int errorCode);

        /// <summary>Sets the MediaBox of a page.</summary>
        [LibraryImport(LibName, EntryPoint = "document_editor_set_page_media_box")]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int document_editor_set_page_media_box(
            NativeHandle handle,
            nuint page,
            double x, double y, double w, double h,
            out int errorCode);

        /// <summary>Gets the CropBox of a page. Returns zeros if no CropBox is set.</summary>
        [LibraryImport(LibName, EntryPoint = "document_editor_get_page_crop_box")]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int document_editor_get_page_crop_box(
            NativeHandle handle,
            nuint page,
            out double x, out double y, out double w, out double h,
            out int errorCode);

        /// <summary>Sets the CropBox of a page.</summary>
        [LibraryImport(LibName, EntryPoint = "document_editor_set_page_crop_box")]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int document_editor_set_page_crop_box(
            NativeHandle handle,
            nuint page,
            double x, double y, double w, double h,
            out int errorCode);

        /// <summary>
        /// Erases multiple rectangular regions on a page.
        /// rects is a flat [x,y,w,h,...] array; rectsCount is the number of rectangles.
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "document_editor_erase_regions")]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int document_editor_erase_regions(
            NativeHandle handle,
            nuint page,
            [In] double[] rects,
            nuint rectsCount,
            out int errorCode);

        /// <summary>Clears all pending erase-region entries for a page.</summary>
        [LibraryImport(LibName, EntryPoint = "document_editor_clear_erase_regions")]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int document_editor_clear_erase_regions(
            NativeHandle handle,
            nuint page,
            out int errorCode);

        /// <summary>Returns 1 if marked for flatten, 0 if not, -1 on error.</summary>
        [LibraryImport(LibName, EntryPoint = "document_editor_is_page_marked_for_flatten")]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int document_editor_is_page_marked_for_flatten(
            NativeHandle handle,
            nuint page);

        /// <summary>Removes the flatten mark from a page.</summary>
        [LibraryImport(LibName, EntryPoint = "document_editor_unmark_page_for_flatten")]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int document_editor_unmark_page_for_flatten(
            NativeHandle handle,
            nuint page,
            out int errorCode);

        /// <summary>Returns 1 if marked for redaction, 0 if not, -1 on error.</summary>
        [LibraryImport(LibName, EntryPoint = "document_editor_is_page_marked_for_redaction")]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int document_editor_is_page_marked_for_redaction(
            NativeHandle handle,
            nuint page);

        /// <summary>Removes the redaction mark from a page.</summary>
        [LibraryImport(LibName, EntryPoint = "document_editor_unmark_page_for_redaction")]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int document_editor_unmark_page_for_redaction(
            NativeHandle handle,
            nuint page,
            out int errorCode);

        [LibraryImport(LibName, EntryPoint = "document_editor_open", StringMarshalling = StringMarshalling.Custom, StringMarshallingCustomType = typeof(CStringMarshaller))]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr document_editor_open(string path, out int errorCode);

        [LibraryImport(LibName, EntryPoint = "document_editor_free")]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial void document_editor_free(IntPtr handle);

        [LibraryImport(LibName, EntryPoint = "document_editor_save", StringMarshalling = StringMarshalling.Custom, StringMarshallingCustomType = typeof(CStringMarshaller))]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int document_editor_save(IntPtr handle, string path, out int errorCode);
    }
}
