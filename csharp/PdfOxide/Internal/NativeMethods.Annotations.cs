using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace PdfOxide.Internal
{
    // Annotation lists and per-annotation accessors.
    internal static partial class NativeMethods
    {
        // === Document-level annotation list (pdf_oxide_annotation_* / pdf_document_get_page_annotations) ===

        /// <summary>
        /// Gets the annotation list handle for a given page of a document.
        /// </summary>
        /// <param name="handle">The document handle.</param>
        /// <param name="pageIndex">The page index.</param>
        /// <param name="errorCode">Output parameter for error code.</param>
        /// <returns>Opaque handle to the annotation list. Must be freed with <see cref="PdfOxideAnnotationListFree"/>.</returns>
        [LibraryImport(LibName, EntryPoint = "pdf_document_get_page_annotations", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr PdfDocumentGetPageAnnotations(
            IntPtr handle,
            int pageIndex,
            out int errorCode);

        /// <summary>
        /// Returns the number of annotations in an annotation list.
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "pdf_oxide_annotation_count", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int PdfOxideAnnotationCount(IntPtr annotations);

        /// <summary>
        /// Returns the type string of the annotation at <paramref name="index"/> as a UTF-8 pointer (must be freed with <see cref="FreeString"/>).
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "pdf_oxide_annotation_get_type", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr PdfOxideAnnotationGetType(
            IntPtr annotations,
            int index,
            out int errorCode);

        /// <summary>
        /// Returns the content string of the annotation at <paramref name="index"/> as a UTF-8 pointer (must be freed with <see cref="FreeString"/>).
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "pdf_oxide_annotation_get_content", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr PdfOxideAnnotationGetContent(
            IntPtr annotations,
            int index,
            out int errorCode);

        /// <summary>
        /// Gets the bounding rectangle of the annotation at <paramref name="index"/>.
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "pdf_oxide_annotation_get_rect", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial void PdfOxideAnnotationGetRect(
            IntPtr annotations,
            int index,
            out float x,
            out float y,
            out float width,
            out float height,
            out int errorCode);

        /// <summary>
        /// Frees an annotation list handle obtained from <see cref="PdfDocumentGetPageAnnotations"/>.
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "pdf_oxide_annotation_list_free", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial void PdfOxideAnnotationListFree(IntPtr handle);

        /// <summary>
        /// Gets annotations from a page.
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "pdf_document_get_page_annotations", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial NativeHandle pdf_document_get_page_annotations(
            NativeHandle handle,
            int pageIndex,
            out int errorCode);

        /// <summary>
        /// Gets the number of annotations in an annotation list.
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "pdf_oxide_annotation_count", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int pdf_oxide_annotation_count(NativeHandle annotations);

        /// <summary>
        /// Gets the type string of an annotation.
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "pdf_oxide_annotation_get_type", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_oxide_annotation_get_type(
            NativeHandle annotations,
            int index,
            out int errorCode);

        /// <summary>
        /// Gets the content/text of an annotation.
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "pdf_oxide_annotation_get_content", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_oxide_annotation_get_content(
            NativeHandle annotations,
            int index,
            out int errorCode);

        /// <summary>
        /// Gets the bounding rectangle of an annotation.
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "pdf_oxide_annotation_get_rect", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial void pdf_oxide_annotation_get_rect(
            NativeHandle annotations,
            int index,
            out float x,
            out float y,
            out float width,
            out float height,
            out int errorCode);

        /// <summary>
        /// Gets the subtype of an annotation.
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "pdf_oxide_annotation_get_subtype", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_oxide_annotation_get_subtype(
            NativeHandle annotations,
            int index,
            out int errorCode);

        /// <summary>
        /// Checks if an annotation is marked as deleted.
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "pdf_oxide_annotation_is_marked_deleted", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        [return: MarshalAs(UnmanagedType.I1)]
        public static partial bool pdf_oxide_annotation_is_marked_deleted(
            NativeHandle annotations,
            int index,
            out int errorCode);

        /// <summary>
        /// Gets the creation date of an annotation as a Unix timestamp.
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "pdf_oxide_annotation_get_creation_date", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial long pdf_oxide_annotation_get_creation_date(
            NativeHandle annotations,
            int index,
            out int errorCode);

        /// <summary>
        /// Gets the modification date of an annotation as a Unix timestamp.
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "pdf_oxide_annotation_get_modification_date", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial long pdf_oxide_annotation_get_modification_date(
            NativeHandle annotations,
            int index,
            out int errorCode);

        /// <summary>
        /// Gets the author of an annotation.
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "pdf_oxide_annotation_get_author", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_oxide_annotation_get_author(
            NativeHandle annotations,
            int index,
            out int errorCode);

        /// <summary>
        /// Gets the border width of an annotation.
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "pdf_oxide_annotation_get_border_width", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial float pdf_oxide_annotation_get_border_width(
            NativeHandle annotations,
            int index,
            out int errorCode);

        /// <summary>
        /// Gets the color of an annotation as a packed RGB uint (0xRRGGBB).
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "pdf_oxide_annotation_get_color", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial uint pdf_oxide_annotation_get_color(
            NativeHandle annotations,
            int index,
            out int errorCode);

        /// <summary>
        /// Checks if an annotation is hidden.
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "pdf_oxide_annotation_is_hidden", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        [return: MarshalAs(UnmanagedType.I1)]
        public static partial bool pdf_oxide_annotation_is_hidden(
            NativeHandle annotations,
            int index,
            out int errorCode);

        /// <summary>
        /// Checks if an annotation is printable.
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "pdf_oxide_annotation_is_printable", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        [return: MarshalAs(UnmanagedType.I1)]
        public static partial bool pdf_oxide_annotation_is_printable(
            NativeHandle annotations,
            int index,
            out int errorCode);

        /// <summary>
        /// Checks if an annotation is read-only.
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "pdf_oxide_annotation_is_read_only", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        [return: MarshalAs(UnmanagedType.I1)]
        public static partial bool pdf_oxide_annotation_is_read_only(
            NativeHandle annotations,
            int index,
            out int errorCode);

        /// <summary>
        /// Frees an annotation list handle.
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "pdf_oxide_annotation_list_free", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial void pdf_oxide_annotation_list_free(IntPtr handle);

        /// <summary>
        /// Gets a quad point from a highlight annotation.
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "pdf_oxide_highlight_annotation_get_quad_point", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial void pdf_oxide_highlight_annotation_get_quad_point(
            NativeHandle annotations,
            int index,
            int quadIndex,
            out float x1,
            out float y1,
            out float x2,
            out float y2,
            out float x3,
            out float y3,
            out float x4,
            out float y4,
            out int errorCode);

        /// <summary>
        /// Gets the number of quad points in a highlight annotation.
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "pdf_oxide_highlight_annotation_get_quad_points_count", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int pdf_oxide_highlight_annotation_get_quad_points_count(
            NativeHandle annotations,
            int index,
            out int errorCode);

        /// <summary>
        /// Gets the icon name of a text annotation.
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "pdf_oxide_text_annotation_get_icon_name", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_oxide_text_annotation_get_icon_name(
            NativeHandle annotations,
            int index,
            out int errorCode);
    }
}
