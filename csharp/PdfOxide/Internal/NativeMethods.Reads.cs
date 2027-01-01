using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace PdfOxide.Internal
{
    // The document and page reads as JSON, the conversions with options, and
    // characters and spans in a reading order.
    internal static partial class NativeMethods
    {
        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Custom, StringMarshallingCustomType = typeof(CStringMarshaller))]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_document_read_json(IntPtr handle, string name, int pageIndex, string? arg, out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Custom, StringMarshallingCustomType = typeof(CStringMarshaller))]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_document_to_markdown_with_options(IntPtr handle, int pageIndex, string optionsJson, out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Custom, StringMarshallingCustomType = typeof(CStringMarshaller))]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_document_to_html_with_options(IntPtr handle, int pageIndex, string optionsJson, out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Custom, StringMarshallingCustomType = typeof(CStringMarshaller))]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_document_to_plain_text_with_options(IntPtr handle, int pageIndex, string optionsJson, out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Custom, StringMarshallingCustomType = typeof(CStringMarshaller))]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_document_to_markdown_all_with_options(IntPtr handle, string optionsJson, out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Custom, StringMarshallingCustomType = typeof(CStringMarshaller))]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_document_to_html_all_with_options(IntPtr handle, string optionsJson, out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Custom, StringMarshallingCustomType = typeof(CStringMarshaller))]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_document_to_plain_text_all_with_options(IntPtr handle, string optionsJson, out int errorCode);

        [LibraryImport(LibName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_document_extract_chars_with_options(IntPtr handle, int pageIndex, int readingOrder, [MarshalAs(UnmanagedType.I1)] bool useToUnicode, out int errorCode);

        [LibraryImport(LibName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_page_get_elements_with_reading_order(IntPtr handle, int pageIndex, int readingOrder, out int errorCode);



        [LibraryImport(LibName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial float pdf_oxide_char_get_ascent(IntPtr chars, int index, out int errorCode);

        [LibraryImport(LibName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial float pdf_oxide_char_get_descent(IntPtr chars, int index, out int errorCode);

        [LibraryImport(LibName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial float pdf_oxide_char_get_rendered_advance(IntPtr chars, int index, out int errorCode);

        [LibraryImport(LibName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        [return: MarshalAs(UnmanagedType.I1)]
        public static partial bool pdf_oxide_char_get_matrix(IntPtr chars, int index, [Out] float[] matrix, out int errorCode);

        [LibraryImport(LibName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial ulong pdf_oxide_char_get_sequence(IntPtr chars, int index, out int errorCode);

        [LibraryImport(LibName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        [return: MarshalAs(UnmanagedType.I1)]
        public static partial bool pdf_oxide_char_get_font_ascent(IntPtr chars, int index, out float value, out int errorCode);

        [LibraryImport(LibName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        [return: MarshalAs(UnmanagedType.I1)]
        public static partial bool pdf_oxide_char_get_font_descent(IntPtr chars, int index, out float value, out int errorCode);

        [LibraryImport(LibName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        [return: MarshalAs(UnmanagedType.I1)]
        public static partial bool pdf_oxide_char_get_color(IntPtr chars, int index, [Out] float[] rgb, out int errorCode);

        [LibraryImport(LibName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        [return: MarshalAs(UnmanagedType.I1)]
        public static partial bool pdf_oxide_char_get_stroke_color(IntPtr chars, int index, [Out] float[] rgb, out int errorCode);

        [LibraryImport(LibName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial byte pdf_oxide_char_get_render_mode(IntPtr chars, int index, out int errorCode);
    }
}
