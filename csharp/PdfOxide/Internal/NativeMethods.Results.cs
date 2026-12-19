using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace PdfOxide.Internal
{
    // Accessors over native result lists (words, lines, chars, tables, fonts, images, paths, form fields, search results, elements).
    internal static partial class NativeMethods
    {
        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int pdf_oxide_word_count(IntPtr words);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_oxide_word_get_text(IntPtr words, int index, out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial void pdf_oxide_word_get_bbox(IntPtr words, int index, out float x, out float y, out float w, out float h, out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial long pdf_oxide_word_get_sequence(IntPtr words, int index, out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial float pdf_oxide_word_get_rotation(IntPtr words, int index, out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial void pdf_oxide_word_list_free(IntPtr handle);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int pdf_oxide_line_count(IntPtr lines);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_oxide_line_get_text(IntPtr lines, int index, out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial void pdf_oxide_line_get_bbox(IntPtr lines, int index, out float x, out float y, out float w, out float h, out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial void pdf_oxide_line_list_free(IntPtr handle);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int pdf_oxide_table_count(IntPtr tables);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int pdf_oxide_table_get_row_count(IntPtr tables, int index, out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int pdf_oxide_table_get_col_count(IntPtr tables, int index, out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_oxide_table_get_cell_text(IntPtr tables, int tableIndex, int row, int col, out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial void pdf_oxide_table_list_free(IntPtr handle);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int pdf_oxide_form_field_count(IntPtr fields);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_oxide_form_field_get_name(IntPtr fields, int index, out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_oxide_form_field_get_type(IntPtr fields, int index, out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_oxide_form_field_get_value(IntPtr fields, int index, out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial void pdf_oxide_form_field_list_free(IntPtr handle);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int pdf_oxide_search_result_count(IntPtr results);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_oxide_search_result_get_text(IntPtr results, int index, out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int pdf_oxide_search_result_get_page(IntPtr results, int index, out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial void pdf_oxide_search_result_get_bbox(IntPtr results, int index, out float x, out float y, out float width, out float height, out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int pdf_oxide_search_result_get_span_box_count(IntPtr results, int index, out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial void pdf_oxide_search_result_get_span_box(IntPtr results, int index, int boxIndex, out float x, out float y, out float width, out float height, out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        [return: MarshalAs(UnmanagedType.I1)]
        public static partial bool pdf_oxide_search_result_get_bbox_from_glyphs(IntPtr results, int index, out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial void pdf_oxide_search_result_free(IntPtr handle);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int pdf_oxide_path_count(IntPtr paths);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial void pdf_oxide_path_get_bbox(IntPtr paths, int index, out float x, out float y, out float w, out float h, out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial void pdf_oxide_path_get_rendered_bbox(IntPtr paths, int index, out float x, out float y, out float w, out float h, out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial float pdf_oxide_path_get_stroke_width(IntPtr paths, int index, out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial void pdf_oxide_path_list_free(IntPtr handle);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int pdf_oxide_char_count(IntPtr chars);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial uint pdf_oxide_char_get_char(IntPtr chars, int index, out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial void pdf_oxide_char_get_bbox(IntPtr chars, int index, out float x, out float y, out float w, out float h, out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial void pdf_oxide_char_list_free(IntPtr handle);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int pdf_oxide_font_count(IntPtr fonts);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_oxide_font_get_name(IntPtr fonts, int index, out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial void pdf_oxide_font_list_free(IntPtr handle);

        /// <summary>
        /// Gets the number of images in an image list.
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "pdf_oxide_image_count", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int pdf_oxide_image_count(NativeHandle images);

        /// <summary>
        /// Gets the width of an image.
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "pdf_oxide_image_get_width", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int pdf_oxide_image_get_width(
            NativeHandle images,
            int index,
            out int errorCode);

        /// <summary>
        /// Gets the height of an image.
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "pdf_oxide_image_get_height", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int pdf_oxide_image_get_height(
            NativeHandle images,
            int index,
            out int errorCode);

        /// <summary>
        /// Gets the format string of an image.
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "pdf_oxide_image_get_format", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_oxide_image_get_format(
            NativeHandle images,
            int index,
            out int errorCode);

        /// <summary>
        /// Gets the color space string of an image.
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "pdf_oxide_image_get_colorspace", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_oxide_image_get_colorspace(
            NativeHandle images,
            int index,
            out int errorCode);

        /// <summary>
        /// Gets the bits per component of an image.
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "pdf_oxide_image_get_bits_per_component", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int pdf_oxide_image_get_bits_per_component(
            NativeHandle images,
            int index,
            out int errorCode);

        /// <summary>
        /// Gets the raw data of an image. Returns a pointer to the data buffer.
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "pdf_oxide_image_get_data", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_oxide_image_get_data(
            NativeHandle images,
            int index,
            out int dataLen,
            out int errorCode);

        /// <summary>
        /// Frees an image list handle.
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "pdf_oxide_image_list_free", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial void pdf_oxide_image_list_free(IntPtr handle);

        /// <summary>
        /// Gets the type/subtype of a font.
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "pdf_oxide_font_get_type", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_oxide_font_get_type(
            NativeHandle fonts,
            int index,
            out int errorCode);

        /// <summary>
        /// Gets the encoding of a font.
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "pdf_oxide_font_get_encoding", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_oxide_font_get_encoding(
            NativeHandle fonts,
            int index,
            out int errorCode);

        /// <summary>
        /// Checks if a font is embedded. Returns 1 if embedded, 0 if not.
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "pdf_oxide_font_is_embedded", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int pdf_oxide_font_is_embedded(
            NativeHandle fonts,
            int index,
            out int errorCode);

        /// <summary>
        /// Checks if a font is a subset. Returns 1 if subset, 0 if not.
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "pdf_oxide_font_is_subset", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int pdf_oxide_font_is_subset(
            NativeHandle fonts,
            int index,
            out int errorCode);

        /// <summary>
        /// Gets the size of a font (returns 0.0 - size is context-dependent).
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "pdf_oxide_font_get_size", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial float pdf_oxide_font_get_size(
            NativeHandle fonts,
            int index,
            out int errorCode);

        /// <summary>
        /// Gets the font name of a word.
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "pdf_oxide_word_get_font_name", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_oxide_word_get_font_name(
            NativeHandle words,
            int index,
            out int errorCode);

        /// <summary>
        /// Gets the font size of a word.
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "pdf_oxide_word_get_font_size", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial float pdf_oxide_word_get_font_size(
            NativeHandle words,
            int index,
            out int errorCode);

        /// <summary>
        /// Checks if a word is bold.
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "pdf_oxide_word_is_bold", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        [return: MarshalAs(UnmanagedType.I1)]
        public static partial bool pdf_oxide_word_is_bold(
            NativeHandle words,
            int index,
            out int errorCode);

        /// <summary>
        /// Gets the word count within a text line.
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "pdf_oxide_line_get_word_count", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int pdf_oxide_line_get_word_count(
            NativeHandle lines,
            int index,
            out int errorCode);

        /// <summary>
        /// Gets the font name of a character.
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "pdf_oxide_char_get_font_name", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_oxide_char_get_font_name(
            IntPtr chars,
            int index,
            out int errorCode);

        /// <summary>
        /// Gets the font size of a character.
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "pdf_oxide_char_get_font_size", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial float pdf_oxide_char_get_font_size(
            IntPtr chars,
            int index,
            out int errorCode);

        /// <summary>
        /// Whether a character was inserted by the library (the space at a TJ word
        /// gap) rather than shown by the content stream.
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "pdf_oxide_char_get_synthetic", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        [return: MarshalAs(UnmanagedType.I1)]
        public static partial bool pdf_oxide_char_get_synthetic(
            IntPtr chars,
            int index,
            out int errorCode);

        /// <summary>
        /// Gets the number of elements in an element list.
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "pdf_oxide_element_count", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int pdf_oxide_element_count(NativeHandle elements);

        /// <summary>
        /// Gets the type string of an element (e.g. "text").
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "pdf_oxide_element_get_type", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_oxide_element_get_type(
            NativeHandle elements,
            int index,
            out int errorCode);

        /// <summary>
        /// Gets the text content of an element.
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "pdf_oxide_element_get_text", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_oxide_element_get_text(
            NativeHandle elements,
            int index,
            out int errorCode);

        /// <summary>
        /// Gets the §9.10.2 mapping-provenance label of an element
        /// ("to_unicode"/"encoding"/"predefined_cmap"/"embedded_cmap"/
        /// "actual_text"/"fallback"), or null when unknown.
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "pdf_oxide_element_get_provenance", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_oxide_element_get_provenance(
            NativeHandle elements,
            int index,
            out int errorCode);

        /// <summary>
        /// Gets the bounding rectangle of an element.
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "pdf_oxide_element_get_rect", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial void pdf_oxide_element_get_rect(
            NativeHandle elements,
            int index,
            out float x,
            out float y,
            out float width,
            out float height,
            out int errorCode);

        /// <summary>
        /// Gets the page-space extents of an element: the rectangle from
        /// <c>pdf_oxide_element_get_rect</c> with any text-matrix rotation resolved
        /// into an axis-aligned page-space hull. Identical to
        /// <c>pdf_oxide_element_get_rect</c> for upright runs.
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "pdf_oxide_element_get_page_rect", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial void pdf_oxide_element_get_page_rect(
            NativeHandle elements,
            int index,
            out float x,
            out float y,
            out float width,
            out float height,
            out int errorCode);

        /// <summary>
        /// Frees an element list handle.
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "pdf_oxide_elements_free", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial void pdf_oxide_elements_free(IntPtr handle);

        /// <summary>
        /// Gets the number of operations in a path.
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "pdf_oxide_path_get_operation_count", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int pdf_oxide_path_get_operation_count(
            NativeHandle paths,
            int index,
            out int errorCode);

        /// <summary>
        /// Checks if a path has a fill color.
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "pdf_oxide_path_has_fill", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        [return: MarshalAs(UnmanagedType.I1)]
        public static partial bool pdf_oxide_path_has_fill(
            NativeHandle paths,
            int index,
            out int errorCode);

        /// <summary>
        /// Checks if a path has a stroke color.
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "pdf_oxide_path_has_stroke", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        [return: MarshalAs(UnmanagedType.I1)]
        public static partial bool pdf_oxide_path_has_stroke(
            NativeHandle paths,
            int index,
            out int errorCode);

        /// <summary>
        /// Checks if a form field is read-only.
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "pdf_oxide_form_field_is_readonly", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        [return: MarshalAs(UnmanagedType.I1)]
        public static partial bool pdf_oxide_form_field_is_readonly(
            NativeHandle fields,
            int index,
            out int errorCode);

        /// <summary>
        /// Checks if a form field is required.
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "pdf_oxide_form_field_is_required", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        [return: MarshalAs(UnmanagedType.I1)]
        public static partial bool pdf_oxide_form_field_is_required(
            NativeHandle fields,
            int index,
            out int errorCode);

        /// <summary>
        /// Gets the URI from a link annotation.
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "pdf_oxide_link_annotation_get_uri", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_oxide_link_annotation_get_uri(
            NativeHandle annotations,
            int index,
            out int errorCode);

        /// <summary>
        /// Checks if a table has a header row.
        /// </summary>
        // All other table API P/Invokes take `IntPtr tables` (see
        // `pdf_oxide_table_count`, `pdf_oxide_table_get_row_count`, etc.)
        // because the caller owns the raw handle returned by
        // `pdf_document_extract_tables`. Keeping a second `NativeHandle`
        // overload would be dead code.
        [LibraryImport(LibName, EntryPoint = "pdf_oxide_table_has_header")]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        [return: MarshalAs(UnmanagedType.I1)]
        public static partial bool pdf_oxide_table_has_header(
            IntPtr tables,
            int index,
            out int errorCode);

        [LibraryImport(LibName, EntryPoint = "pdf_oxide_image_count", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int pdf_oxide_image_count_ptr(IntPtr images);

        [LibraryImport(LibName, EntryPoint = "pdf_oxide_image_get_width", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int pdf_oxide_image_get_width_ptr(IntPtr images, int index, out int errorCode);

        [LibraryImport(LibName, EntryPoint = "pdf_oxide_image_get_height", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int pdf_oxide_image_get_height_ptr(IntPtr images, int index, out int errorCode);

        [LibraryImport(LibName, EntryPoint = "pdf_oxide_image_get_bits_per_component", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int pdf_oxide_image_get_bits_per_component_ptr(IntPtr images, int index, out int errorCode);

        [LibraryImport(LibName, EntryPoint = "pdf_oxide_image_get_format", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_oxide_image_get_format_ptr(IntPtr images, int index, out int errorCode);

        [LibraryImport(LibName, EntryPoint = "pdf_oxide_image_get_colorspace", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_oxide_image_get_colorspace_ptr(IntPtr images, int index, out int errorCode);

        /// <summary>
        /// The image's bytes borrowed from the list: valid until the list is
        /// freed, not the caller's to free.
        /// </summary>
        [LibraryImport(LibName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_oxide_image_get_data_borrowed(IntPtr images, int index, out nuint dataLen, out int errorCode);

        /// <summary>
        /// Where the image is drawn, in PDF user space. Returns true and writes
        /// the box when the image has a placement; false with errorCode 0 when
        /// it has none.
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "pdf_oxide_image_get_bbox", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        [return: MarshalAs(UnmanagedType.I1)]
        public static partial bool pdf_oxide_image_get_bbox_ptr(IntPtr images, int index, out float x, out float y, out float width, out float height, out int errorCode);

        /// <summary>The image's rotation on the page in degrees (0 = upright).</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_oxide_image_get_rotation", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int pdf_oxide_image_get_rotation_ptr(IntPtr images, int index, out int errorCode);

        /// <summary>The transformation matrix [a b c d e f] in force when the image was painted; <paramref name="matrix"/> must hold six floats.</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_oxide_image_get_matrix", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial void pdf_oxide_image_get_matrix_ptr(IntPtr images, int index, [Out] float[] matrix, out int errorCode);

        [LibraryImport(LibName, EntryPoint = "pdf_oxide_image_list_free", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial void pdf_oxide_image_list_free_ptr(IntPtr handle);

        /// <summary>The images a page paints, read without decoding any of them.</summary>
        [LibraryImport(LibName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_document_get_image_handles(IntPtr handle, int pageIndex, out int errorCode);

        [LibraryImport(LibName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int pdf_oxide_image_handle_count(IntPtr list);

        [LibraryImport(LibName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int pdf_oxide_image_handle_get_width(IntPtr list, int index, out int errorCode);

        [LibraryImport(LibName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int pdf_oxide_image_handle_get_height(IntPtr list, int index, out int errorCode);

        [LibraryImport(LibName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_oxide_image_handle_get_colorspace(IntPtr list, int index, out int errorCode);

        [LibraryImport(LibName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int pdf_oxide_image_handle_get_bits_per_component(IntPtr list, int index, out int errorCode);

        [LibraryImport(LibName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        [return: MarshalAs(UnmanagedType.I1)]
        public static partial bool pdf_oxide_image_handle_get_bbox(IntPtr list, int index, out float x, out float y, out float width, out float height, out int errorCode);

        [LibraryImport(LibName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int pdf_oxide_image_handle_get_rotation(IntPtr list, int index, out int errorCode);

        [LibraryImport(LibName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial void pdf_oxide_image_handle_get_matrix(IntPtr list, int index, [Out] float[] matrix, out int errorCode);

        [LibraryImport(LibName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        [return: MarshalAs(UnmanagedType.I1)]
        public static partial bool pdf_oxide_image_handle_is_inline(IntPtr list, int index, out int errorCode);

        [LibraryImport(LibName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial void pdf_oxide_image_handle_list_free(IntPtr list);
    }
}
