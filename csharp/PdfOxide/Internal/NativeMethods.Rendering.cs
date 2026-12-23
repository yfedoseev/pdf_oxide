using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace PdfOxide.Internal
{
    // Page rendering and rendered-image handles.
    internal static partial class NativeMethods
    {
        /// <summary>
        /// Full-option render — mirrors Rust `RenderOptions` surface.
        /// Takes raw <see cref="IntPtr"/> to match the existing
        /// <c>pdf_render_page</c> basic overload's handle convention.
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "pdf_render_page_with_options", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr PdfRenderPageWithOptions(
            IntPtr docHandle,
            int pageIndex,
            int dpi,
            int format,
            float bgR,
            float bgG,
            float bgB,
            float bgA,
            int transparentBackground,
            int renderAnnotations,
            int jpegQuality,
            out int errorCode);

        /// <summary>
        /// Frees a renderer handle.
        /// </summary>
        /// <param name="handle">The renderer handle to free.</param>
        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial void pdf_renderer_free(IntPtr handle);

        // Rendering
        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_render_page(IntPtr doc, int pageIndex, int format, out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_render_page_zoom(IntPtr doc, int pageIndex, float zoom, int format, out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_render_page_fit(IntPtr doc, int pageIndex, int fitWidth, int fitHeight, int format, out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_render_page_thumbnail(IntPtr doc, int pageIndex, int size, int format, out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_render_page_raw(IntPtr doc, int pageIndex, int dpi, out int outWidth, out int outHeight, out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int pdf_get_rendered_image_width(IntPtr img, out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int pdf_get_rendered_image_height(IntPtr img, out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_get_rendered_image_data(IntPtr img, out int dataLen, out int errorCode);

        [LibraryImport(LibName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_get_rendered_image_data_borrowed(IntPtr img, out nuint dataLen, out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Custom, StringMarshallingCustomType = typeof(CStringMarshaller))]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int pdf_save_rendered_image(IntPtr img, string filePath, out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial void pdf_rendered_image_free(IntPtr handle);

        // --- Rendering functions used by PageRenderingManager ---

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int pdf_estimate_render_time(NativeHandle handle, int pageIndex, out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial NativeHandle pdf_create_renderer(int dpi, int format, int quality, [MarshalAs(UnmanagedType.I1)] bool antiAlias, out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial NativeHandle pdf_render_page(NativeHandle handle, int pageIndex, int format, out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial NativeHandle pdf_render_page_region(NativeHandle handle, int pageIndex, float x, float y, float w, float h, int format, out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial NativeHandle pdf_render_page_fit(NativeHandle handle, int pageIndex, int w, int h, int format, out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial NativeHandle pdf_render_page_zoom(NativeHandle handle, int pageIndex, float zoom, int format, out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial NativeHandle pdf_render_page_thumbnail(NativeHandle handle, int pageIndex, int size, int format, out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int pdf_get_rendered_image_width(NativeHandle img, out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int pdf_get_rendered_image_height(NativeHandle img, out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_get_rendered_image_data(NativeHandle img, out int dataLen, out int errorCode);

        [LibraryImport(LibName, EntryPoint = "pdf_render_page_with_options_ex", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static unsafe partial IntPtr pdf_render_page_with_options_ex(
            IntPtr doc,
            int pageIndex,
            int dpi,
            int format,
            float bgR,
            float bgG,
            float bgB,
            float bgA,
            int transparentBackground,
            int renderAnnotations,
            int jpegQuality,
            byte** excludedLayers,
            nuint excludedLayersCount,
            out int errorCode);
    }
}
