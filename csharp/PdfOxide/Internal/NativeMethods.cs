using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace PdfOxide.Internal
{
    /// <summary>
    /// P/Invoke declarations for the native pdf_oxide library.
    /// </summary>
    /// <remarks>
    /// This class declares all the FFI functions exported from the Rust library.
    /// All functions are blittable and use standard calling conventions for maximum compatibility.
    /// </remarks>
    internal static partial class NativeMethods
    {
        private const string LibName = "pdf_oxide";

        // Runs before the first import is bound, so the library the
        // environment names (PDF_OXIDE_LIB_PATH, PDF_OXIDE_LIB_DIR) is the
        // one loaded.
        static NativeMethods() => NativeLibraryLoader.Register();

        // The declarations are split by domain across NativeMethods.*.cs.

        /// <summary>
        /// Frees a UTF-8 string allocated by Rust.
        /// </summary>
        /// <param name="ptr">Pointer to the string to free.</param>
        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial void FreeString(IntPtr ptr);

        /// <summary>
        /// The core's message for the last failure on the calling thread, or null (must be freed with FreeString).
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "pdf_oxide_last_error_message")]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr LastErrorMessage();

        /// <summary>
        /// Frees a byte buffer allocated by Rust via the C system allocator
        /// (malloc).  No length argument needed — malloc tracks the size.
        /// </summary>
        /// <param name="ptr">Pointer to the buffer to free.</param>
        [LibraryImport(LibName, EntryPoint = "free_bytes", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial void FreeBytes(IntPtr ptr);

        /// <summary>Serializes a font list handle to a UTF-8 JSON C string (must be freed with <see cref="FreeString"/>).</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_oxide_fonts_to_json", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr PdfOxideFontsToJson(IntPtr fonts, out int errorCode);

        /// <summary>Serializes an annotation list handle to a UTF-8 JSON C string (must be freed with <see cref="FreeString"/>).</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_oxide_annotations_to_json", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr PdfOxideAnnotationsToJson(IntPtr annotations, out int errorCode);

        /// <summary>Serializes an element list handle to a UTF-8 JSON C string (must be freed with <see cref="FreeString"/>).</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_oxide_elements_to_json", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr PdfOxideElementsToJson(IntPtr elements, out int errorCode);

        /// <summary>Serializes a search results handle to a UTF-8 JSON C string (must be freed with <see cref="FreeString"/>).</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_oxide_search_results_to_json", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr PdfOxideSearchResultsToJson(IntPtr results, out int errorCode);

        /// <summary>
        /// Sets the global log level for the native library.
        /// </summary>
        /// <param name="level">Log level: 0=Off, 1=Error, 2=Warn, 3=Info, 4=Debug, 5=Trace.</param>
        [LibraryImport(LibName, EntryPoint = "pdf_oxide_set_log_level", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial void PdfOxideSetLogLevel(int level);

        /// <summary>
        /// Gets the current log level.
        /// </summary>
        /// <returns>Current log level (0-5).</returns>
        [LibraryImport(LibName, EntryPoint = "pdf_oxide_get_log_level", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int PdfOxideGetLogLevel();

        // === Per-annotation API (pdf_annotation_*) ===

        /// <summary>
        /// Allocates a string in Rust memory.
        /// </summary>
        /// <param name="s">UTF-8 null-terminated string pointer.</param>
        /// <returns>Allocated string pointer (must be freed with FreeString).</returns>
        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Custom, StringMarshallingCustomType = typeof(CStringMarshaller))]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr AllocString(
            string s);

        [LibraryImport(LibName, EntryPoint = "pdf_oxide_set_max_ops_per_stream")]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial long pdf_oxide_set_max_ops_per_stream(long limit);

        [LibraryImport(LibName, EntryPoint = "pdf_oxide_set_preserve_unmapped_glyphs")]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int pdf_oxide_set_preserve_unmapped_glyphs(int preserve);
    }
}
