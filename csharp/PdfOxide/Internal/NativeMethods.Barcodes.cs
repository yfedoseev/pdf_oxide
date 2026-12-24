using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace PdfOxide.Internal
{
    // Barcode generation and detection.
    internal static partial class NativeMethods
    {
        /// <summary>
        /// Gets decoded barcode data.
        /// </summary>
        /// <param name="barcodeHandle">The barcode handle.</param>
        /// <param name="errorCode">Output parameter for error code.</param>
        /// <returns>UTF-8 null-terminated string pointer. Must be freed with FreeString().</returns>
        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_barcode_get_data(
            NativeHandle barcodeHandle,
            out int errorCode);

        /// <summary>
        /// Generates a QR code.
        /// </summary>
        /// <param name="data">Data to encode.</param>
        /// <param name="errorCorrection">Error correction level (0=Low, 1=Medium, 2=Quartile, 3=High).</param>
        /// <param name="size">Image size in pixels.</param>
        /// <param name="errorCode">Output parameter for error code.</param>
        /// <returns>Barcode image handle, or null on error.</returns>
        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Custom, StringMarshallingCustomType = typeof(CStringMarshaller))]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial NativeHandle pdf_generate_qr_code(
            string data,
            int errorCorrection,
            int size,
            out int errorCode);

        /// <summary>
        /// Frees a barcode handle.
        /// </summary>
        /// <param name="handle">The barcode handle to free.</param>
        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial void pdf_barcode_free(IntPtr handle);

        // Clean P/Invoke set for the public Core/Barcode.cs wrapper. Uses
        // IntPtr handles (no SafeHandle) and EntryPoint overrides so these
        // coexist with the existing barcode entries above that have
        // divergent legacy signatures.
        [LibraryImport(LibName, EntryPoint = "pdf_generate_barcode", StringMarshalling = StringMarshalling.Custom, StringMarshallingCustomType = typeof(CStringMarshaller))]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr PdfGenerateBarcode(string data, int format, int sizePx, out int errorCode);

        [LibraryImport(LibName, EntryPoint = "pdf_barcode_get_format", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int PdfBarcodeGetFormat(IntPtr handle, out int errorCode);

        [LibraryImport(LibName, EntryPoint = "pdf_barcode_get_data", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr PdfBarcodeGetData(IntPtr handle, out int errorCode);

        [LibraryImport(LibName, EntryPoint = "pdf_barcode_get_confidence", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial float PdfBarcodeGetConfidence(IntPtr handle, out int errorCode);

        [LibraryImport(LibName, EntryPoint = "pdf_barcode_get_image_png", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr PdfBarcodeGetImagePng(IntPtr handle, int sizePx, out int outLen, out int errorCode);

        [LibraryImport(LibName, EntryPoint = "pdf_barcode_get_svg", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr PdfBarcodeGetSvg(IntPtr handle, int sizePx, out int errorCode);

        [LibraryImport(LibName, EntryPoint = "pdf_generate_qr_code", StringMarshalling = StringMarshalling.Custom, StringMarshallingCustomType = typeof(CStringMarshaller))]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr PdfGenerateQrCode(string data, int errorCorrection, int sizePx, out int errorCode);

        [LibraryImport(LibName, EntryPoint = "pdf_barcode_free", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial void PdfBarcodeFree(IntPtr handle);

        // Barcodes (already in existing NativeMethods for BarcodeManager)

        // --- Barcode functions used by BarcodesManager ---

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Custom, StringMarshallingCustomType = typeof(CStringMarshaller))]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial NativeHandle pdf_generate_barcode(
            string data,
            int format,
            int size,
            out int errorCode);

        /// <summary>
        /// Gets the PNG image data from a barcode handle. The returned pointer is a buffer
        /// of length <paramref name="outLen"/> bytes and must be freed with <see cref="FreeBytes"/>.
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "pdf_barcode_get_image_png", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_barcode_get_image_png(
            NativeHandle barcodeHandle,
            int sizePx,
            out int outLen,
            out int errorCode);

        /// <summary>
        /// Gets the SVG representation of a barcode.
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "pdf_barcode_get_svg", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_barcode_get_svg(
            NativeHandle barcodeHandle,
            int sizePx,
            out int errorCode);
    }
}
