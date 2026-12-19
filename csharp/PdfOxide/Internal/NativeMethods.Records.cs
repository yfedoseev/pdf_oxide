using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Text;

namespace PdfOxide.Internal
{
    // Whole-list records: every item of a word, character, line or table list in
    // one call, its strings borrowed from the list until the list is freed. The
    // layouts are the C ABI's (PdfOxide*Record in pdf_oxide.h).

    /// <summary>A UTF-8 string borrowed from a native list; <c>Ptr</c> is null when absent.</summary>
    [StructLayout(LayoutKind.Sequential)]
    internal unsafe readonly struct PdfOxideStr
    {
        public readonly byte* Ptr;
        public readonly nuint Len;

        /// <summary>The string copied into managed memory; empty when absent.</summary>
        public string ToManaged() =>
            Ptr == null || Len == 0 ? string.Empty : Encoding.UTF8.GetString(Ptr, checked((int)Len));
    }

    [StructLayout(LayoutKind.Sequential)]
    internal readonly struct PdfOxideWordRecord
    {
        public readonly long Sequence;
        public readonly PdfOxideStr Text;
        public readonly PdfOxideStr FontName;
        public readonly float X, Y, Width, Height, FontSize, RotationDegrees;
        public readonly byte IsBold;
    }

    [StructLayout(LayoutKind.Sequential)]
    internal unsafe struct PdfOxideCharRecord
    {
        public ulong Sequence;
        public PdfOxideStr FontName;
        public uint Character;
        public float X, Y, Width, Height, FontSize, Ascent, Descent, RenderedAdvance;
        public fixed float Matrix[6];
        public float FontAscent, FontDescent;
        public byte Synthetic, HasMatrix, HasFontAscent, HasFontDescent;
        public fixed float Color[3];
        public fixed float StrokeColor[3];
        public byte RenderMode, HasStrokeColor;
    }

    [StructLayout(LayoutKind.Sequential)]
    internal readonly struct PdfOxideLineRecord
    {
        public readonly PdfOxideStr Text;
        public readonly float X, Y, Width, Height;
        public readonly int WordCount;
    }

    [StructLayout(LayoutKind.Sequential)]
    internal unsafe readonly struct PdfOxideTableRecord
    {
        public readonly PdfOxideStr* Cells;
        public readonly int RowCount, ColCount;
        public readonly byte HasHeader;
    }

    internal static unsafe partial class NativeMethods
    {
        [LibraryImport(LibName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial PdfOxideWordRecord* pdf_oxide_word_list_records(IntPtr words, out int count, out int errorCode);

        [LibraryImport(LibName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial PdfOxideCharRecord* pdf_oxide_char_list_records(IntPtr chars, out int count, out int errorCode);

        [LibraryImport(LibName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial PdfOxideLineRecord* pdf_oxide_line_list_records(IntPtr lines, out int count, out int errorCode);

        [LibraryImport(LibName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial PdfOxideTableRecord* pdf_oxide_table_list_records(IntPtr tables, out int count, out int errorCode);
    }
}
