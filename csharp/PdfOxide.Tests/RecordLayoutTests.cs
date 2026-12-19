using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using PdfOxide.Internal;
using Xunit;

namespace PdfOxide.Tests
{
    /// <summary>
    /// The whole-list record structs are declared by hand here; their sizes and
    /// field offsets must be the ones the library writes (asserted on the Rust
    /// side too), or every field after a misplaced one is misread.
    /// </summary>
    public class RecordLayoutTests
    {
        [Fact]
        public void test_RecordStructs_HaveTheLibrarysLayout()
        {
            // The sizes are a 64-bit process's (8-byte pointers); a 32-bit one
            // lays the records out with 4-byte pointers.
            if (IntPtr.Size != 8)
                return;
            Assert.Equal(16, Unsafe.SizeOf<PdfOxideStr>());
            Assert.Equal(72, Unsafe.SizeOf<PdfOxideWordRecord>());
            Assert.Equal(64, (int)Marshal.OffsetOf<PdfOxideWordRecord>(nameof(PdfOxideWordRecord.IsBold)));
            Assert.Equal(128, Unsafe.SizeOf<PdfOxideCharRecord>());
            Assert.Equal(96, (int)Marshal.OffsetOf<PdfOxideCharRecord>(nameof(PdfOxideCharRecord.Color)));
            Assert.Equal(121, (int)Marshal.OffsetOf<PdfOxideCharRecord>(nameof(PdfOxideCharRecord.HasStrokeColor)));
            Assert.Equal(40, Unsafe.SizeOf<PdfOxideLineRecord>());
            Assert.Equal(32, (int)Marshal.OffsetOf<PdfOxideLineRecord>(nameof(PdfOxideLineRecord.WordCount)));
            Assert.Equal(24, Unsafe.SizeOf<PdfOxideTableRecord>());
            Assert.Equal(16, (int)Marshal.OffsetOf<PdfOxideTableRecord>(nameof(PdfOxideTableRecord.HasHeader)));
        }
    }
}
