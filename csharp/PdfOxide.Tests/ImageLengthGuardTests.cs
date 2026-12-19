using System;
using PdfOxide.Core;
using PdfOxide.Exceptions;
using Xunit;

namespace PdfOxide.Tests
{
    /// <summary>
    /// An image whose bytes a managed array cannot hold (Array.MaxLength, just
    /// under 2 GiB) is refused with the library's invalid-argument error before
    /// any array is allocated, not left to fail with OutOfMemoryException.
    /// </summary>
    public class ImageLengthGuardTests
    {
        [Fact]
        public void test_ALengthPastArrayMaxLength_IsRefusedWithTheLibrarysError()
        {
            foreach (nuint len in new[] { (nuint)Array.MaxLength + 1, (nuint)int.MaxValue, (nuint)0x7FFFFFC8u })
            {
                Assert.Throws<InvalidParameter>(() => PdfDocument.RefuseOversizedImage(len, "test"));
            }
        }

        [Fact]
        public void test_ALengthAManagedArrayHolds_IsAccepted()
        {
            PdfDocument.RefuseOversizedImage(0, "test");
            PdfDocument.RefuseOversizedImage((nuint)Array.MaxLength, "test");
        }
    }
}
