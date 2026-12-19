using PdfOxide.Exceptions;
using PdfOxide.Internal;
using Xunit;

namespace PdfOxide.Tests
{
    /// <summary>
    /// A byte length the library returns that a managed array cannot hold is
    /// refused, never truncated to a shorter array.
    /// </summary>
    public class NativeLengthsAreNeverNarrowedTests
    {
        [Fact]
        public void ALengthAManagedArrayHoldsIsKept()
        {
            Assert.Equal(1 << 20, NativeLength.ToInt32((nuint)(1 << 20)));
            Assert.Equal(int.MaxValue, NativeLength.ToInt32((nuint)int.MaxValue));
        }

        [Fact]
        public void ALengthPastAManagedArrayIsRefused()
        {
            Assert.Throws<PdfException>(() => NativeLength.ToInt32((nuint)int.MaxValue + 1));
        }
    }
}
