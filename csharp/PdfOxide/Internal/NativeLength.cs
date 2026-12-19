using System;
using PdfOxide.Exceptions;

namespace PdfOxide.Internal
{
    /// <summary>
    /// A byte length the library returned, as a managed array length. A length
    /// a managed array cannot hold is refused, never truncated: the caller
    /// still frees the native buffer.
    /// </summary>
    internal static class NativeLength
    {
        internal static int ToInt32(nuint length)
        {
            if (length > (nuint)int.MaxValue)
            {
                throw new PdfException(
                    $"A native buffer of {length} bytes is larger than a managed array can hold ({int.MaxValue}).");
            }
            return (int)length;
        }
    }
}
