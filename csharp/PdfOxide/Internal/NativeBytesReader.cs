using System;

namespace PdfOxide.Internal
{
    /// <summary>
    /// Reads a buffer the library owns, passed as a span that is valid only for the
    /// call: whatever the reader keeps, it copies.
    /// </summary>
    internal delegate T NativeBytesReader<T>(ReadOnlySpan<byte> bytes);
}
