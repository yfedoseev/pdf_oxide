using System;
using System.Runtime.InteropServices;
using System.Runtime.InteropServices.Marshalling;
using System.Text;

namespace PdfOxide.Internal
{
    /// <summary>
    /// Utility for marshaling strings between C# and Rust.
    /// </summary>
    internal static class StringMarshaler
    {
        /// <summary>
        /// Converts a native UTF-8 pointer to a managed string.
        /// </summary>
        /// <param name="ptr">Pointer to UTF-8 null-terminated string.</param>
        /// <returns>The managed string, or empty string if pointer is null.</returns>
        public static string PtrToString(IntPtr ptr)
        {
            if (ptr == IntPtr.Zero)
                return string.Empty;

            return Marshal.PtrToStringUTF8(ptr) ?? string.Empty;
        }

        /// <summary>
        /// Converts a native UTF-8 pointer to a managed string and frees the memory.
        /// </summary>
        /// <param name="ptr">Pointer to UTF-8 null-terminated string.</param>
        /// <returns>The managed string, or empty string if pointer is null.</returns>
        public static string PtrToStringAndFree(IntPtr ptr)
        {
            try
            {
                return PtrToString(ptr);
            }
            finally
            {
                if (ptr != IntPtr.Zero)
                {
                    NativeMethods.FreeString(ptr);
                }
            }
        }

        /// <summary>
        /// Refuses a string with a NUL inside: the native library reads a
        /// string up to its first NUL, so it would be cut there.
        /// </summary>
        /// <exception cref="ArgumentException">The string contains a NUL.</exception>
        public static void ThrowIfContainsNul(string? value)
        {
            if (value != null && value.Contains('\0'))
                throw new ArgumentException("A string argument must not contain a NUL character.");
        }

        /// <summary>The NUL-terminated UTF-8 bytes of a string; null is the empty string.</summary>
        public static byte[] ToCString(string? value)
        {
            ThrowIfContainsNul(value);
            return Encoding.UTF8.GetBytes(value + "\0");
        }

        /// <summary>
        /// The same bytes in unmanaged memory, freed by the caller with
        /// <see cref="Marshal.FreeCoTaskMem"/>.
        /// </summary>
        public static IntPtr ToCoTaskMem(string? value)
        {
            ThrowIfContainsNul(value);
            return Marshal.StringToCoTaskMemUTF8(value ?? string.Empty);
        }
    }

    /// <summary>
    /// Passes a string to a native import as UTF-8, as
    /// <see cref="Utf8StringMarshaller"/> does, and refuses one with a NUL
    /// inside. Every import with a string parameter names it.
    /// </summary>
    [CustomMarshaller(typeof(string), MarshalMode.ManagedToUnmanagedIn, typeof(ManagedToUnmanagedIn))]
    internal static unsafe class CStringMarshaller
    {
        public ref struct ManagedToUnmanagedIn
        {
            private Utf8StringMarshaller.ManagedToUnmanagedIn _utf8;

            public static int BufferSize => Utf8StringMarshaller.ManagedToUnmanagedIn.BufferSize;

            public void FromManaged(string? managed, Span<byte> buffer)
            {
                StringMarshaler.ThrowIfContainsNul(managed);
                _utf8.FromManaged(managed, buffer);
            }

            public byte* ToUnmanaged() => _utf8.ToUnmanaged();

            public void Free() => _utf8.Free();
        }
    }
}
