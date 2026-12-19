using PdfOxide.Exceptions;

namespace PdfOxide.Internal
{
    /// <summary>
    /// Maps native error codes to .NET exceptions.
    /// </summary>
    internal static class ExceptionMapper
    {
        /// <summary>
        /// Creates an exception from a non-zero error code. Code 0 is success and is invalid input.
        /// </summary>
        /// <param name="errorCode">The error code from the Rust FFI layer. Must not be 0.</param>
        /// <returns>An appropriate <see cref="PdfOxide.Exceptions.PdfException"/> subclass.</returns>
        /// <exception cref="System.ArgumentOutOfRangeException">Thrown when <paramref name="errorCode"/> is 0.</exception>
        public static PdfOxide.Exceptions.PdfException CreateException(int errorCode)
            => CreateException(errorCode, LastReason());

        /// <summary>
        /// Creates an exception from a non-zero error code and an explicit reason (null for none),
        /// without consulting the native library's last-error slot.
        /// </summary>
        /// <param name="errorCode">The error code from the Rust FFI layer. Must not be 0.</param>
        /// <param name="reason">The core's explanation of the failure, or null.</param>
        /// <returns>An appropriate <see cref="PdfOxide.Exceptions.PdfException"/> subclass.</returns>
        public static PdfOxide.Exceptions.PdfException CreateException(int errorCode, string? reason)
        {
            if (errorCode == 0)
            {
                throw new System.ArgumentOutOfRangeException(nameof(errorCode), "Cannot create an exception from success code 0.");
            }
            // Codes must match the error codes in src/ffi.rs exactly. An earlier
            // version of this table was offset by one, so code 8 (unsupported)
            // surfaced as a signature error.
            return errorCode switch
            {
                1 => new InvalidParameter(Explain("Invalid argument: one or more arguments were invalid", reason)),
                2 => new IoException(Explain("I/O error: file not found, permission denied, or read/write failed", reason)),
                3 => new ParseException(Explain("Parse error: invalid PDF structure or content stream", reason)),
                4 => new ParseException(Explain("Extraction failed: page content could not be extracted", reason)),
                5 => new InternalError(Explain("Internal error: unexpected failure in the core library", reason)),
                6 => new InvalidParameter(Explain("Invalid page index: page out of range for this document", reason)),
                7 => new SearchException(Explain("Search error: search operation failed", reason)),
                8 => new UnsupportedFeatureException(Explain("Unsupported feature: this build was compiled without support for the requested operation", reason)),
                _ => new UnknownError(Explain($"Unknown error (code: {errorCode})", reason))
            };
        }

        /// <summary>
        /// The core's explanation of the failure just reported on this thread, or null.
        /// Must be read before any other native call on the thread.
        /// </summary>
        private static string? LastReason()
        {
            var ptr = NativeMethods.LastErrorMessage();
            if (ptr == System.IntPtr.Zero)
            {
                return null;
            }
            var text = StringMarshaler.PtrToStringAndFree(ptr);
            return text.Length == 0 ? null : text;
        }

        private static string Explain(string generic, string? reason)
            => reason is null ? generic : generic + ": " + reason;

        /// <summary>
        /// Completes a native call that returns an owned UTF-8 string: throws the mapped
        /// exception when <paramref name="errorCode"/> reports a failure, otherwise returns
        /// the string. The native string is freed either way.
        /// </summary>
        /// <param name="ptr">The string the native call returned (may be null).</param>
        /// <param name="errorCode">The error code the native call reported.</param>
        /// <param name="operation">The calling API member, recorded on the exception.</param>
        /// <returns>The managed string, or empty when the pointer is null.</returns>
        public static string TakeString(
            System.IntPtr ptr,
            int errorCode,
            [System.Runtime.CompilerServices.CallerMemberName] string operation = "")
        {
            if (!IsSuccess(errorCode))
            {
                // The reason is read before freeing: it must be the next native call.
                var exception = CreateException(errorCode);
                if (ptr != System.IntPtr.Zero)
                {
                    NativeMethods.FreeString(ptr);
                }
                if (operation.Length > 0)
                {
                    exception.WithContext(operation);
                }
                throw exception;
            }
            return StringMarshaler.PtrToStringAndFree(ptr);
        }

        /// <summary>
        /// Checks if an error code represents success.
        /// </summary>
        /// <param name="errorCode">The error code.</param>
        /// <returns>True if the error code indicates success (0), false otherwise.</returns>
        public static bool IsSuccess(int errorCode) => errorCode == 0;

        /// <summary>
        /// Throws an exception if the error code indicates an error.
        /// </summary>
        /// <param name="errorCode">The error code to check.</param>
        /// <exception cref="PdfOxide.Exceptions.PdfException">Thrown if the error code indicates an error.</exception>
        public static void ThrowIfError(
            int errorCode,
            [System.Runtime.CompilerServices.CallerMemberName] string operation = "")
        {
            if (!IsSuccess(errorCode))
            {
                var exception = CreateException(errorCode);
                if (operation.Length > 0)
                {
                    exception.WithContext(operation);
                }
                throw exception;
            }
        }
    }
}
