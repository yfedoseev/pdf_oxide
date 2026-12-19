using System;
using System.Runtime.InteropServices;
using PdfOxide.Exceptions;
using PdfOxide.Internal;

namespace PdfOxide.Core
{
    /// <summary>
    /// The hash algorithm a timestamp's message imprint was computed
    /// with (RFC 3161 <c>MessageImprint.hashAlgorithm</c>). Numeric
    /// values match the FFI contract pinned in
    /// <c>signatures::timestamp::HashAlgorithm</c>.
    /// </summary>
    public enum TimestampHashAlgorithm
    {
        /// <summary>Any algorithm the Rust core couldn't classify.</summary>
        Unknown = 0,
        /// <summary>SHA-1 (legacy).</summary>
        Sha1 = 1,
        /// <summary>SHA-256 (modern default).</summary>
        Sha256 = 2,
        /// <summary>SHA-384.</summary>
        Sha384 = 3,
        /// <summary>SHA-512.</summary>
        Sha512 = 4,
    }

    /// <summary>
    /// An RFC 3161 timestamp — parsed from a DER TimeStampToken (the
    /// CMS-wrapped response from a TSA) or a bare TSTInfo. The
    /// inspection surface (issuer, serial, accuracy, digests) is
    /// implemented; <see cref="Verify"/> checks the TSA's signature and the
    /// token's <c>messageDigest</c>.
    /// </summary>
    public sealed class Timestamp : IDisposable
    {
        private IntPtr _handle;
        private bool _disposed;
        // Calls and Dispose take it, so a dispose never frees a handle a call is
        // still using.
        private readonly object _gate = new();

        private Timestamp(IntPtr handle)
        {
            _handle = handle;
        }

        /// <summary>
        /// Internal factory used by <see cref="TsaClient"/> to hand off
        /// a freshly-allocated FFI handle without re-parsing bytes.
        /// </summary>
        internal static Timestamp FromRawHandle(IntPtr handle) => new(handle);

        /// <summary>
        /// Parse a DER-encoded RFC 3161 TimeStampToken (or bare
        /// TSTInfo) into a Timestamp.
        /// </summary>
        /// <exception cref="ArgumentNullException"><paramref name="data"/> is null.</exception>
        /// <exception cref="ArgumentException"><paramref name="data"/> is empty.</exception>
        /// <exception cref="PdfException">The bytes don't parse as a TimeStampToken or TSTInfo.</exception>
        public static Timestamp Parse(byte[] data)
        {
            ArgumentNullException.ThrowIfNull(data);
            if (data.Length == 0)
                throw new ArgumentException("Timestamp data must not be empty.", nameof(data));

            var pinned = GCHandle.Alloc(data, GCHandleType.Pinned);
            try
            {
                var handle = NativeMethods.pdf_timestamp_parse(
                    pinned.AddrOfPinnedObject(), (UIntPtr)data.Length, out int err);
                if (handle == IntPtr.Zero)
                {
                    ExceptionMapper.ThrowIfError(err);
                    throw new PdfException("pdf_timestamp_parse returned null with no error code");
                }
                return new Timestamp(handle);
            }
            finally
            {
                pinned.Free();
            }
        }

        /// <summary>Generation time from the TSTInfo (<c>genTime</c>).</summary>
        public DateTimeOffset Time
        {
            get
            {
                lock (_gate)
                {
                    ThrowIfDisposed();
                    var epoch = NativeMethods.pdf_timestamp_get_time(_handle, out int err);
                    ExceptionMapper.ThrowIfError(err);
                    return DateTimeOffset.FromUnixTimeSeconds(epoch);
                }
            }
        }

        /// <summary>Serial number as a hex string (no <c>0x</c> prefix).</summary>
        public string Serial => ReadString(NativeMethods.pdf_timestamp_get_serial);

        /// <summary>TSA policy OID in dotted-decimal form.</summary>
        public string PolicyOid => ReadString(NativeMethods.pdf_timestamp_get_policy_oid);

        /// <summary>
        /// Name of the Time-Stamp Authority, as declared in the
        /// TSTInfo <c>tsa</c> GeneralName, or empty string if not
        /// included.
        /// </summary>
        public string TsaName => ReadString(NativeMethods.pdf_timestamp_get_tsa_name);

        /// <summary>Hash algorithm of the message imprint.</summary>
        public TimestampHashAlgorithm HashAlgorithm
        {
            get
            {
                lock (_gate)
                {
                    ThrowIfDisposed();
                    int code = NativeMethods.pdf_timestamp_get_hash_algorithm(_handle, out int err);
                    ExceptionMapper.ThrowIfError(err);
                    return (TimestampHashAlgorithm)code;
                }
            }
        }

        /// <summary>Raw message-imprint hash bytes.</summary>
        public byte[] MessageImprint
        {
            get
            {
                lock (_gate)
                {
                    ThrowIfDisposed();
                    // Native returns a BORROWED pointer into the Timestamp's
                    // own buffer (see src/ffi.rs:3589-3608); do NOT free.
                    var ptr = NativeMethods.pdf_timestamp_get_message_imprint(
                        _handle, out UIntPtr len, out int err);
                    ExceptionMapper.ThrowIfError(err);
                    if (ptr == IntPtr.Zero || len == UIntPtr.Zero) return Array.Empty<byte>();
                    ulong nativeLen = len.ToUInt64();
                    if (nativeLen > int.MaxValue)
                        throw new OverflowException("Message-imprint length exceeds managed array limits.");
                    var bytes = new byte[(int)nativeLen];
                    Marshal.Copy(ptr, bytes, 0, bytes.Length);
                    return bytes;
                }
            }
        }

        /// <summary>
        /// Cryptographically verify the timestamp token: the TSA's signature
        /// (RSA PKCS#1 v1.5, RSA-PSS or ECDSA, as for a document signature)
        /// and the token's <c>messageDigest</c>. Returns <c>false</c> when a
        /// check fails (a tampered token or the wrong key).
        /// </summary>
        /// <exception cref="UnsupportedFeatureException">The token is a bare
        /// TSTInfo with no CMS wrapper, its signed content is not a TSTInfo,
        /// or the signer's algorithm cannot be judged.</exception>
        public bool Verify()
        {
            lock (_gate)
            {
                ThrowIfDisposed();
                var ok = NativeMethods.pdf_timestamp_verify(_handle, out int err);
                ExceptionMapper.ThrowIfError(err);
                return ok;
            }
        }

        /// <summary>Frees the native handle if <see cref="Dispose"/> was never called.</summary>
        ~Timestamp() => Dispose();

        /// <inheritdoc />
        public void Dispose()
        {
            GC.SuppressFinalize(this);
            lock (_gate)
            {
                if (_disposed) return;
                if (_handle != IntPtr.Zero)
                {
                    NativeMethods.pdf_timestamp_free(_handle);
                    _handle = IntPtr.Zero;
                }
                _disposed = true;
            }
        }

        private delegate IntPtr NativeStringAccessor(IntPtr handle, out int errorCode);

        private string ReadString(NativeStringAccessor accessor)
        {
            lock (_gate)
            {
                ThrowIfDisposed();
                var ptr = accessor(_handle, out int err);
                ExceptionMapper.ThrowIfError(err);
                if (ptr == IntPtr.Zero) return string.Empty;
                try { return StringMarshaler.PtrToString(ptr); }
                finally { NativeMethods.FreeString(ptr); }
            }
        }

        private void ThrowIfDisposed()
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
        }
    }
}
