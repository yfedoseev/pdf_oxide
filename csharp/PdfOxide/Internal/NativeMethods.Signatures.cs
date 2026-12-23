using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace PdfOxide.Internal
{
    // Certificates, signing, signature verification, DSS/LTV and timestamps.
    internal static partial class NativeMethods
    {
        /// <summary>
        /// Gets signer name from signature.
        /// </summary>
        /// <param name="signatureHandle">The signature handle.</param>
        /// <param name="errorCode">Output parameter for error code.</param>
        /// <returns>UTF-8 null-terminated string pointer. Must be freed with FreeString().</returns>
        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_signature_get_signer_name(
            NativeHandle signatureHandle,
            out int errorCode);

        /// <summary>
        /// Gets signing time as Unix timestamp.
        /// </summary>
        /// <param name="signatureHandle">The signature handle.</param>
        /// <param name="errorCode">Output parameter for error code.</param>
        /// <returns>Unix timestamp of signing time.</returns>
        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial long pdf_signature_get_signing_time(
            NativeHandle signatureHandle,
            out int errorCode);

        /// <summary>
        /// Gets certificate from signature.
        /// </summary>
        /// <param name="signatureHandle">The signature handle.</param>
        /// <param name="errorCode">Output parameter for error code.</param>
        /// <returns>Certificate handle, or null on error.</returns>
        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial NativeHandle pdf_signature_get_certificate(
            NativeHandle signatureHandle,
            out int errorCode);

        /// <summary>
        /// Gets certificate subject.
        /// </summary>
        /// <param name="certHandle">The certificate handle.</param>
        /// <param name="errorCode">Output parameter for error code.</param>
        /// <returns>UTF-8 null-terminated string pointer. Must be freed with FreeString().</returns>
        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_certificate_get_subject(
            NativeHandle certHandle,
            out int errorCode);

        /// <summary>
        /// Gets certificate issuer.
        /// </summary>
        /// <param name="certHandle">The certificate handle.</param>
        /// <param name="errorCode">Output parameter for error code.</param>
        /// <returns>UTF-8 null-terminated string pointer. Must be freed with FreeString().</returns>
        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_certificate_get_issuer(
            NativeHandle certHandle,
            out int errorCode);

        /// <summary>
        /// Gets certificate serial number.
        /// </summary>
        /// <param name="certHandle">The certificate handle.</param>
        /// <param name="errorCode">Output parameter for error code.</param>
        /// <returns>UTF-8 null-terminated string pointer. Must be freed with FreeString().</returns>
        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_certificate_get_serial(
            NativeHandle certHandle,
            out int errorCode);

        /// <summary>
        /// Gets certificate validity dates.
        /// </summary>
        /// <param name="certHandle">The certificate handle.</param>
        /// <param name="notBefore">Output parameter for not_before timestamp.</param>
        /// <param name="notAfter">Output parameter for not_after timestamp.</param>
        /// <param name="errorCode">Output parameter for error code.</param>
        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial void pdf_certificate_get_validity(
            NativeHandle certHandle,
            out long notBefore,
            out long notAfter,
            out int errorCode);

        /// <summary>
        /// Checks if certificate is currently valid.
        /// </summary>
        /// <param name="certHandle">The certificate handle.</param>
        /// <param name="errorCode">Output parameter for error code.</param>
        /// <returns>1 if valid, 0 otherwise.</returns>
        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int pdf_certificate_is_valid(
            NativeHandle certHandle,
            out int errorCode);

        /// <summary>
        /// Frees a signature handle.
        /// </summary>
        /// <param name="handle">The signature handle to free.</param>
        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial void pdf_signature_free(IntPtr handle);

        /// <summary>
        /// Frees a certificate handle.
        /// </summary>
        /// <param name="handle">The certificate handle to free.</param>
        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial void pdf_certificate_free(IntPtr handle);

        // pdf_sign_document is defined in Digital Signature API region above - removed duplicate

        // pdf_get_signature_count is defined in Digital Signature API region above - removed duplicate

        // Cache Operations

        // Element Analysis Operations

        // pdf_get_element_count is defined earlier - removed duplicate

        // pdf_get_element_type and pdf_get_element_content are defined earlier - removed duplicates

        // Format Conversion Operations

        // Advanced Metadata Operations

        // Advanced Rendering Operations
        // Compliance Operations

        // Barcode Advanced Operations

        // Digital Signature Advanced Operations

        // pdf_get_signature is defined in Digital Signature API region above - removed duplicate

        // pdf_sign_document extended version is considered a separate overload and renamed

        // Phase 1 Enterprise Signing: Credential Management

        // Phase 1 Enterprise Signing: Certificate Inspection

        /// <summary>Load signing credentials from PEM-encoded certificate and private key strings.</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_certificate_load_from_pem", StringMarshalling = StringMarshalling.Custom, StringMarshallingCustomType = typeof(CStringMarshaller))]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr PdfCertificateLoadFromPem(
            string certPem, string keyPem, out int errorCode);

        /// <summary>
        /// Applies a CMS/PKCS#7 detached signature to raw PDF bytes and returns the signed PDF.
        /// The caller must free the returned buffer with <see cref="FreeBytes"/>.
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "pdf_sign_bytes", StringMarshalling = StringMarshalling.Custom, StringMarshallingCustomType = typeof(CStringMarshaller))]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static unsafe partial byte* PdfSignBytes(
            byte* pdfData, nuint pdfLen,
            IntPtr certificateHandle,
            string? reason, string? location,
            out nuint outLen, out int errorCode);

        /// <summary>
        /// Signs raw PDF bytes into the document's existing, empty signature field
        /// named <paramref name="fieldName"/> and returns the signed PDF.
        /// The caller must free the returned buffer with <see cref="FreeBytes"/>.
        /// </summary>
        [LibraryImport(LibName, EntryPoint = "pdf_sign_bytes_into_field", StringMarshalling = StringMarshalling.Custom, StringMarshallingCustomType = typeof(CStringMarshaller))]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static unsafe partial byte* PdfSignBytesIntoField(
            byte* pdfData, nuint pdfLen,
            IntPtr certificateHandle,
            string fieldName,
            string? reason, string? location,
            out nuint outLen, out int errorCode);

        // --- PAdES LTV ---

        /// <summary>Signs raw PDF bytes at a PAdES baseline level. Free the result with FreeBytes.</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_sign_bytes_pades", StringMarshalling = StringMarshalling.Custom, StringMarshallingCustomType = typeof(CStringMarshaller))]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static unsafe partial byte* PdfSignBytesPades(
            byte* pdf, nuint pdfLen,
            IntPtr certHandle,
            int level,
            string? tsaUrl, string? reason, string? location,
            byte** certs, nuint* certLens, nuint nCerts,
            byte** crls, nuint* crlLens, nuint nCrls,
            byte** ocsps, nuint* ocspLens, nuint nOcsps,
            out nuint outLen, out int errorCode);

        /// <summary>Classifies a signature's PAdES level (B-B/B-T) from its CMS attributes.</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_signature_get_pades_level")]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int pdf_signature_get_pades_level(NativeHandle sig, out int errorCode);

        /// <summary>Reads the document /DSS into an opaque handle (IntPtr.Zero ⇒ no DSS). Free with pdf_dss_free.</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_document_get_dss")]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_document_get_dss(NativeHandle doc, out int errorCode);

        /// <summary>1 if the document carries a /DocTimeStamp (PAdES-B-LTA), 0 if not, -1 on error.</summary>
        [LibraryImport(LibName, EntryPoint = "pdf_document_has_timestamp")]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int pdf_document_has_timestamp(NativeHandle doc, out int errorCode);

        [LibraryImport(LibName, EntryPoint = "pdf_dss_cert_count")]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int pdf_dss_cert_count(IntPtr dss);

        [LibraryImport(LibName, EntryPoint = "pdf_dss_crl_count")]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int pdf_dss_crl_count(IntPtr dss);

        [LibraryImport(LibName, EntryPoint = "pdf_dss_ocsp_count")]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int pdf_dss_ocsp_count(IntPtr dss);

        [LibraryImport(LibName, EntryPoint = "pdf_dss_vri_count")]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int pdf_dss_vri_count(IntPtr dss);

        [LibraryImport(LibName, EntryPoint = "pdf_dss_get_cert")]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static unsafe partial byte* pdf_dss_get_cert(IntPtr dss, int index, out nuint outLen, out int errorCode);

        [LibraryImport(LibName, EntryPoint = "pdf_dss_get_crl")]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static unsafe partial byte* pdf_dss_get_crl(IntPtr dss, int index, out nuint outLen, out int errorCode);

        [LibraryImport(LibName, EntryPoint = "pdf_dss_get_ocsp")]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static unsafe partial byte* pdf_dss_get_ocsp(IntPtr dss, int index, out nuint outLen, out int errorCode);

        [LibraryImport(LibName, EntryPoint = "pdf_dss_free")]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial void pdf_dss_free(IntPtr dss);

        /// <summary>
        /// Gets the issuer name from a certificate handle (standalone certificate inspection).
        /// </summary>
        /// <param name="cert">Certificate handle.</param>
        /// <param name="errorCode">Output parameter for error code.</param>
        /// <returns>UTF-8 null-terminated string pointer. Must be freed with FreeString().</returns>
        [LibraryImport(LibName, EntryPoint = "pdf_certificate_get_issuer", StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_certificate_handle_get_issuer(
            IntPtr cert,
            out int errorCode);

        /// <summary>
        /// Adds a timestamp to a signed PDF document using a TSA (Time Stamp Authority).
        /// Operates on raw PDF byte data and returns timestamped PDF bytes.
        /// </summary>
        /// <param name="pdfData">Pointer to signed PDF data bytes.</param>
        /// <param name="pdfLen">Length of PDF data.</param>
        /// <param name="signatureIndex">Index of the signature to timestamp.</param>
        /// <param name="tsaUrl">URL of the Time Stamp Authority.</param>
        /// <param name="outData">Output pointer to timestamped PDF bytes.</param>
        /// <param name="outLen">Output length of timestamped PDF bytes.</param>
        /// <param name="errorCode">Output parameter for error code.</param>
        /// <returns>True on success, false on error.</returns>
        [LibraryImport(LibName, EntryPoint = "pdf_add_timestamp", StringMarshalling = StringMarshalling.Custom, StringMarshallingCustomType = typeof(CStringMarshaller))]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        [return: MarshalAs(UnmanagedType.I1)]
        public static partial bool pdf_add_timestamp_bytes(
            IntPtr pdfData,
            UIntPtr pdfLen,
            int signatureIndex,
            string tsaUrl,
            out IntPtr outData,
            out UIntPtr outLen,
            out int errorCode);

        // Phase 1 Enterprise Signing: Document Signing

        // Security Write Operations

        // PDF Creator Operations

        // FreeBytes is defined in Utility Functions region above - removed duplicate

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Custom, StringMarshallingCustomType = typeof(CStringMarshaller))]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_tsa_client_create(
            string url,
            string username,
            string password,
            int timeoutSeconds, int hashAlgorithm,
            [MarshalAs(UnmanagedType.I1)] bool useNonce,
            [MarshalAs(UnmanagedType.I1)] bool certReq,
            out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial void pdf_tsa_client_free(IntPtr clientHandle);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_tsa_request_timestamp(IntPtr clientHandle, IntPtr data, UIntPtr dataLen, out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_tsa_request_timestamp_hash(IntPtr clientHandle, IntPtr hash, UIntPtr hashLen, int hashAlgorithm, out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_timestamp_parse(IntPtr bytes, UIntPtr len, out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_timestamp_get_token(IntPtr timestampHandle, out UIntPtr outLen, out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial long pdf_timestamp_get_time(IntPtr timestampHandle, out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_timestamp_get_serial(IntPtr timestampHandle, out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_timestamp_get_tsa_name(IntPtr timestampHandle, out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_timestamp_get_policy_oid(IntPtr timestampHandle, out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int pdf_timestamp_get_hash_algorithm(IntPtr timestampHandle, out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_timestamp_get_message_imprint(IntPtr timestampHandle, out UIntPtr outLen, out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        [return: MarshalAs(UnmanagedType.I1)]
        public static partial bool pdf_timestamp_verify(IntPtr timestampHandle, out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial void pdf_timestamp_free(IntPtr timestampHandle);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        [return: MarshalAs(UnmanagedType.I1)]
        public static partial bool pdf_signature_add_timestamp(IntPtr signatureHandle, IntPtr timestampHandle, out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        [return: MarshalAs(UnmanagedType.I1)]
        public static partial bool pdf_signature_has_timestamp(IntPtr signatureHandle, out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_signature_get_timestamp(IntPtr signatureHandle, out int errorCode);

        // --- Certificate functions used by SignaturesManager ---

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Custom, StringMarshallingCustomType = typeof(CStringMarshaller))]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial NativeHandle pdf_certificate_load_from_bytes(
            byte[] certData,
            int certSize,
            string? password,
            out int errorCode);

        // --- Signature functions used by SignaturesManager ---

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int pdf_document_get_signature_count(NativeHandle handle, out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial NativeHandle pdf_document_get_signature(NativeHandle handle, int index, out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int pdf_document_verify_all_signatures(NativeHandle handle, out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial int pdf_signature_verify(NativeHandle signature, out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static unsafe partial int pdf_signature_verify_detached(
            NativeHandle signature,
            byte* pdfData,
            nuint pdfLen,
            out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_signature_get_signing_reason(NativeHandle signatureHandle, out int errorCode);

        [LibraryImport(LibName, StringMarshalling = StringMarshalling.Utf8)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static partial IntPtr pdf_signature_get_signing_location(NativeHandle signatureHandle, out int errorCode);

        [LibraryImport(LibName, EntryPoint = "pdf_sign_bytes_pades_opts")]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        public static unsafe partial byte* pdf_sign_bytes_pades_opts(
            byte* pdfData,
            nuint pdfLen,
            void* options,
            out nuint outLen,
            out int errorCode);
    }
}
