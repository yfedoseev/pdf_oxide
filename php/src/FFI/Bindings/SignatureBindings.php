<?php

declare(strict_types=1);

namespace PdfOxide\FFI\Bindings;

use FFI;
use FFI\CData;
use PdfOxide\FFI\ErrorHandler;
use PdfOxide\FFI\Native;
use PdfOxide\FFI\StringMarshaller;

/**
 * Certificates, signing, signature reading and verification, timestamps.
 *
 * Part of {@see \PdfOxide\FFI\FunctionBindings}, which supplies `$this->ffi`.
 */
trait SignatureBindings
{
    /**
     * Get signature count.
     *
     * @param CData $handle Document handle
     * @return int Number of signatures
     */
    public function pdfDocumentGetSignatureCount(CData $handle): int
    {
        // C: int32_t pdf_document_get_signature_count(const PdfDocument *handle, int32_t *err)
        $errorCode = $this->ffi->new('int32_t');
        $count = $this->ffi->pdf_document_get_signature_count($handle, FFI::addr($errorCode));
        ErrorHandler::check((int) $errorCode->cdata, 'pdf_document_get_signature_count');
        return (int) $count;
    }

    /**
     * Get signature by index.
     *
     * @param CData $handle Document handle
     * @param int $index Signature index
     * @return CData Signature handle
     */
    public function pdfDocumentGetSignature(CData $handle, int $index): CData
    {
        $errorCode = $this->ffi->new('int');
        $signatureHandle = $this->ffi->pdf_document_get_signature($handle, $index, FFI::addr($errorCode));
        ErrorHandler::check($errorCode->cdata, 'pdf_document_get_signature');
        return $signatureHandle;
    }

    /**
     * Verify signature against the embedded cert chain.
     *
     * <p>The cdylib's signature handle already carries the cert chain
     * — the wire format does NOT take a separate certificate handle.
     * The pre-v0.3.55 PHP wrapper accepted (and silently mispositioned)
     * one; callers passing a non-null cert handle ended up with the
     * cdylib writing the error code into wherever the cert handle
     * pointer landed.
     *
     * @param CData $signatureHandle Signature handle
     * @return bool True if the signer check passed, false if it failed
     * @throws \PdfOxide\Exceptions\PdfException (unsupported) when the verdict cannot be
     *         reached: an unknown digest or signature algorithm, an ECDSA curve other than
     *         P-256/P-384, SHA-1 with RSA-PSS or RSA-PSS with a salt length other than the
     *         digest's or a different mask hash, no signer certificate, no signed
     *         attributes. The error code is checked before the verdict is read, so
     *         "unknown" never reads as true.
     */
    public function pdfSignatureVerify(CData $signatureHandle): bool
    {
        // C: int32_t pdf_signature_verify(const void *signature_handle, int32_t *err)
        $errorCode = $this->ffi->new('int32_t');
        $valid = $this->ffi->pdf_signature_verify($signatureHandle, FFI::addr($errorCode));
        ErrorHandler::check((int) $errorCode->cdata, 'pdf_signature_verify');
        return (bool) $valid;
    }

    /**
     * Free signature handle.
     *
     * @param CData $signatureHandle Signature handle
     */
    public function pdfSignatureFree(CData $signatureHandle): void
    {
        $this->ffi->pdf_signature_free($signatureHandle);
    }

    /**
     * Load certificate from bytes.
     *
     * @param string $certData Certificate data (PEM or DER format)
     * @param string $password Certificate password (if encrypted)
     * @return CData Certificate handle
     */
    public function pdfCertificateLoadFromBytes(string $certData, string $password = ''): CData
    {
        // PKCS#12 / PEM cert data is BINARY (contains bytes >= 0x80).
        // Pre-v0.3.55 this went through StringMarshaller::toCString
        // which allocates `char[N+1]` and forces a `$this->ffi->cast('uint8_t*', …)`
        // — on PHP 8.5 with `char` defaulting to signed, that cast
        // segfaults the moment the cdylib touches a byte with the high
        // bit set. Allocate the input as `uint8_t[N]` directly so no
        // sign-aware cast is needed.
        //
        // Diagnosis: /tmp/php_signer_repro.php with `char[N+1]` SEGV's
        // every time; with `uint8_t[N]` (owned or unowned) it returns
        // err=0 + non-null cert handle. The C ABI doesn't expect NUL
        // termination on a length-prefixed buffer.
        $certLen = strlen($certData);
        $cData = $this->ffi->new('uint8_t[' . ($certLen > 0 ? $certLen : 1) . ']');
        if ($certLen > 0) {
            FFI::memcpy($cData, $certData, $certLen);
        }
        $cPassword = StringMarshaller::toCString($password); // password is a text string — toCString is correct here.
        $errorCode = $this->ffi->new('int32_t');

        try {
            $certHandle = $this->ffi->pdf_certificate_load_from_bytes(
                $cData,
                $certLen,
                $cPassword,
                FFI::addr($errorCode)
            );
            ErrorHandler::check((int) $errorCode->cdata, 'pdf_certificate_load_from_bytes');
            return $certHandle;
        } finally {
            unset($cData, $cPassword);
        }
    }

    /**
     * Get certificate subject.
     *
     * @param CData $certificateHandle Certificate handle
     * @return string Certificate subject DN
     */
    public function pdfCertificateGetSubject(CData $certificateHandle): string
    {
        // C: char *pdf_certificate_get_subject(const void *cert, int32_t *err)
        $errorCode = $this->ffi->new('int32_t');
        $subject = $this->ffi->pdf_certificate_get_subject($certificateHandle, FFI::addr($errorCode));
        ErrorHandler::check((int) $errorCode->cdata, 'pdf_certificate_get_subject');
        return StringMarshaller::fromCString($subject);
    }

    /**
     * Get certificate issuer.
     *
     * @param CData $certificateHandle Certificate handle
     * @return string Certificate issuer DN
     */
    public function pdfCertificateGetIssuer(CData $certificateHandle): string
    {
        $errorCode = $this->ffi->new('int32_t');
        $issuer = $this->ffi->pdf_certificate_get_issuer($certificateHandle, FFI::addr($errorCode));
        ErrorHandler::check((int) $errorCode->cdata, 'pdf_certificate_get_issuer');
        return StringMarshaller::fromCString($issuer);
    }

    /**
     * Free certificate handle.
     *
     * @param CData $certificateHandle Certificate handle
     */
    public function pdfCertificateFree(CData $certificateHandle): void
    {
        $this->ffi->pdf_certificate_free($certificateHandle);
    }

    /**
     * Combined verdict of every signature of the document: 1 intact,
     * 2 modified, 0 invalid, -1 no signatures. The native error code (a
     * signature the library cannot check, or a build without signature
     * support) is raised, not folded into one of those.
     */
    public function pdfDocumentVerifyAllSignatures(CData $handle): int
    {
        $errorCode = $this->ffi->new('int');
        $verdict = (int) $this->ffi->pdf_document_verify_all_signatures($handle, FFI::addr($errorCode));
        ErrorHandler::check($errorCode->cdata, 'pdf_document_verify_all_signatures');
        return $verdict;
    }

    /**
     * Get certificate serial number.
     */
    public function pdfCertificateGetSerial(CData $cert): string
    {
        // C: char *pdf_certificate_get_serial(const void *cert, int32_t *err)
        $errorCode = $this->ffi->new('int32_t');
        $serial = $this->ffi->pdf_certificate_get_serial($cert, FFI::addr($errorCode));
        ErrorHandler::check((int) $errorCode->cdata, 'pdf_certificate_get_serial');
        return StringMarshaller::fromCString($serial);
    }

    /**
     * Get signature signing time.
     */
    public function pdfSignatureGetSigningTime(CData $sig): string
    {
        $errorCode = $this->ffi->new('int32_t');
        $time = $this->ffi->pdf_signature_get_signing_time($sig, FFI::addr($errorCode));
        ErrorHandler::check((int) $errorCode->cdata, 'pdf_signature_get_signing_time');
        return StringMarshaller::fromCString($time);
    }

    /**
     * Sign PDF bytes into the document's existing, empty signature field
     * named `$fieldName` (its fully qualified name). A null reason or
     * location is omitted.
     */
    public function pdfSignBytesIntoField(
        string $pdfData,
        CData $certificateHandle,
        string $fieldName,
        ?string $reason = null,
        ?string $location = null
    ): string {
        $errorCode = $this->ffi->new('int');
        $outLen = $this->ffi->new('size_t');
        $pdfLen = strlen($pdfData);

        $pdfBuf = $this->ffi->new('uint8_t[' . ($pdfLen > 0 ? $pdfLen : 1) . ']', false);
        if ($pdfLen > 0) {
            FFI::memcpy($pdfBuf, $pdfData, $pdfLen);
        }

        try {
            $out = $this->ffi->pdf_sign_bytes_into_field(
                $this->ffi->cast('uint8_t*', $pdfBuf),
                $pdfLen,
                $certificateHandle,
                Native::text($fieldName),
                Native::text($reason),
                Native::text($location),
                FFI::addr($outLen),
                FFI::addr($errorCode)
            );
            ErrorHandler::check((int) $errorCode->cdata, 'pdf_sign_bytes_into_field');
            if ($out === null) {
                ErrorHandler::check(ErrorHandler::INTERNAL, 'pdf_sign_bytes_into_field');
            }

            $signed = FFI::string($out, (int) $outLen->cdata);
            $this->ffi->free_bytes($this->ffi->cast('uint8_t*', $out));
            return $signed;
        } finally {
            FFI::free($pdfBuf);
        }
    }

    // -------- PAdES signature shim (v0.3.51) --------

    /**
     * Sign PDF bytes with PAdES — the 5-arg shim added in v0.3.51 for
     * binders that can't handle the legacy 18-arg `pdf_sign_bytes_pades`
     * call. PHP can do either, but the shim is the canonical entry.
     *
     * `$optionsBlob` must be a packed `PadesSignOptionsC` struct (PHP
     * FFI CData). Built by {@see \PdfOxide\Managers\SignatureManager}.
     */
    public function pdfSignBytesPadesOpts(string $pdfData, CData $optionsBlob): string
    {
        $errorCode = $this->ffi->new('int');
        $outLen = $this->ffi->new('size_t');
        $pdfLen = strlen($pdfData);

        $pdfBuf = $this->ffi->new('uint8_t[' . ($pdfLen > 0 ? $pdfLen : 1) . ']', false);
        if ($pdfLen > 0) {
            FFI::memcpy($pdfBuf, $pdfData, $pdfLen);
        }

        $out = $this->ffi->pdf_sign_bytes_pades_opts(
            $this->ffi->cast('uint8_t*', $pdfBuf),
            $pdfLen,
            FFI::addr($optionsBlob),
            FFI::addr($outLen),
            FFI::addr($errorCode)
        );
        ErrorHandler::check($errorCode->cdata, 'pdf_sign_bytes_pades_opts');

        $length = (int) $outLen->cdata;
        $signed = FFI::string($out, $length);
        // Free native buffer.
        $this->ffi->free_bytes($this->ffi->cast('uint8_t*', $out));
        FFI::free($pdfBuf);

        return $signed;
    }

    /**
     * Read back the detected PAdES level (B-B/B-T/B-LT/B-LTA) of a
     * signature handle. Returns the integer ordinal.
     */
    public function pdfSignatureGetPadesLevel(CData $signatureHandle): int
    {
        $errorCode = $this->ffi->new('int');
        $level = $this->ffi->pdf_signature_get_pades_level($signatureHandle, FFI::addr($errorCode));
        ErrorHandler::check($errorCode->cdata, 'pdf_signature_get_pades_level');
        return (int) $level;
    }

    /**
     * Whether the document has at least one document-timestamp
     * (B-T or above).
     *
     * Behavior on builds without the `signatures` cargo feature:
     * the ABI returns ERR_UNSUPPORTED. Per
     * `feedback_extraction_graceful_fallback`, this read-only
     * inspection is NOT a security op — degrade to `false` rather
     * than raise.
     */
    public function pdfDocumentHasTimestamp(CData $documentHandle): bool
    {
        $errorCode = $this->ffi->new('int');
        $r = $this->ffi->pdf_document_has_timestamp($documentHandle, FFI::addr($errorCode));
        $code = (int) $errorCode->cdata;
        if ($code === ErrorHandler::UNSUPPORTED) {
            // Documents with no signatures: degrade rather than throw.
            // (Pre-v0.3.55 also handled cdylib code 8 here under the
            //  alias SIGNATURE_ERROR — the rename to UNSUPPORTED
            //  realigns PHP with the C ABI in src/ffi.rs:98.)
            return false;
        }
        ErrorHandler::check($code, 'pdf_document_has_timestamp');
        return $r !== 0;
    }
}
