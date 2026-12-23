<?php

/*
 * Copyright 2025-2026 Yury Fedoseev and pdf_oxide contributors.
 * Licensed under MIT OR Apache-2.0.
 */

declare(strict_types=1);

namespace PdfOxide;

use FFI;
use FFI\CData;
use PdfOxide\Exceptions\InvalidStateException;
use PdfOxide\FFI\ErrorHandler;
use PdfOxide\FFI\Native;

/** One signature of a document, read with {@see PdfDocument::signatures()}. */
final class Signature
{
    private ?CData $handle;

    /** @internal */
    public function __construct(CData $handle)
    {
        $this->handle = $handle;
    }

    /** @internal */
    public function getHandle(): CData
    {
        if ($this->handle === null) {
            throw new InvalidStateException('Signature has been closed');
        }
        return $this->handle;
    }

    /** The signer's name, or null when the signature has none. */
    public function signerName(): ?string
    {
        $ffi = Native::ffi();
        $err = Native::err();
        $ptr = $ffi->pdf_signature_get_signer_name($this->getHandle(), FFI::addr($err));
        Native::check($err, 'signerName');
        return Native::takeString($ptr);
    }

    /** The /Reason entry. */
    public function signingReason(): ?string
    {
        $ffi = Native::ffi();
        $err = Native::err();
        $ptr = $ffi->pdf_signature_get_signing_reason($this->getHandle(), FFI::addr($err));
        Native::check($err, 'signingReason');
        return Native::takeString($ptr);
    }

    /** The /Location entry. */
    public function signingLocation(): ?string
    {
        $ffi = Native::ffi();
        $err = Native::err();
        $ptr = $ffi->pdf_signature_get_signing_location($this->getHandle(), FFI::addr($err));
        Native::check($err, 'signingLocation');
        return Native::takeString($ptr);
    }

    /** The /M signing time as Unix seconds, or null when absent or unreadable. */
    public function signingTime(): ?int
    {
        $ffi = Native::ffi();
        $err = Native::err();
        $seconds = $ffi->pdf_signature_get_signing_time($this->getHandle(), FFI::addr($err));
        Native::check($err, 'signingTime');
        return $seconds === 0 ? null : (int) $seconds;
    }

    /**
     * Verify the signature's CMS against its signer certificate: `valid`,
     * `invalid` or `unknown` (an algorithm the library does not check).
     */
    public function verify(): string
    {
        $ffi = Native::ffi();
        $err = Native::err();
        $verdict = $ffi->pdf_signature_verify($this->getHandle(), FFI::addr($err));
        return self::verdict((int) $verdict, (int) $err->cdata, 'verify');
    }

    /**
     * Verify the signature over `$pdf`, the signed file's bytes, checking the
     * /ByteRange digest as well as the CMS: `valid`, `invalid` or `unknown`.
     */
    public function verifyDetached(string $pdf): string
    {
        $ffi = Native::ffi();
        $err = Native::err();
        $buf = Native::bytes($pdf);
        $verdict = $ffi->pdf_signature_verify_detached($this->getHandle(), $buf, strlen($pdf), FFI::addr($err));
        return self::verdict((int) $verdict, (int) $err->cdata, 'verifyDetached');
    }

    /** The signer's certificate. */
    public function certificate(): Certificate
    {
        $ffi = Native::ffi();
        $err = Native::err();
        $cert = $ffi->pdf_signature_get_certificate($this->getHandle(), FFI::addr($err));
        Native::check($err, 'certificate', Native::isNull($cert));
        return new Certificate($cert);
    }

    /** Whether the signature carries an RFC 3161 timestamp. */
    public function hasTimestamp(): bool
    {
        $ffi = Native::ffi();
        $err = Native::err();
        $has = $ffi->pdf_signature_has_timestamp($this->getHandle(), FFI::addr($err));
        Native::check($err, 'hasTimestamp');
        return (bool) $has;
    }

    /** The signature's timestamp token, or null when it has none. */
    public function timestamp(): ?Timestamp
    {
        if (!$this->hasTimestamp()) {
            return null;
        }
        $ffi = Native::ffi();
        $err = Native::err();
        $ts = $ffi->pdf_signature_get_timestamp($this->getHandle(), FFI::addr($err));
        Native::check($err, 'timestamp', Native::isNull($ts));
        return new Timestamp($ts);
    }

    /** Attach `$timestamp` to this signature as its unsigned attribute. */
    public function addTimestamp(Timestamp $timestamp): self
    {
        $ffi = Native::ffi();
        $err = Native::err();
        $ok = $ffi->pdf_signature_add_timestamp($this->getHandle(), $timestamp->getHandle(), FFI::addr($err));
        Native::check($err, 'addTimestamp', !$ok);
        return $this;
    }

    /** Free the signature. Idempotent. */
    public function close(): void
    {
        if ($this->handle !== null) {
            $ffi = Native::ffi();
            $ffi->pdf_signature_free($this->handle);
            $this->handle = null;
        }
    }

    /** Not copyable: a copy would free the same native handle again. */
    private function __clone() {}

    public function __destruct()
    {
        $this->close();
    }

    private static function verdict(int $value, int $code, string $op): string
    {
        if ($value === -1 && $code === ErrorHandler::UNSUPPORTED) {
            return 'unknown';
        }
        ErrorHandler::check($code, $op);
        return match ($value) {
            1 => 'valid',
            0 => 'invalid',
            default => throw ErrorHandler::createException(ErrorHandler::INTERNAL, $op),
        };
    }
}
