<?php

/*
 * Copyright 2025-2027 Yury Fedoseev and pdf_oxide contributors.
 * Licensed under MIT OR Apache-2.0.
 */

declare(strict_types=1);

namespace PdfOxide;

use FFI;
use FFI\CData;
use PdfOxide\Exceptions\InvalidStateException;
use PdfOxide\FFI\Native;

/**
 * A signing certificate and its private key (PKCS#12 or PEM). Release it
 * with {@see close()}; it signs with {@see signBytes()} or through
 * {@see PdfSigner}.
 */
final class Certificate
{
    private ?CData $handle;

    /** @internal */
    public function __construct(CData $handle)
    {
        $this->handle = $handle;
    }

    /** Load PKCS#12 (.p12/.pfx) bytes. */
    public static function load(string $data, string $password = ''): self
    {
        $ffi = Native::ffi();
        $err = Native::err();
        $buf = Native::bytes($data);
        $handle = $ffi->pdf_certificate_load_from_bytes($buf, strlen($data), Native::text($password), FFI::addr($err));
        Native::check($err, 'Certificate::load', Native::isNull($handle));
        return new self($handle);
    }

    /** Load a PEM certificate and its PEM private key. */
    public static function loadFromPem(string $certPem, string $keyPem): self
    {
        $ffi = Native::ffi();
        $err = Native::err();
        $handle = $ffi->pdf_certificate_load_from_pem(Native::text($certPem), Native::text($keyPem), FFI::addr($err));
        Native::check($err, 'Certificate::loadFromPem', Native::isNull($handle));
        return new self($handle);
    }

    /** @internal */
    public function getHandle(): CData
    {
        if ($this->handle === null) {
            throw new InvalidStateException('Certificate has been closed');
        }
        return $this->handle;
    }

    /** The subject's distinguished name. */
    public function subject(): string
    {
        $ffi = Native::ffi();
        $err = Native::err();
        $ptr = $ffi->pdf_certificate_get_subject($this->getHandle(), FFI::addr($err));
        Native::check($err, 'subject');
        return (string) Native::takeString($ptr);
    }

    /** The issuer's distinguished name. */
    public function issuer(): string
    {
        $ffi = Native::ffi();
        $err = Native::err();
        $ptr = $ffi->pdf_certificate_get_issuer($this->getHandle(), FFI::addr($err));
        Native::check($err, 'issuer');
        return (string) Native::takeString($ptr);
    }

    /** The serial number, hexadecimal. */
    public function serial(): string
    {
        $ffi = Native::ffi();
        $err = Native::err();
        $ptr = $ffi->pdf_certificate_get_serial($this->getHandle(), FFI::addr($err));
        Native::check($err, 'serial');
        return (string) Native::takeString($ptr);
    }

    /**
     * Not-before and not-after, as Unix seconds.
     *
     * @return array{0: int, 1: int}
     */
    public function validity(): array
    {
        $ffi = Native::ffi();
        $from = $ffi->new('int64_t');
        $to = $ffi->new('int64_t');
        $err = Native::err();
        $ffi->pdf_certificate_get_validity($this->getHandle(), FFI::addr($from), FFI::addr($to), FFI::addr($err));
        Native::check($err, 'validity');
        return [(int) $from->cdata, (int) $to->cdata];
    }

    /** Whether now is inside the validity period. */
    public function isValid(): bool
    {
        $ffi = Native::ffi();
        $err = Native::err();
        $valid = $ffi->pdf_certificate_is_valid($this->getHandle(), FFI::addr($err));
        Native::check($err, 'isValid');
        return $valid === 1;
    }

    /**
     * Sign `$pdf` with a CMS signature (no PAdES level).
     *
     * @return string the signed PDF
     */
    public function signBytes(string $pdf, ?string $reason = null, ?string $location = null): string
    {
        $ffi = Native::ffi();
        $buf = Native::bytes($pdf);
        $len = $ffi->new('uintptr_t');
        $err = Native::err();
        $out = $ffi->pdf_sign_bytes(
            $buf,
            strlen($pdf),
            $this->getHandle(),
            Native::text($reason),
            Native::text($location),
            FFI::addr($len),
            FFI::addr($err),
        );
        return Native::takeBytes($out, (int) $len->cdata, $err, 'signBytes');
    }

    public function isOpen(): bool
    {
        return $this->handle !== null;
    }

    /** Free the certificate. Idempotent. */
    public function close(): void
    {
        if ($this->handle !== null) {
            $ffi = Native::ffi();
            $ffi->pdf_certificate_free($this->handle);
            $this->handle = null;
        }
    }

    /** Not copyable: a copy would free the same native handle again. */
    private function __clone() {}

    public function __destruct()
    {
        $this->close();
    }
}
