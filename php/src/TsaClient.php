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
use PdfOxide\Exceptions\ValidationException;
use PdfOxide\FFI\Native;

/** A client of an RFC 3161 time-stamping authority. */
final class TsaClient
{
    /** Hash algorithms by name, as the C ABI codes them. */
    public const HASH = ['sha1' => 1, 'sha256' => 2, 'sha384' => 3, 'sha512' => 4];

    private ?CData $handle;

    public function __construct(
        string $url,
        ?string $username = null,
        ?string $password = null,
        int $timeout = 30,
        string $hashAlgorithm = 'sha256',
        bool $nonce = true,
        bool $certReq = true,
    ) {
        $alg = self::hash($hashAlgorithm);
        if ($timeout < 0 || $timeout > 0x7FFFFFFF) {
            throw new ValidationException("timeout {$timeout} is out of range");
        }
        $ffi = Native::ffi();
        $err = Native::err();
        $handle = $ffi->pdf_tsa_client_create(Native::text($url), Native::text($username), Native::text($password), $timeout, $alg, $nonce, $certReq, FFI::addr($err));
        Native::check($err, 'TsaClient::__construct', Native::isNull($handle));
        $this->handle = $handle;
    }

    /** @internal */
    public function getHandle(): CData
    {
        if ($this->handle === null) {
            throw new InvalidStateException('TsaClient has been closed');
        }
        return $this->handle;
    }

    /** Ask the TSA to timestamp `$data`. */
    public function requestTimestamp(string $data): Timestamp
    {
        $ffi = Native::ffi();
        $err = Native::err();
        $buf = Native::bytes($data);
        $ts = $ffi->pdf_tsa_request_timestamp($this->getHandle(), $buf, strlen($data), FFI::addr($err));
        Native::check($err, 'requestTimestamp', Native::isNull($ts));
        return new Timestamp($ts);
    }

    /** Ask the TSA to timestamp a hash computed with `$algorithm`. */
    public function requestTimestampHash(string $hash, string $algorithm): Timestamp
    {
        $alg = self::hash($algorithm);
        $ffi = Native::ffi();
        $err = Native::err();
        $buf = Native::bytes($hash);
        $ts = $ffi->pdf_tsa_request_timestamp_hash($this->getHandle(), $buf, strlen($hash), $alg, FFI::addr($err));
        Native::check($err, 'requestTimestampHash', Native::isNull($ts));
        return new Timestamp($ts);
    }

    /**
     * Timestamp signature `$signatureIndex` of `$pdf` through the TSA at
     * `$tsaUrl`; returns the updated PDF.
     */
    public static function addTimestamp(string $pdf, int $signatureIndex, string $tsaUrl): string
    {
        Native::pageIndex($signatureIndex, 'addTimestamp');
        $ffi = Native::ffi();
        $buf = Native::bytes($pdf);
        $out = $ffi->new('uint8_t*');
        $len = $ffi->new('uintptr_t');
        $err = Native::err();
        $ok = $ffi->pdf_add_timestamp(
            $buf,
            strlen($pdf),
            $signatureIndex,
            Native::text($tsaUrl),
            FFI::addr($out),
            FFI::addr($len),
            FFI::addr($err),
        );
        Native::check($err, 'addTimestamp', !$ok);
        return Native::takeBytes($out, (int) $len->cdata, $err, 'addTimestamp');
    }

    public function isOpen(): bool
    {
        return $this->handle !== null;
    }

    /** Free the client. Idempotent. */
    public function close(): void
    {
        if ($this->handle !== null) {
            $ffi = Native::ffi();
            $ffi->pdf_tsa_client_free($this->handle);
            $this->handle = null;
        }
    }

    /** Not copyable: a copy would free the same native handle again. */
    private function __clone() {}

    public function __destruct()
    {
        $this->close();
    }

    private static function hash(string $name): int
    {
        if (!array_key_exists($name, self::HASH)) {
            throw new ValidationException('hash algorithm must be one of ' . implode(', ', array_keys(self::HASH)));
        }
        return self::HASH[$name];
    }
}
