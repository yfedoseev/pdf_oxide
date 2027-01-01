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
use PdfOxide\FFI\ErrorHandler;
use PdfOxide\FFI\Native;

/** An RFC 3161 timestamp token. */
final class Timestamp
{
    /** Message-imprint hash algorithms by C ABI code. */
    public const HASH_ALGORITHMS = [0 => 'unknown', 1 => 'sha1', 2 => 'sha256', 3 => 'sha384', 4 => 'sha512'];

    private ?CData $handle;

    /** @internal */
    public function __construct(CData $handle)
    {
        $this->handle = $handle;
    }

    /** Parse a DER TimeStampToken (or bare TSTInfo). */
    public static function parse(string $der): self
    {
        $ffi = Native::ffi();
        $err = Native::err();
        $buf = Native::bytes($der);
        $handle = $ffi->pdf_timestamp_parse($buf, strlen($der), FFI::addr($err));
        Native::check($err, 'Timestamp::parse', Native::isNull($handle));
        return new self($handle);
    }

    /** @internal */
    public function getHandle(): CData
    {
        if ($this->handle === null) {
            throw new InvalidStateException('Timestamp has been closed');
        }
        return $this->handle;
    }

    /** The token's DER bytes. */
    public function token(): string
    {
        $ffi = Native::ffi();
        $len = $ffi->new('uintptr_t');
        $err = Native::err();
        $ptr = $ffi->pdf_timestamp_get_token($this->getHandle(), FFI::addr($len), FFI::addr($err));
        return Native::borrowedBytes($ptr, (int) $len->cdata, $err, 'token');
    }

    /** The time the TSA asserts, as Unix seconds. */
    public function time(): int
    {
        $ffi = Native::ffi();
        $err = Native::err();
        $t = $ffi->pdf_timestamp_get_time($this->getHandle(), FFI::addr($err));
        Native::check($err, 'time');
        return (int) $t;
    }

    public function serial(): string
    {
        $ffi = Native::ffi();
        $err = Native::err();
        $ptr = $ffi->pdf_timestamp_get_serial($this->getHandle(), FFI::addr($err));
        Native::check($err, 'serial');
        return (string) Native::takeString($ptr);
    }

    public function tsaName(): string
    {
        $ffi = Native::ffi();
        $err = Native::err();
        $ptr = $ffi->pdf_timestamp_get_tsa_name($this->getHandle(), FFI::addr($err));
        Native::check($err, 'tsaName');
        return (string) Native::takeString($ptr);
    }

    public function policyOid(): string
    {
        $ffi = Native::ffi();
        $err = Native::err();
        $ptr = $ffi->pdf_timestamp_get_policy_oid($this->getHandle(), FFI::addr($err));
        Native::check($err, 'policyOid');
        return (string) Native::takeString($ptr);
    }

    /** The message-imprint hash algorithm (a value of {@see HASH_ALGORITHMS}). */
    public function hashAlgorithm(): string
    {
        $ffi = Native::ffi();
        $err = Native::err();
        $code = $ffi->pdf_timestamp_get_hash_algorithm($this->getHandle(), FFI::addr($err));
        Native::check($err, 'hashAlgorithm');
        return self::HASH_ALGORITHMS[$code] ?? throw ErrorHandler::createException(ErrorHandler::INTERNAL, 'hashAlgorithm');
    }

    /** The hashed message imprint. */
    public function messageImprint(): string
    {
        $ffi = Native::ffi();
        $len = $ffi->new('uintptr_t');
        $err = Native::err();
        $ptr = $ffi->pdf_timestamp_get_message_imprint($this->getHandle(), FFI::addr($len), FFI::addr($err));
        return Native::borrowedBytes($ptr, (int) $len->cdata, $err, 'messageImprint');
    }

    /**
     * Verify the token's signature and message digest: `valid`, `invalid` or
     * `unknown` (a bare TSTInfo, or a signer the library does not check).
     */
    public function verify(): string
    {
        $ffi = Native::ffi();
        $err = Native::err();
        $ok = $ffi->pdf_timestamp_verify($this->getHandle(), FFI::addr($err));
        $code = (int) $err->cdata;
        if (!$ok && $code === ErrorHandler::UNSUPPORTED) {
            return 'unknown';
        }
        ErrorHandler::check($code, 'verify');
        return $ok ? 'valid' : 'invalid';
    }

    /** Free the token. Idempotent. */
    public function close(): void
    {
        if ($this->handle !== null) {
            $ffi = Native::ffi();
            $ffi->pdf_timestamp_free($this->handle);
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
