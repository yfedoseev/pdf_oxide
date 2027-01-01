<?php

/*
 * Copyright 2025-2027 Yury Fedoseev and pdf_oxide contributors.
 * Licensed under MIT OR Apache-2.0.
 */

declare(strict_types=1);

namespace PdfOxide\FFI;

use FFI;
use FFI\CData;

/**
 * Marshalling helpers for the handle classes that call the C ABI directly:
 * error-code out-parameters, caller-owned byte buffers, and the arrays the
 * builder functions take.
 *
 * @internal
 */
final class Native
{
    public static function ffi(): FFI
    {
        return NativeLibrary::getInstance();
    }

    /** A fresh `int32_t` error-code out-parameter. */
    public static function err(): CData
    {
        return self::ffi()->new('int32_t');
    }

    /**
     * Throw for a non-zero code, or for a failure the library reported only
     * through its result (a status other than 0, a null handle) with code 0.
     */
    public static function check(CData $err, string $op, bool $failed = false): void
    {
        $code = (int) $err->cdata;
        if ($code !== 0) {
            ErrorHandler::check($code, $op);
        }
        if ($failed) {
            ErrorHandler::check(ErrorHandler::INTERNAL, $op);
        }
    }

    public static function isNull(?CData $ptr): bool
    {
        return $ptr === null || FFI::isNull($ptr);
    }

    /**
     * A page index for an `int32_t` parameter: 0..2^31-1, or a
     * ValidationException (FFI would truncate a larger value to another page).
     */
    public static function pageIndex(int $page, string $op): int
    {
        if ($page < 0 || $page > 0x7FFFFFFF) {
            throw new \PdfOxide\Exceptions\ValidationException("{$op}: page index {$page} is out of range");
        }
        return $page;
    }

    /** A non-negative count for a `uintptr_t`/`size_t` parameter. */
    public static function count(int $n, string $op, string $what): int
    {
        if ($n < 0) {
            throw new \PdfOxide\Exceptions\ValidationException("{$op}: {$what} must be >= 0, got {$n}");
        }
        return $n;
    }

    /** A non-negative count for a `uint32_t` parameter. */
    public static function count32(int $n, string $op, string $what): int
    {
        if ($n < 0 || $n > 0xFFFFFFFF) {
            throw new \PdfOxide\Exceptions\ValidationException("{$op}: {$what} {$n} is out of range");
        }
        return $n;
    }

    /**
     * A string for a `const char *` argument. The library reads one up to its
     * first NUL, so a string with a NUL inside is refused, not cut there.
     *
     * @return ($text is null ? null : string)
     */
    public static function text(?string $text): ?string
    {
        if ($text !== null && str_contains($text, "\0")) {
            throw new \PdfOxide\Exceptions\ValidationException('a string argument must not contain a NUL byte');
        }
        return $text;
    }

    /** Native memory holding `$bytes`, for a `const uint8_t *` argument. */
    public static function bytes(string $bytes): CData
    {
        $len = strlen($bytes);
        $buf = self::ffi()->new('uint8_t[' . max($len, 1) . ']');
        if ($len > 0) {
            FFI::memcpy($buf, $bytes, $len);
        }
        return $buf;
    }

    /** Copy a caller-owned byte buffer into a PHP string and free it. */
    public static function takeBytes(?CData $ptr, int $len, CData $err, string $op): string
    {
        // Freed on every path, including a failure reported with a buffer.
        try {
            self::check($err, $op, self::isNull($ptr));
            return $len > 0 ? FFI::string($ptr, $len) : '';
        } finally {
            if (!self::isNull($ptr)) {
                $ffi = self::ffi();
                $ffi->free_bytes($ptr);
            }
        }
    }

    /** Copy bytes the library lends (never freed by the caller). */
    public static function borrowedBytes(?CData $ptr, int $len, CData $err, string $op): string
    {
        self::check($err, $op, self::isNull($ptr));
        return $len > 0 ? FFI::string($ptr, $len) : '';
    }

    /** A caller-owned C string as a PHP string (null for NULL), freed. */
    public static function takeString(?CData $ptr): ?string
    {
        return self::isNull($ptr) ? null : StringMarshaller::fromCString($ptr);
    }

    /**
     * A `const char *const *` array. The second element keeps the strings
     * alive; hold it until the call returns.
     *
     * @param list<string> $strings
     * @return array{0: CData, 1: list<CData>}
     */
    public static function stringArray(array $strings): array
    {
        $ffi = self::ffi();
        $n = count($strings);
        $arr = $ffi->new('char*[' . max($n, 1) . ']');
        $keep = [];
        foreach (array_values($strings) as $i => $s) {
            if (!is_scalar($s) && $s !== null) {
                throw new \PdfOxide\Exceptions\ValidationException('expected a list of strings, not nested collections');
            }
            $c = StringMarshaller::toCString((string) $s);
            $keep[] = $c;
            $arr[$i] = $ffi->cast('char*', FFI::addr($c));
        }
        return [$arr, $keep];
    }

    /** @param list<int|float> $values */
    public static function floatArray(array $values): CData
    {
        $arr = self::ffi()->new('float[' . max(count($values), 1) . ']');
        foreach (array_values($values) as $i => $v) {
            $arr[$i] = (float) $v;
        }
        return $arr;
    }

    /** @param list<int> $values */
    public static function int32Array(array $values): CData
    {
        $arr = self::ffi()->new('int32_t[' . max(count($values), 1) . ']');
        foreach (array_values($values) as $i => $v) {
            $arr[$i] = (int) $v;
        }
        return $arr;
    }

    /** @param list<int> $values */
    public static function sizeArray(array $values): CData
    {
        $arr = self::ffi()->new('uintptr_t[' . max(count($values), 1) . ']');
        foreach (array_values($values) as $i => $v) {
            $arr[$i] = (int) $v;
        }
        return $arr;
    }

    /**
     * Four `float` out-parameters read as a box.
     *
     * @return array{x: float, y: float, width: float, height: float}
     */
    public static function box(CData $x, CData $y, CData $w, CData $h): array
    {
        return ['x' => $x->cdata, 'y' => $y->cdata, 'width' => $w->cdata, 'height' => $h->cdata];
    }

    /**
     * Every record of an open list in one call (`pdf_oxide_*_list_records`):
     * the first record and the count. The records, and the strings they
     * borrow, are valid until the list is freed; nothing is freed here.
     *
     * @return array{0: ?CData, 1: int}
     */
    public static function records(string $fn, CData $list, string $op): array
    {
        $ffi = self::ffi();
        $err = self::err();
        $count = $ffi->new('int32_t');
        $first = $ffi->$fn($list, FFI::addr($count), FFI::addr($err));
        self::check($err, $op);
        return [$first, (int) $count->cdata];
    }

    /**
     * A string borrowed from a list (`PdfOxideStr`), or null when absent.
     */
    public static function borrowedString(CData $str): ?string
    {
        return FFI::isNull($str->ptr) ? null : FFI::string($str->ptr, $str->len);
    }

    /**
     * A record's box, as {@see box()} gives a getter's.
     *
     * @return array{x: float, y: float, width: float, height: float}
     */
    public static function recordBox(CData $r): array
    {
        return ['x' => $r->x, 'y' => $r->y, 'width' => $r->width, 'height' => $r->height];
    }
}
