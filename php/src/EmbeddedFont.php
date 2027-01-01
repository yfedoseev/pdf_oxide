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
 * A TrueType/OpenType font to embed with
 * {@see DocumentBuilder::registerEmbeddedFont()}. Registering hands the font
 * to the builder; an unregistered font is freed by {@see close()}.
 */
final class EmbeddedFont
{
    private ?CData $handle;

    private function __construct(CData $handle)
    {
        $this->handle = $handle;
    }

    /** A font from a .ttf or .otf file. */
    public static function fromFile(string $path): self
    {
        $ffi = Native::ffi();
        $err = Native::err();
        $handle = $ffi->pdf_embedded_font_from_file(Native::text($path), FFI::addr($err));
        Native::check($err, 'EmbeddedFont::fromFile', Native::isNull($handle));
        return new self($handle);
    }

    /** A font from its program's bytes; `$name` null uses the font's own. */
    public static function fromBytes(string $data, ?string $name = null): self
    {
        $ffi = Native::ffi();
        $err = Native::err();
        $buf = Native::bytes($data);
        $handle = $ffi->pdf_embedded_font_from_bytes($buf, strlen($data), Native::text($name), FFI::addr($err));
        Native::check($err, 'EmbeddedFont::fromBytes', Native::isNull($handle));
        return new self($handle);
    }

    /** @internal */
    public function getHandle(): CData
    {
        if ($this->handle === null) {
            throw new InvalidStateException('EmbeddedFont has been closed or registered');
        }
        return $this->handle;
    }

    /** @internal a builder owns the font now */
    public function consumed(): void
    {
        $this->handle = null;
    }

    public function isOpen(): bool
    {
        return $this->handle !== null;
    }

    /** Free the font unless a builder owns it. Idempotent. */
    public function close(): void
    {
        if ($this->handle !== null) {
            $ffi = Native::ffi();
            $ffi->pdf_embedded_font_free($this->handle);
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
