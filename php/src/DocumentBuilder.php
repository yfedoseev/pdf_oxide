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

/**
 * Builds a PDF page by page (the C ABI's document builder).
 *
 * Each setter returns the builder; {@see a4Page()}, {@see letterPage()} and
 * {@see page()} open a {@see PageBuilder}. {@see build()}, {@see save()},
 * {@see saveEncrypted()} and {@see toBytesEncrypted()} use up the builder's
 * content, so a builder builds once. Release it with {@see close()}.
 *
 *     $b = DocumentBuilder::create();
 *     $b->setTitle('Report')
 *       ->a4Page(fn (PageBuilder $pg) => $pg->font('Helvetica', 12)->at(72, 760)->heading(1, 'Report'));
 *     $bytes = $b->build();
 *     $b->close();
 */
final class DocumentBuilder
{
    private ?CData $handle;

    private function __construct(CData $handle)
    {
        $this->handle = $handle;
    }

    public static function create(): self
    {
        $ffi = Native::ffi();
        $err = Native::err();
        $handle = $ffi->pdf_document_builder_create(FFI::addr($err));
        Native::check($err, 'DocumentBuilder::create', Native::isNull($handle));
        return new self($handle);
    }

    /** @internal */
    public function getHandle(): CData
    {
        if ($this->handle === null) {
            throw new InvalidStateException('DocumentBuilder has been closed');
        }
        return $this->handle;
    }

    public function setTitle(string $title): self
    {
        return $this->status('setTitle', fn(FFI $ffi, CData $h, CData $e): int
            => $ffi->pdf_document_builder_set_title($h, Native::text($title), $e));
    }

    public function setAuthor(string $author): self
    {
        return $this->status('setAuthor', fn(FFI $ffi, CData $h, CData $e): int
            => $ffi->pdf_document_builder_set_author($h, Native::text($author), $e));
    }

    public function setSubject(string $subject): self
    {
        return $this->status('setSubject', fn(FFI $ffi, CData $h, CData $e): int
            => $ffi->pdf_document_builder_set_subject($h, Native::text($subject), $e));
    }

    public function setKeywords(string $keywords): self
    {
        return $this->status('setKeywords', fn(FFI $ffi, CData $h, CData $e): int
            => $ffi->pdf_document_builder_set_keywords($h, Native::text($keywords), $e));
    }

    public function setCreator(string $creator): self
    {
        return $this->status('setCreator', fn(FFI $ffi, CData $h, CData $e): int
            => $ffi->pdf_document_builder_set_creator($h, Native::text($creator), $e));
    }

    /** JavaScript run when the document opens (the catalog's /OpenAction). */
    public function onOpen(string $script): self
    {
        return $this->status('onOpen', fn(FFI $ffi, CData $h, CData $e): int
            => $ffi->pdf_document_builder_on_open($h, Native::text($script), $e));
    }

    /** The document's natural language (/Lang), e.g. "en-US". */
    public function language(string $lang): self
    {
        return $this->status('language', fn(FFI $ffi, CData $h, CData $e): int
            => $ffi->pdf_document_builder_language($h, Native::text($lang), $e));
    }

    /** Write a tagged PDF/UA-1 document. */
    public function taggedPdfUa1(): self
    {
        return $this->status('taggedPdfUa1', fn(FFI $ffi, CData $h, CData $e): int
            => $ffi->pdf_document_builder_tagged_pdf_ua1($h, $e));
    }

    /** Map a custom structure type to a standard one (/RoleMap). */
    public function roleMap(string $custom, string $standard): self
    {
        return $this->status('roleMap', fn(FFI $ffi, CData $h, CData $e): int
            => $ffi->pdf_document_builder_role_map($h, Native::text($custom), Native::text($standard), $e));
    }

    /**
     * Register `$font` under `$name` for {@see PageBuilder::font()}. The
     * builder takes the font; on failure it stays the caller's.
     */
    public function registerEmbeddedFont(string $name, EmbeddedFont $font): self
    {
        $handle = $font->getHandle();
        $this->status('registerEmbeddedFont', fn(FFI $ffi, CData $h, CData $e): int
            => $ffi->pdf_document_builder_register_embedded_font($h, Native::text($name), $handle, $e));
        $font->consumed();
        return $this;
    }

    /**
     * Register a named destination: `$name` goes to the 0-based page
     * `$pageIndex`. A page's {@see PageBuilder::linkNamed()} must name a
     * registered destination, or building fails.
     */
    public function namedDestination(string $name, int $pageIndex): self
    {
        if ($pageIndex < 0) {
            throw new ValidationException('pageIndex must be >= 0');
        }
        return $this->status('namedDestination', fn(FFI $ffi, CData $h, CData $e): int
            => $ffi->pdf_document_builder_named_destination($h, Native::text($name), $pageIndex, $e));
    }

    /**
     * Open an A4 page. With `$fill`, the page is passed to it and committed
     * when it returns, and the builder is returned; without it the open
     * {@see PageBuilder} is returned and must end with {@see PageBuilder::done()}.
     *
     * @param (callable(PageBuilder): mixed)|null $fill
     */
    public function a4Page(?callable $fill = null): self|PageBuilder
    {
        $ffi = Native::ffi();
        $err = Native::err();
        $page = $ffi->pdf_document_builder_a4_page($this->getHandle(), FFI::addr($err));
        return $this->openPage($page, $err, 'a4Page', $fill);
    }

    /**
     * Open a US Letter page; see {@see a4Page()}.
     *
     * @param (callable(PageBuilder): mixed)|null $fill
     */
    public function letterPage(?callable $fill = null): self|PageBuilder
    {
        $ffi = Native::ffi();
        $err = Native::err();
        $page = $ffi->pdf_document_builder_letter_page($this->getHandle(), FFI::addr($err));
        return $this->openPage($page, $err, 'letterPage', $fill);
    }

    /**
     * Open a page of `$width` x `$height` points; see {@see a4Page()}.
     *
     * @param (callable(PageBuilder): mixed)|null $fill
     */
    public function page(float $width, float $height, ?callable $fill = null): self|PageBuilder
    {
        $ffi = Native::ffi();
        $err = Native::err();
        $page = $ffi->pdf_document_builder_page($this->getHandle(), $width, $height, FFI::addr($err));
        return $this->openPage($page, $err, 'page', $fill);
    }

    /** @return string the PDF's bytes */
    public function build(): string
    {
        $ffi = Native::ffi();
        $len = $ffi->new('uintptr_t');
        $err = Native::err();
        $ptr = $ffi->pdf_document_builder_build($this->getHandle(), FFI::addr($len), FFI::addr($err));
        return Native::takeBytes($ptr, (int) $len->cdata, $err, 'build');
    }

    /** Write the PDF to `$path`. */
    public function save(string $path): void
    {
        $this->status('save', fn(FFI $ffi, CData $h, CData $e): int
            => $ffi->pdf_document_builder_save($h, Native::text($path), $e));
    }

    /** Write the PDF encrypted (AES-256) to `$path`. */
    public function saveEncrypted(string $path, string $userPassword, string $ownerPassword): void
    {
        $this->status('saveEncrypted', fn(FFI $ffi, CData $h, CData $e): int
            => $ffi->pdf_document_builder_save_encrypted($h, Native::text($path), Native::text($userPassword), Native::text($ownerPassword), $e));
    }

    /** @return string the encrypted PDF's bytes */
    public function toBytesEncrypted(string $userPassword, string $ownerPassword): string
    {
        $ffi = Native::ffi();
        $len = $ffi->new('uintptr_t');
        $err = Native::err();
        $ptr = $ffi->pdf_document_builder_to_bytes_encrypted(
            $this->getHandle(),
            Native::text($userPassword),
            Native::text($ownerPassword),
            FFI::addr($len),
            FFI::addr($err),
        );
        return Native::takeBytes($ptr, (int) $len->cdata, $err, 'toBytesEncrypted');
    }

    public function isOpen(): bool
    {
        return $this->handle !== null;
    }

    /** Free the builder. Idempotent. */
    public function close(): void
    {
        if ($this->handle !== null) {
            $ffi = Native::ffi();
            $ffi->pdf_document_builder_free($this->handle);
            $this->handle = null;
        }
    }

    /** Not copyable: a copy would free the same native handle again. */
    private function __clone() {}

    public function __destruct()
    {
        $this->close();
    }

    /** @param callable(FFI, CData, CData): int $call */
    private function status(string $op, callable $call): self
    {
        $err = Native::err();
        $rc = $call(Native::ffi(), $this->getHandle(), FFI::addr($err));
        Native::check($err, $op, $rc !== 0);
        return $this;
    }

    /** @param (callable(PageBuilder): mixed)|null $fill */
    private function openPage(?CData $handle, CData $err, string $op, ?callable $fill): self|PageBuilder
    {
        Native::check($err, $op, Native::isNull($handle));
        $page = new PageBuilder($handle, $this);
        if ($fill === null) {
            return $page;
        }
        try {
            $fill($page);
            if ($page->isOpen()) {
                $page->done();
            }
        } finally {
            $page->close();
        }
        return $this;
    }
}
