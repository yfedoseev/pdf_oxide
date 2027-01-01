<?php

/*
 * Copyright 2025-2027 Yury Fedoseev and pdf_oxide contributors.
 * Licensed under MIT OR Apache-2.0.
 */

declare(strict_types=1);

namespace PdfOxide;

use PdfOxide\FFI\FunctionBindings;

/**
 * A page within a {@see PdfDocument}, identified by its 0-based page
 * index.
 *
 * Mirrors `fyi.oxide.pdf.PdfPage`. {@code PdfPage} is a lightweight
 * view — it holds no native handle of its own; it borrows from its
 * parent. Calls on a closed parent document throw
 * {@see \PdfOxide\Exceptions\InvalidStateException}.
 *
 * Construct via {@see PdfDocument::page()} or {@see PdfDocument::pages()}.
 */
final class PdfPage
{
    private readonly FunctionBindings $bindings;

    /**
     * @internal package-private — call via {@see PdfDocument::page()}.
     */
    public function __construct(
        private readonly PdfDocument $parent,
        private readonly int $index,
    ) {
        $this->bindings = new FunctionBindings();
    }

    public function parent(): PdfDocument
    {
        return $this->parent;
    }

    public function index(): int
    {
        return $this->index;
    }

    /**
     * Extract this page's text. Equivalent to
     * {@see PdfDocument::extractText()} on the parent.
     */
    public function text(): string
    {
        return $this->parent->extractText($this->index);
    }

    /**
     * Auto-routed extraction for this page. Equivalent to
     * {@see PdfDocument::extractTextAuto()} on the parent.
     */
    public function textAuto(): string
    {
        return $this->parent->extractTextAuto($this->index);
    }

    /** Per-page Markdown conversion. */
    /**
     * This page's words in reading order. Equivalent to
     * {@see PdfDocument::words()} on the parent.
     *
     * @return list<PdfWord>
     */
    public function words(): array
    {
        return $this->parent->words($this->index);
    }

    public function toMarkdown(): string
    {
        return MarkdownConverter::toMarkdown($this->parent, $this->index);
    }

    /** Per-page HTML conversion. */
    public function toHtml(): string
    {
        return MarkdownConverter::toHtml($this->parent, $this->index);
    }

    /**
     * This page's /MediaBox; see {@see PdfDocument::mediaBox()}.
     *
     * @return array{x: float, y: float, width: float, height: float}
     */
    public function mediaBox(): array
    {
        return $this->parent->mediaBox($this->index);
    }

    /** @return array{x: float, y: float, width: float, height: float} */
    public function cropBox(): array
    {
        return $this->parent->cropBox($this->index);
    }

    /** @return array{x: float, y: float, width: float, height: float} */
    public function artBox(): array
    {
        return $this->parent->artBox($this->index);
    }

    /** @return array{x: float, y: float, width: float, height: float} */
    public function bleedBox(): array
    {
        return $this->parent->bleedBox($this->index);
    }

    /** @return array{x: float, y: float, width: float, height: float} */
    public function trimBox(): array
    {
        return $this->parent->trimBox($this->index);
    }

    public function __toString(): string
    {
        return "PdfPage[index={$this->index}]";
    }
}
