<?php

/*
 * Copyright 2025-2027 Yury Fedoseev and pdf_oxide contributors.
 * Licensed under MIT OR Apache-2.0.
 */

declare(strict_types=1);

namespace PdfOxide\Tests\Integration;

use PdfOxide\PdfDocument;

/**
 * Smoke tests for {@see \PdfOxide\PdfPage}, mirroring
 * `java/src/test/java/fyi/oxide/pdf/PdfPageTest.java`.
 */
final class PdfPageTest extends IntegrationTestCase
{
    public function testPageAccessAndIndex(): void
    {
        $doc = PdfDocument::open($this->fixture('simple.pdf'));
        try {
            $page = $doc->page(0);
            $this->assertSame(0, $page->index());
            $this->assertSame($doc, $page->parent());
        } finally {
            $doc->close();
        }
    }

    public function testThePageReadsItsBoxesFromTheDocument(): void
    {
        $doc = PdfDocument::open($this->fixture('simple.pdf'));
        try {
            $page = $doc->page(0);
            self::assertSame($doc->mediaBox(0), $page->mediaBox());
            self::assertSame($doc->cropBox(0), $page->cropBox());
            self::assertSame($doc->artBox(0), $page->artBox());
            self::assertSame($doc->bleedBox(0), $page->bleedBox());
            self::assertSame($doc->trimBox(0), $page->trimBox());
        } finally {
            $doc->close();
        }
    }

    public function testPageTextDelegatesToDocument(): void
    {
        $doc = PdfDocument::open($this->fixture('simple.pdf'));
        try {
            $page = $doc->page(0);
            $this->assertSame($doc->extractText(0), $page->text());
        } finally {
            $doc->close();
        }
    }

    public function testOutOfRangeIndexThrows(): void
    {
        $doc = PdfDocument::open($this->fixture('simple.pdf'));
        try {
            $this->expectException(\OutOfRangeException::class);
            $doc->page(9999);
        } finally {
            $doc->close();
        }
    }
}
