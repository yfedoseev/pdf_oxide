<?php

/*
 * Copyright 2025-2027 Yury Fedoseev and pdf_oxide contributors.
 * Licensed under MIT OR Apache-2.0.
 */

declare(strict_types=1);

namespace PdfOxide\Tests\Integration;

use PdfOxide\DocumentInfo;
use PdfOxide\Exceptions\InvalidStateException;
use PdfOxide\Exceptions\IoException;
use PdfOxide\Pdf;
use PdfOxide\PdfDocument;

/**
 * Smoke tests for {@see PdfDocument}, mirroring
 * `java/src/test/java/fyi/oxide/pdf/PdfDocumentTest.java`.
 */
final class PdfDocumentTest extends IntegrationTestCase
{
    public function testOpenAndCloseSimplePdf(): void
    {
        $doc = PdfDocument::open($this->fixture('simple.pdf'));
        try {
            $this->assertTrue($doc->isOpen());
            $this->assertGreaterThan(0, $doc->pageCount());
        } finally {
            $doc->close();
        }
    }

    public function testCloseIsIdempotent(): void
    {
        $doc = PdfDocument::open($this->fixture('simple.pdf'));
        $this->assertTrue($doc->isOpen());
        $doc->close();
        $this->assertFalse($doc->isOpen());
        // Second + third close: no exception, no crash.
        $doc->close();
        $doc->close();
        $this->assertFalse($doc->isOpen());
    }

    public function testOperationsOnClosedHandleThrowInvalidState(): void
    {
        $doc = PdfDocument::open($this->fixture('simple.pdf'));
        $doc->close();
        $this->expectException(InvalidStateException::class);
        $doc->pageCount();
    }

    public function testDocumentInfoExposesTheInfoDictionary(): void
    {
        $doc = PdfDocument::open($this->fixture('simple.pdf'));
        try {
            $info = $doc->documentInfo();
            $this->assertInstanceOf(DocumentInfo::class, $info);
            $this->assertSame(
                ['title', 'author', 'subject', 'keywords', 'creator', 'producer', 'creationDate', 'modificationDate'],
                array_keys(get_object_vars($info)),
            );
        } finally {
            $doc->close();
        }
    }

    public function testViewerSettingsReadTheCatalogEntries(): void
    {
        $doc = PdfDocument::open($this->fixture('viewer_settings_open_action.pdf'));
        try {
            $settings = $doc->viewerSettings();
            $this->assertSame('UseOutlines', $settings['page_mode']);
            $this->assertSame('TwoColumnLeft', $settings['page_layout']);
            $this->assertTrue($settings['preferences']['hide_toolbar']);
            $this->assertTrue($settings['preferences']['right_to_left']);
        } finally {
            $doc->close();
        }
    }

    public function testOpenActionIsTheDestinationTheDocumentOpensAt(): void
    {
        $doc = PdfDocument::open($this->fixture('viewer_settings_open_action.pdf'));
        try {
            // Key order is not part of the JSON object, so compare as maps.
            $this->assertEquals(
                ['kind' => 'destination', 'destination' => ['type' => 'explicit', 'page' => 0, 'fit' => 'Fit', 'params' => []]],
                $doc->openAction(),
            );
        } finally {
            $doc->close();
        }
        $plain = PdfDocument::open($this->fixture('simple.pdf'));
        try {
            $this->assertNull($plain->openAction());
        } finally {
            $plain->close();
        }
    }

    public function testNonexistentFileThrowsIoException(): void
    {
        $this->expectException(IoException::class);
        PdfDocument::open('/tmp/__pdf_oxide_does_not_exist__.pdf');
    }

    public function testExtractTextReturnsString(): void
    {
        $doc = PdfDocument::open($this->fixture('simple.pdf'));
        try {
            $text = $doc->extractText(0);
            $this->assertIsString($text);
        } finally {
            $doc->close();
        }
    }

    public function testExtractTextAutoGracefulFallback(): void
    {
        // v0.3.51 contract: extractTextAuto must NEVER throw on the
        // graceful-fallback path; returns whatever text is recoverable.
        $doc = PdfDocument::open($this->fixture('simple.pdf'));
        try {
            $text = $doc->extractTextAuto(0);
            $this->assertIsString($text);
        } finally {
            $doc->close();
        }
    }

    public function testVersionReturnsMajorMinor(): void
    {
        $doc = PdfDocument::open($this->fixture('simple.pdf'));
        try {
            $v = $doc->version();
            $this->assertArrayHasKey('major', $v);
            $this->assertArrayHasKey('minor', $v);
        } finally {
            $doc->close();
        }
    }

    public function testPageIteration(): void
    {
        $doc = PdfDocument::open($this->fixture('simple.pdf'));
        try {
            $pages = $doc->pages();
            $this->assertSameSize(range(0, $doc->pageCount() - 1), $pages);
            $i = 0;
            foreach ($doc->pagesIter() as $idx => $p) {
                $this->assertSame($i, $idx);
                $this->assertSame($i, $p->index());
                ++$i;
            }
        } finally {
            $doc->close();
        }
    }

    public function testStaticExtractTextOnce(): void
    {
        $text = PdfDocument::extractTextOnce($this->fixture('simple.pdf'));
        $this->assertIsString($text);
    }

    public function testPrepareSearchThenSearchFindsTerm(): void
    {
        $pdf = Pdf::fromText('PREPAREDMARKER');
        $bytes = $pdf->save();
        $pdf->close();
        $doc = PdfDocument::openBytes($bytes);
        try {
            $doc->prepareSearch();
            $matches = $doc->search('PREPAREDMARKER');
            $this->assertNotEmpty($matches);
        } finally {
            $doc->close();
        }
    }

    public function testClearSearchIndexThenSearchStillFindsTerm(): void
    {
        $pdf = Pdf::fromText('CLEAREDMARKER');
        $bytes = $pdf->save();
        $pdf->close();
        $doc = PdfDocument::openBytes($bytes);
        try {
            $doc->prepareSearch();
            $doc->clearSearchIndex();
            $matches = $doc->search('CLEAREDMARKER');
            $this->assertNotEmpty($matches);
        } finally {
            $doc->close();
        }
    }

    public function testRenderReturnsNonEmptyValidPng(): void
    {
        $doc = PdfDocument::open($this->fixture('simple.pdf'));
        try {
            $png = $doc->render(0, 72);
            $this->assertNotSame('', $png);
            $this->assertSame("\x89PNG\r\n\x1a\n", substr($png, 0, 8));
        } finally {
            $doc->close();
        }
    }

    public function testRenderWithLayersReturnsNonEmptyValidImage(): void
    {
        $doc = PdfDocument::open($this->fixture('simple.pdf'));
        try {
            $png = $doc->renderWithLayers(0, dpi: 72);
            $this->assertNotSame('', $png);
            $this->assertSame("\x89PNG\r\n\x1a\n", substr($png, 0, 8));
        } finally {
            $doc->close();
        }
    }

    public function testOpeningFromBytesWritesNoTemporaryFile(): void
    {
        $bytes = file_get_contents($this->fixture('hello_structure.pdf'));
        $before = glob(sys_get_temp_dir() . '/pdf_oxide_*') ?: [];
        $doc = PdfDocument::openBytes($bytes);
        try {
            $this->assertGreaterThanOrEqual(1, $doc->pageCount());
            $this->assertSame($before, glob(sys_get_temp_dir() . '/pdf_oxide_*') ?: []);
        } finally {
            $doc->close();
        }
    }

    public function testOpeningGarbageBytesIsAParseError(): void
    {
        $this->expectException(\PdfOxide\Exceptions\ParseException::class);
        PdfDocument::openBytes('this is not a pdf');
    }
}
