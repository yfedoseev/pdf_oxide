<?php

/*
 * Copyright 2025-2027 Yury Fedoseev and pdf_oxide contributors.
 * Licensed under MIT OR Apache-2.0.
 */

declare(strict_types=1);

namespace PdfOxide\Tests\Integration;

use PdfOxide\PdfDocument;

/**
 * The document and page reads, the conversion options, the content-stream
 * text order and the declared font metrics are reachable from PHP. Surface
 * only: each method exists, answers in its shape on the shared synthetic
 * fixture, and one value round-trips; semantics are tested in Rust.
 */
final class ReadsOptionsAndTextOrderTest extends IntegrationTestCase
{
    private function shape(mixed $v): string
    {
        if ($v === null) {
            return 'null';
        }
        if (is_array($v)) {
            return array_is_list($v) ? 'array' : 'object';
        }
        if (is_int($v) || is_float($v)) {
            return 'number';
        }
        return is_string($v) ? 'string' : 'other';
    }

    private function withDoc(callable $body): void
    {
        $doc = PdfDocument::open($this->fixture('read_surface.pdf'));
        try {
            $body($doc);
        } finally {
            $doc->close();
        }
    }

    public function testEveryDocumentAndPageReadAnswersInItsShape(): void
    {
        $this->withDoc(function (PdfDocument $doc): void {
            $documentReads = [
                'effectiveMetadata' => 'object', 'fileIdentifier' => 'array', 'optionalContent' => 'null',
                'documentAdditionalActions' => 'array', 'signatureFieldConstraints' => 'array',
                'pdfExtensions' => 'array', 'collectionItems' => 'array', 'alternatePresentations' => 'array',
                'relatedFiles' => 'array', 'documentJavascript' => 'array', 'webCapture' => 'null',
                'associatedFiles' => 'array',
            ];
            foreach ($documentReads as $name => $want) {
                $this->assertSame($want, $this->shape($doc->$name()), $name);
            }
            $pageReads = [
                'pageXmpMetadata' => 'null', 'pageThumbnail' => 'null', 'pageTransition' => 'object',
                'pageUserUnit' => 'number', 'pageTabOrder' => 'string', 'pageDisplayDuration' => 'number',
                'pageLastModified' => 'object', 'pageFontDescriptors' => 'array', 'pageViewports' => 'array',
                'separationInfo' => 'null', 'pageBoxColorInfo' => 'null', 'pageAdditionalActions' => 'array',
                'threeD' => 'array', 'richMedia' => 'array', 'associatedFiles' => 'array', 'pieceInfo' => 'array',
            ];
            foreach ($pageReads as $name => $want) {
                $this->assertSame($want, $this->shape($doc->$name(0)), $name);
            }
            $this->assertSame('Intro', $doc->nameTree('Dests')[0]['name']);
            $this->assertNull($doc->structureElementById('no-such-id'));
            $this->assertSame('SyntheticApp', $doc->pieceInfo()[0]['application']);
            $this->expectException(\Throwable::class);
            $doc->nameTree('NoSuchTree');
        });
    }

    public function testTheReadsRoundTripTheFixtureValues(): void
    {
        $this->withDoc(function (PdfDocument $doc): void {
            $this->assertSame('Read surface', $doc->effectiveMetadata()['title']);
            $this->assertEquals(2.0, $doc->pageUserUnit(0));
            $this->assertSame('Structure', $doc->pageTabOrder(0));
        });
    }

    public function testTheConversionsTakeOptionsAndRefuseAnUnknownOne(): void
    {
        $this->withDoc(function (PdfDocument $doc): void {
            $off = ['include_artifacts' => false];
            $this->assertStringContainsString('Running header', $doc->toPlainTextWithOptions(0, []));
            foreach ([
                $doc->toMarkdownWithOptions(0, $off), $doc->toHtmlWithOptions(0, $off),
                $doc->toPlainTextWithOptions(0, $off), $doc->toMarkdownAllWithOptions($off),
                $doc->toHtmlAllWithOptions($off), $doc->toPlainTextAllWithOptions($off),
            ] as $out) {
                $this->assertStringNotContainsString('Running header', $out);
                $this->assertStringContainsString('Ledger', $out);
            }
            $this->expectException(\Throwable::class);
            $doc->toHtmlWithOptions(0, ['include_artefacts' => false]);
        });
    }

    public function testSpansAndCharsComeInContentStreamOrderWithTheirMetrics(): void
    {
        $this->withDoc(function (PdfDocument $doc): void {
            $spans = $doc->spans(0, 'content_stream');
            $drawn = array_values(array_filter(
                array_column($spans, 'text'),
                fn($t) => in_array($t, ['tail', 'Title', 'Bo', 'dy'], true),
            ));
            $this->assertSame(['tail', 'Title', 'Bo', 'dy'], $drawn);
            $sequences = array_column($spans, 'sequence');
            $sorted = $sequences;
            sort($sorted);
            $this->assertSame($sorted, $sequences);
            $chars = array_column($doc->chars(0, 'content_stream'), 'sequence');
            $sortedChars = $chars;
            sort($sortedChars);
            $this->assertSame($sortedChars, $chars);
            $l = array_values(array_filter($doc->chars(0), fn($c) => $c['char'] === ord('L')))[0];
            $this->assertEqualsWithDelta(0.8, $l['font_ascent'], 1e-4);
            $this->assertEqualsWithDelta(-0.2, $l['font_descent'], 1e-4);
            $this->assertGreaterThan(0, $l['rendered_advance']);
            $this->assertCount(6, $l['matrix']);
            $this->assertCount(3, $l['color']);
            foreach ($l['color'] as $v) {
                $this->assertGreaterThanOrEqual(0, $v);
                $this->assertLessThanOrEqual(1, $v);
            }
            $this->assertTrue($l['stroke_color'] === null || count($l['stroke_color']) === 3);
            $this->assertGreaterThanOrEqual(0, $l['render_mode']);
            $this->assertLessThanOrEqual(7, $l['render_mode']);
            $this->expectException(\InvalidArgumentException::class);
            $doc->chars(0, 'column_aware');
        });
    }

    public function testCharsAreReadWithoutToUnicodeWhenAsked(): void
    {
        $doc = PdfDocument::open($this->fixture('to_unicode_one_letter_off.pdf'));
        try {
            $read = static fn (bool $useToUnicode): string => implode('', array_map(
                static fn (array $c): string => mb_chr($c['char']),
                $doc->chars(0, useToUnicode: $useToUnicode),
            ));
            $this->assertSame('tbu', $read(true));
            $this->assertSame('sat', $read(false));
        } finally {
            $doc->close();
        }
    }
}
