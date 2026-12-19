<?php

/*
 * Copyright 2025-2026 Yury Fedoseev and pdf_oxide contributors.
 * Licensed under MIT OR Apache-2.0.
 */

declare(strict_types=1);

namespace PdfOxide\Tests\Integration;

use PdfOxide\FFI\Bindings\ComplianceBindings;
use PdfOxide\FFI\Bindings\SearchBindings;
use PdfOxide\Pdf;
use PdfOxide\PdfDocument;

/**
 * A search match carries the box of each text run it touches and whether
 * they were measured. Surface only: the measuring is tested in Rust.
 */
final class SearchMatchRunBoxesTest extends IntegrationTestCase
{
    public function testAMatchAcrossTwoLinesHasABoxOnEachLine(): void
    {
        $doc = PdfDocument::openBytes(Pdf::fromText("One Two\nThree Four")->save());
        try {
            $matches = $doc->search('Two Three', true);
            $this->assertCount(1, $matches);
            $match = $matches[0];
            $this->assertCount(2, $match['span_boxes']);
            foreach ($match['span_boxes'] as $box) {
                $this->assertGreaterThan(0.0, $box['width']);
                $this->assertGreaterThanOrEqual($match['bbox']['x'] - 0.01, $box['x']);
                $this->assertLessThanOrEqual(
                    $match['bbox']['x'] + $match['bbox']['width'] + 0.01,
                    $box['x'] + $box['width'],
                );
            }
            $this->assertTrue($match['bbox_from_glyphs']);
        } finally {
            $doc->close();
        }
    }

    public function testTheRunBoxAndPdfXListAccessorsAreBound(): void
    {
        foreach (['pdfOxideSearchResultGetSpanBoxCount', 'pdfOxideSearchResultGetSpanBox', 'pdfOxideSearchResultGetBboxFromGlyphs'] as $m) {
            $this->assertTrue(method_exists(SearchBindings::class, $m), $m);
        }
        foreach (['pdfPdfXWarnings', 'pdfPdfXUncheckedRules'] as $m) {
            $this->assertTrue(method_exists(ComplianceBindings::class, $m), $m);
        }
    }
}
