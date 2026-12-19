<?php

/*
 * Copyright 2025-2026 Yury Fedoseev and pdf_oxide contributors.
 * Licensed under MIT OR Apache-2.0.
 */

declare(strict_types=1);

namespace PdfOxide\Tests\Integration;

use PdfOxide\PdfDocument;

/**
 * The images a page paints are listed with their size and placement without
 * decoding them. Surface only: the reading is tested in Rust.
 */
final class PageImageHandlesTest extends IntegrationTestCase
{
    public function testPageImageHandlesListThePaintedImages(): void
    {
        $doc = PdfDocument::open(__DIR__ . '/../../../tests/fixtures/image_placements.pdf');
        try {
            $got = $doc->pageImageHandles(0);
            $this->assertCount(3, $got);
            $first = $got[0];
            $this->assertSame(16, $first['width']);
            $this->assertSame(16, $first['height']);
            $this->assertSame('DeviceGray', $first['color_space']);
            $this->assertSame(8, $first['bits_per_component']);
            $this->assertSame([200.0, 0.0, 0.0, 100.0, 50.0, 60.0], $first['matrix']);
            $this->assertSame(['x' => 50.0, 'y' => 60.0, 'width' => 200.0, 'height' => 100.0], $first['bbox']);
            $this->assertSame(90, $got[1]['rotation']);
            $this->assertFalse($first['inline']);
            $this->assertTrue($got[2]['inline']);
            $this->expectException(\Throwable::class);
            $doc->pageImageHandles(9);
        } finally {
            $doc->close();
        }
    }
}
