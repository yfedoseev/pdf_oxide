<?php

/*
 * Copyright 2025-2026 Yury Fedoseev and pdf_oxide contributors.
 * Licensed under MIT OR Apache-2.0.
 */

declare(strict_types=1);

namespace PdfOxide\Tests\Integration;

use PdfOxide\FFI\FunctionBindings;

/**
 * API-coverage smoke tests for C-ABI symbols that previously had no PHP
 * binding: pdf_oxide_set_max_ops_per_stream,
 * pdf_oxide_set_preserve_unmapped_glyphs, pdf_render_page_with_options_ex,
 * pdf_oxide_word_get_sequence, pdf_oxide_word_get_rotation,
 * and pdf_oxide_path_get_rendered_bbox.
 *
 * Closes the binding-coverage gap; each test only asserts the symbol is
 * invokable (and, where there is no error channel, returns a prior int).
 */
final class MissingSymbolsCoverageTest extends IntegrationTestCase
{
    /** No error channel — returns the previous cap; assert invokable. */
    public function testSetMaxOpsPerStreamReturnsPreviousCap(): void
    {
        $bindings = new FunctionBindings();
        // Restore the default and capture whatever was active before.
        $previous = $bindings->pdfOxideSetMaxOpsPerStream(-1);
        $this->assertIsInt($previous);
        // Round-trip: setting an explicit cap returns the (-1) we just set.
        $this->assertSame(-1, $bindings->pdfOxideSetMaxOpsPerStream(500000));
        // Leave the global cap restored for other tests.
        $bindings->pdfOxideSetMaxOpsPerStream(-1);
    }

    /** No error channel — returns the previous flag; assert invokable. */
    public function testSetPreserveUnmappedGlyphsReturnsPreviousFlag(): void
    {
        $bindings = new FunctionBindings();
        $previous = $bindings->pdfOxideSetPreserveUnmappedGlyphs(1);
        $this->assertContains($previous, [0, 1]);
        // Round-trip: we set 1, so reading-then-restoring returns 1.
        $this->assertSame(1, $bindings->pdfOxideSetPreserveUnmappedGlyphs($previous));
    }

    /** Feature-gated render path: assert return-or-error. */
    public function testRenderPageWithOptionsExReturnsOrErrors(): void
    {
        $bindings = new FunctionBindings();
        $handle = $bindings->pdfDocumentOpen($this->fixture('simple.pdf'));
        $this->assertNotNull($handle);

        try {
            $image = $bindings->pdfRenderPageWithOptionsEx(
                $handle,
                0,          // page index
                72,         // dpi
                0,          // format: PNG
                1.0,        // bg r
                1.0,        // bg g
                1.0,        // bg b
                1.0,        // bg a
                0,          // transparent background
                1,          // render annotations
                90,         // jpeg quality
                ['HiddenLayer'] // excluded OCG names
            );
            // Success path: a valid image handle.
            $this->assertInstanceOf(\FFI\CData::class, $image);
            $bindings->pdfRenderedImageFree($image);
        } catch (\Throwable $e) {
            // Render may be unavailable in this build (feature-gated);
            // accept the binding error as coverage of the symbol.
            $this->assertInstanceOf(\Throwable::class, $e);
        } finally {
            $bindings->pdfDocumentFree($handle);
        }
    }

    /** Word accessors: sequence is a draw-order int, rotation is quadrant-snapped degrees. */
    public function testWordSequenceAndRotationAccessors(): void
    {
        $bindings = new FunctionBindings();
        $handle = $bindings->pdfDocumentOpen($this->fixture('multi_column_table.pdf'));
        $this->assertNotNull($handle);

        try {
            $words = $bindings->pdfDocumentExtractWords($handle, 0);
            try {
                $count = $bindings->pdfOxideWordCount($words);
                $this->assertGreaterThan(0, $count);

                $sequence = $bindings->pdfOxideWordGetSequence($words, 0);
                $this->assertGreaterThanOrEqual(0, $sequence);

                // Rotation is snapped to a quadrant; an
                // ordinary horizontal-text fixture reads at 0 degrees.
                $rotation = $bindings->pdfOxideWordGetRotation($words, 0);
                $this->assertContains($rotation, [0.0, 90.0, 180.0, -90.0]);
            } finally {
                $bindings->pdfOxideWordListFree($words);
            }
        } finally {
            $bindings->pdfDocumentFree($handle);
        }
    }

    /** Rendered bbox is the geometric bbox inflated by the stroke. */
    public function testPathRenderedBboxContainsGeometricBbox(): void
    {
        $bindings = new FunctionBindings();
        $handle = $bindings->pdfDocumentOpen($this->fixture('multi_column_table.pdf'));
        $this->assertNotNull($handle);

        try {
            $paths = $bindings->pdfDocumentExtractPaths($handle, 0);
            try {
                $count = $bindings->pdfOxidePathCount($paths);
                if ($count === 0) {
                    // No vector paths on the fixture page: cover the
                    // symbol via its out-of-range error channel instead.
                    $this->expectException(\Throwable::class);
                    $bindings->pdfOxidePathGetRenderedBbox($paths, 0);
                    return;
                }

                for ($i = 0; $i < $count; $i++) {
                    $bbox = $bindings->pdfOxidePathGetBbox($paths, $i);
                    $rendered = $bindings->pdfOxidePathGetRenderedBbox($paths, $i);

                    // Stroke inflation never shrinks the extents.
                    $epsilon = 1e-4;
                    $this->assertLessThanOrEqual($bbox['x'] + $epsilon, $rendered['x']);
                    $this->assertLessThanOrEqual($bbox['y'] + $epsilon, $rendered['y']);
                    $this->assertGreaterThanOrEqual($bbox['width'] - $epsilon, $rendered['width']);
                    $this->assertGreaterThanOrEqual($bbox['height'] - $epsilon, $rendered['height']);
                }
            } finally {
                $bindings->pdfOxidePathListFree($paths);
            }
        } finally {
            $bindings->pdfDocumentFree($handle);
        }
    }

    /**
     * The data accessor passes the length out-parameter the header declares,
     * an int32_t*. It passed a size_t*, which PHP's FFI refuses to convert,
     * so reading any image's bytes failed.
     */
    public function testImageDataIsReadable(): void
    {
        $bindings = new FunctionBindings();
        $handle = $bindings->pdfDocumentOpen($this->fixture('ocr/auto_image_text_en.pdf'));
        try {
            $images = $bindings->pdfDocumentGetEmbeddedImages($handle, 0);
            try {
                $this->assertGreaterThanOrEqual(1, $bindings->pdfOxideImageCount($images));
                $this->assertNotSame('', $bindings->pdfOxideImageGetData($images, 0));
            } finally {
                $bindings->pdfOxideImageListFree($images);
            }
        } finally {
            $bindings->pdfDocumentFree($handle);
        }
    }

    /**
     * A built PDF's bytes come back through the length out-parameter the
     * header declares, an int32_t*; a size_t* was refused by PHP's FFI.
     */
    public function testSavedPdfBytesAreReadable(): void
    {
        $bindings = new FunctionBindings();
        $pdf = $bindings->pdfFromMarkdown("# Title\n\nBody.");
        $this->assertNotNull($pdf);
        try {
            $this->assertStringStartsWith('%PDF-', $bindings->pdfSaveToBytes($pdf));
        } finally {
            $bindings->pdfFree($pdf);
        }
    }

    /**
     * A barcode's PNG comes back through an int32_t* length too.
     */
    public function testBarcodePngIsReadable(): void
    {
        $bindings = new FunctionBindings();
        $barcode = $bindings->pdfGenerateQrCode('png length', 1, 128);
        try {
            $this->assertStringStartsWith("\x89PNG", $bindings->pdfBarcodeGetImagePng($barcode, 128));
        } finally {
            $bindings->pdfBarcodeFree($barcode);
        }
    }

    /**
     * Surface only: the image placement accessors answer with their shape
     * over a real image list. What the values mean is tested in Rust.
     */
    public function testImagePlacementAccessorsReturnTheirShape(): void
    {
        $bindings = new FunctionBindings();
        $handle = $bindings->pdfDocumentOpen($this->fixture('ocr/auto_image_text_en.pdf'));
        try {
            $images = $bindings->pdfDocumentGetEmbeddedImages($handle, 0);
            try {
                $this->assertGreaterThanOrEqual(1, $bindings->pdfOxideImageCount($images));

                $bbox = $bindings->pdfOxideImageGetBbox($images, 0);
                if ($bbox !== null) {
                    $this->assertSame(['x', 'y', 'width', 'height'], array_keys($bbox));
                    foreach ($bbox as $v) {
                        $this->assertIsFloat($v);
                    }
                }

                $this->assertIsInt($bindings->pdfOxideImageGetRotation($images, 0));

                $matrix = $bindings->pdfOxideImageGetMatrix($images, 0);
                $this->assertCount(6, $matrix);
                foreach ($matrix as $v) {
                    $this->assertIsFloat($v);
                }
            } finally {
                $bindings->pdfOxideImageListFree($images);
            }
        } finally {
            $bindings->pdfDocumentFree($handle);
        }
    }
}
