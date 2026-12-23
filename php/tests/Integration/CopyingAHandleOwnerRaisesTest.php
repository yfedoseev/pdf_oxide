<?php

/*
 * Copyright 2025-2026 Yury Fedoseev and pdf_oxide contributors.
 * Licensed under MIT OR Apache-2.0.
 */

declare(strict_types=1);

namespace PdfOxide\Tests\Integration;

use PdfOxide\DocumentBuilder;
use PdfOxide\DocumentEditor;
use PdfOxide\Pdf;
use PdfOxide\PdfDocument;

/** Copying an object that owns a native handle raises and leaves it usable. */
final class CopyingAHandleOwnerRaisesTest extends IntegrationTestCase
{
    public function testTheOriginalStillWorksAfterARefusedCopy(): void
    {
        $pdf = Pdf::fromText('only one owner');
        $bytes = $pdf->save();
        $doc = PdfDocument::openBytes($bytes);
        $builder = DocumentBuilder::create();
        $editor = DocumentEditor::open($this->fixture('simple.pdf'));
        foreach ([$pdf, $doc, $builder, $editor] as $owner) {
            try {
                $copy = self::copy($owner);
                self::fail($copy::class . ' was copied');
            } catch (\Error $e) {
                self::assertStringContainsString('__clone', $e->getMessage());
            }
        }
        gc_collect_cycles();
        self::assertStringContainsString('only one owner', $doc->extractText(0));
        foreach ([$pdf, $doc, $builder, $editor] as $owner) {
            $owner->close();
        }
    }

    private static function copy(object $owner): object
    {
        return clone $owner;
    }
}
