<?php

/*
 * Copyright 2025-2026 Yury Fedoseev and pdf_oxide contributors.
 * Licensed under MIT OR Apache-2.0.
 */

declare(strict_types=1);

namespace PdfOxide\Tests\Integration;

use PdfOxide\DocumentBuilder;
use PdfOxide\Exceptions\PdfException;
use PdfOxide\Exceptions\ValidationException;
use PdfOxide\PageBuilder;
use PdfOxide\Pdf;
use PdfOxide\PdfDocument;

/**
 * Arguments the C ABI would read past or truncate are refused before the
 * native call: a radio button that is not a five-element list, a page index or
 * count outside the C type's range. A JSON list the library returns that does
 * not decode fails as a PdfException with its operation.
 */
final class BuilderAndReadArgumentsAreCheckedTest extends IntegrationTestCase
{
    /** Decoded JSON, typed as nothing in particular, to pass a malformed argument. */
    private static function untyped(string $json): mixed
    {
        return json_decode($json, true, 512, JSON_THROW_ON_ERROR);
    }

    private static function doc(): PdfDocument
    {
        $pdf = Pdf::fromMarkdown("# Alpha\n\nBravo.\n");
        try {
            return PdfDocument::openBytes($pdf->save());
        } finally {
            $pdf->close();
        }
    }

    public function testARadioButtonThatIsNotAFiveElementListIsRefused(): void
    {
        $b = DocumentBuilder::create();
        $pg = $b->a4Page();
        self::assertInstanceOf(PageBuilder::class, $pg);
        $malformed = self::untyped(
            '[[["a",10,10,20,20],["b",40,10]], [{"v":"a","x":1,"y":1,"w":1,"h":1}], [["a",1,1,1,1,1]], ["a"]]'
        );
        try {
            foreach ($malformed as $buttons) {
                try {
                    $pg->radioGroup('g', $buttons);
                    self::fail('a malformed radio button was accepted: ' . json_encode($buttons));
                } catch (ValidationException) {
                    // Refused before the library reads count x five values.
                }
            }
            $pg->radioGroup('ok', [['a', 10, 10, 20, 20], ['b', 40, 10, 20, 20]], 'a');
        } finally {
            $pg->close();
            $b->close();
        }
    }

    public function testAPageIndexOutsideTheCRangeIsRefused(): void
    {
        $doc = self::doc();
        try {
            foreach ([1 << 32, -1, (1 << 31)] as $page) {
                foreach (['mediaBox', 'trimBox', 'textLines', 'paths', 'tables', 'fonts', 'annotations'] as $read) {
                    try {
                        $doc->{$read}($page);
                        self::fail("{$read}({$page}) was accepted");
                    } catch (ValidationException) {
                        // Refused, not truncated to another page.
                        $this->addToAssertionCount(1);
                    }
                }
            }
        } finally {
            $doc->close();
        }
    }

    public function testACountOutsideTheCRangeIsRefused(): void
    {
        $b = DocumentBuilder::create();
        $pg = $b->a4Page();
        self::assertInstanceOf(PageBuilder::class, $pg);
        try {
            $refused = 0;
            foreach ([
                fn() => $b->namedDestination('d', -1),
                fn() => $pg->linkPage(-1),
                fn() => $pg->columns(1 << 32, 1, 'x'),
                fn() => $pg->streamingTable(['a'], [10], ['left'], true, null, 'sample', -1),
                fn() => $pg->streamingTable(['a'], [10], ['left'], true, null, 'fixed', 0, 0.0, 0.0, -2),
            ] as $call) {
                try {
                    $call();
                } catch (ValidationException) {
                    $refused++;
                }
            }
            self::assertSame(5, $refused);
            $table = $pg->streamingTable(['a'], [10], ['left']);
            self::assertNotSame($pg, $table);
            foreach ([fn() => $table->setBatchSize(-1), fn() => $table->pushRow(['x'], [-1])] as $call) {
                try {
                    $call();
                    self::fail('a negative count was accepted');
                } catch (ValidationException) {
                }
            }
        } finally {
            $pg->close();
            $b->close();
        }
    }

    public function testAListTheLibraryReturnsThatDoesNotDecodeIsAPdfException(): void
    {
        $decode = \Closure::bind(
            static fn(string $json, string $op): array => PdfDocument::decodeList($json, $op),
            null,
            PdfDocument::class,
        );
        foreach (['not json', '"a string"'] as $json) {
            try {
                $decode($json, 'fonts');
                self::fail('undecodable JSON was accepted');
            } catch (PdfException $e) {
                self::assertSame('fonts', $e->getContext()['op'] ?? null);
            }
        }
    }
}
