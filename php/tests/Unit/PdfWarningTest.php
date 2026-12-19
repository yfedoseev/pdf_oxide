<?php

/*
 * Copyright 2025-2026 Yury Fedoseev and pdf_oxide contributors.
 * Licensed under MIT OR Apache-2.0.
 */

declare(strict_types=1);

namespace PdfOxide\Tests\Unit;

use JsonException;
use PdfOxide\PdfWarning;
use PHPUnit\Framework\Attributes\DataProvider;
use PHPUnit\Framework\TestCase;

/**
 * Structured diagnostics as native records.
 *
 * The C ABI hands warnings across as a JSON array because JSON is the right
 * WIRE format — it is the frozen contract, and fields can be added without
 * touching a C signature. It is the wrong API format: returning the string
 * would push the parsing burden onto every PHP application.
 *
 * The release-safety property is the unknown category. Rust's WarningCategory
 * is #[non_exhaustive] and gains variants in minor releases, so `$category` is
 * a plain string rather than a backed enum — a backed enum would throw
 * ValueError on the first unseen token, which is exactly the minor-release
 * crash this issue exists to prevent.
 *
 * Pure-PHP value-object tests — no native lib needed, and they can feed a
 * category that does not exist yet, which is the only way to test the property
 * that matters.
 */
final class PdfWarningTest extends TestCase
{
    /** The one that matters. */
    public function testUnknownWarningCategoryDeserialises(): void
    {
        $raw = json_encode([[
            'category' => 'a_category_from_a_future_release',
            'page' => 3,
            'message' => 'something new happened',
            'spec_section' => '9.9.9',
        ]], JSON_THROW_ON_ERROR);

        $got = PdfWarning::parseList($raw);

        self::assertCount(1, $got);
        self::assertSame('a_category_from_a_future_release', $got[0]->category);
        self::assertSame(3, $got[0]->page);
    }

    public function testReturnsRecordsNotAString(): void
    {
        $raw = json_encode([[
            'category' => 'spec_violation',
            'page' => 0,
            'message' => 'SPEC VIOLATION: No newline after stream keyword',
            'spec_section' => '7.3.8.1',
        ]], JSON_THROW_ON_ERROR);

        $w = PdfWarning::parseList($raw)[0];

        self::assertInstanceOf(PdfWarning::class, $w);
        self::assertSame(PdfWarning::CATEGORY_SPEC_VIOLATION, $w->category);
        self::assertSame(0, $w->page);
        self::assertSame('7.3.8.1', $w->specSection);
    }

    /**
     * null and 0 are different answers: a document-scoped warning (xref
     * recovery, trailer parse) has no page at all, and a non-nullable int would
     * report every one of them as page 0.
     */
    public function testDocumentScopedWarningHasNoPage(): void
    {
        $raw = json_encode([[
            'category' => 'xref_recovery',
            'page' => null,
            'message' => 'Xref table corrupt; reconstructing',
            'spec_section' => null,
        ]], JSON_THROW_ON_ERROR);

        $w = PdfWarning::parseList($raw)[0];

        self::assertNull($w->page);
        self::assertNull($w->specSection);
        self::assertTrue($w->isDocumentScoped());
    }

    /**
     * A clean document is the common case. Every "nothing to report" shape must
     * be an empty array, or callers learn to swallow the exception and stop
     * noticing the real ones.
     */
    #[DataProvider('emptyPayloads')]
    public function testNoWarningsIsNotAnError(string $raw): void
    {
        self::assertSame([], PdfWarning::parseList($raw));
    }

    /** @return iterable<string, array{string}> */
    public static function emptyPayloads(): iterable
    {
        yield 'empty string' => [''];
        yield 'empty array' => ['[]'];
        yield 'null literal' => ['null'];
    }

    /** Forward compatibility in the other direction: new FIELDS are ignored. */
    public function testUnknownFieldsAreIgnored(): void
    {
        $raw = json_encode([[
            'category' => 'font',
            'page' => 1,
            'message' => 'm',
            'spec_section' => null,
            'severity' => 'advisory',
            'introduced_in' => '0.4.0',
        ]], JSON_THROW_ON_ERROR);

        $w = PdfWarning::parseList($raw)[0];

        self::assertSame(PdfWarning::CATEGORY_FONT, $w->category);
        self::assertSame(1, $w->page);
    }

    /**
     * Without this, every permissive case above could be satisfied by a parse
     * that never fails and returns nothing.
     */
    public function testMalformedPayloadThrows(): void
    {
        $this->expectException(JsonException::class);
        PdfWarning::parseList('[{"category":');
    }

    /** A JSON object where an array is required is malformed too. */
    public function testObjectWhereArrayExpectedThrows(): void
    {
        $this->expectException(JsonException::class);
        PdfWarning::parseList('{"category":"font"}');
    }

    public function testMultipleWarningsKeepOrderAndPages(): void
    {
        $raw = json_encode([
            ['category' => 'type3_font', 'page' => 0, 'message' => 'a', 'spec_section' => null],
            ['category' => 'encryption', 'page' => 2, 'message' => 'b', 'spec_section' => null],
            ['category' => 'font', 'page' => null, 'message' => 'c', 'spec_section' => null],
        ], JSON_THROW_ON_ERROR);

        $got = PdfWarning::parseList($raw);

        self::assertSame(['a', 'b', 'c'], array_map(static fn(PdfWarning $w): string => $w->message, $got));
        self::assertSame(2, $got[1]->page);
        self::assertNull($got[2]->page);
    }

    /** Log output must not invent a page for a warning that has none. */
    public function testToStringOmitsThePageWhenThereIsNone(): void
    {
        $paged = new PdfWarning('font', 4, 'm', null);
        $scoped = new PdfWarning('xref_recovery', null, 'm', null);

        self::assertStringContainsString('p4', (string) $paged);
        self::assertSame('[xref_recovery] m', (string) $scoped);
    }
}
