<?php

declare(strict_types=1);

namespace PdfOxide\Tests\Integration;

use PdfOxide\PdfDocument;
use PdfOxide\PdfWord;

final class PdfWordsTest extends IntegrationTestCase
{
    public function testAPageReadsItsWordsWithTheirText(): void
    {
        $doc = PdfDocument::open($this->fixture('hello_structure.pdf'));
        try {
            $words = $doc->words(0);
            $this->assertContainsOnlyInstancesOf(PdfWord::class, $words);
            $this->assertSame(['Hello', 'World'], array_map(static fn(PdfWord $w): string => $w->text, $words));
        } finally {
            $doc->close();
        }
    }

    public function testAWordCarriesItsBoxAndFont(): void
    {
        $doc = PdfDocument::open($this->fixture('hello_structure.pdf'));
        try {
            $hello = $doc->words(0)[0];
            $this->assertGreaterThan(0.0, $hello->width);
            $this->assertGreaterThan(0.0, $hello->height);
            $this->assertEqualsWithDelta(100.0, $hello->x, 1.0);
            $this->assertEqualsWithDelta(24.0, $hello->fontSize, 0.01);
            $this->assertNotSame('', $hello->fontName);
            $this->assertFalse($hello->bold);
        } finally {
            $doc->close();
        }
    }

    public function testAPageViewReadsTheSameWords(): void
    {
        $doc = PdfDocument::open($this->fixture('hello_structure.pdf'));
        try {
            $this->assertEquals($doc->words(0), $doc->page(0)->words());
        } finally {
            $doc->close();
        }
    }

    public function testAPageOutOfRangeIsRefusedLikeEveryOtherPageCall(): void
    {
        $doc = PdfDocument::open($this->fixture('hello_structure.pdf'));
        try {
            $this->expectException(\PdfOxide\Exceptions\ParseException::class);
            $doc->words(99);
        } finally {
            $doc->close();
        }
    }
}
