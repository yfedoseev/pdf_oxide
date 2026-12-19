<?php

declare(strict_types=1);

namespace PdfOxide\Tests\Integration;

use PdfOxide\Exceptions\PdfException;
use PdfOxide\PdfDocument;

/**
 * A native failure carries the reason the core gave, not only its code.
 */
final class FailureReasonTest extends IntegrationTestCase
{
    public function testAFileThatDoesNotParseSaysWhy(): void
    {
        try {
            PdfDocument::openBytes('not a pdf at all');
            $this->fail('bytes that are not a PDF opened');
        } catch (PdfException $e) {
            $this->assertNotSame('', $e->getReason());
            $this->assertStringContainsString($e->getReason(), $e->getMessage());
        }
    }
}
