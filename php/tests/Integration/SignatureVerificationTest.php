<?php

declare(strict_types=1);

namespace PdfOxide\Tests\Integration;

use PdfOxide\PdfSigner;
use PdfOxide\SignatureVerdict;

/**
 * @requires extension ffi
 */
final class SignatureVerificationTest extends IntegrationTestCase
{
    private function keystorePath(): string
    {
        $path = __DIR__ . '/../../../tests/fixtures/test_signing.p12';
        if (! is_file($path)) {
            $this->markTestSkipped('test_signing.p12 fixture not found');
        }
        return (string) realpath($path);
    }

    private function unsigned(): string
    {
        return (string) file_get_contents($this->fixture('simple.pdf'));
    }

    private function signed(): string
    {
        $signer = PdfSigner::fromPkcs12($this->keystorePath(), 'testpass');
        try {
            return $signer->sign($this->unsigned(), 'b');
        } finally {
            $signer->close();
        }
    }

    public function testAFreshlySignedFileIsIntact(): void
    {
        $signed = $this->signed();
        $this->assertSame(SignatureVerdict::INTACT, PdfSigner::verifyAll($signed));
        $this->assertTrue(PdfSigner::verify($signed));
    }

    public function testAFileChangedInsideTheSignedRangeIsInvalid(): void
    {
        $signed = $this->signed();
        // The page's media box is inside the range the signature covers; the
        // new digit keeps the length and the file's structure.
        $at = strpos($signed, '612');
        $this->assertNotFalse($at);
        $signed[$at + 2] = '3';
        $this->assertSame(SignatureVerdict::INVALID, PdfSigner::verifyAll($signed));
        $this->assertFalse(PdfSigner::verify($signed));
    }

    public function testAFileWithNoSignatureHasNoSignatures(): void
    {
        $this->assertSame(SignatureVerdict::NO_SIGNATURES, PdfSigner::verifyAll($this->unsigned()));
        $this->assertFalse(PdfSigner::verify($this->unsigned()));
    }

    public function testAFileGrownAfterSigningIsModified(): void
    {
        $grown = $this->signed() . "\n% appended\n";
        $this->assertSame(SignatureVerdict::MODIFIED, PdfSigner::verifyAll($grown));
        $this->assertFalse(PdfSigner::verify($grown));
    }

    public function testTheWordsSigAndByteRangeAloneAreNotASignature(): void
    {
        // The old check returned true for any file that mentioned both.
        $fake = $this->unsigned() . "\n% /Sig /ByteRange\n";
        $this->assertFalse(PdfSigner::verify($fake));
    }
}
