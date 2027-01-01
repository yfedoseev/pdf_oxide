<?php

/*
 * Copyright 2025-2027 Yury Fedoseev and pdf_oxide contributors.
 * Licensed under MIT OR Apache-2.0.
 */

declare(strict_types=1);

namespace PdfOxide\Tests\Integration;

use PdfOxide\Exceptions\PdfException;
use PdfOxide\PdfDocument;
use PdfOxide\PdfSigner;

/**
 * A document prepared for signing is signed into its own empty signature
 * field by name; a field the document does not have throws.
 *
 * @requires extension ffi
 */
final class SigningIntoAnExistingSignatureFieldTest extends IntegrationTestCase
{
    public function testSigningIntoTheNamedFieldRoundTrips(): void
    {
        $pdf = (string) file_get_contents($this->fixture('empty_signature_field.pdf'));
        $signer = PdfSigner::fromPkcs12($this->fixture('test_signing.p12'), 'testpass');
        try {
            $signed = $signer->signIntoField($pdf, 'Approval', 'Approved');
        } finally {
            $signer->close();
        }
        $this->assertStringStartsWith($pdf, $signed, 'an incremental update of the input');
        $doc = PdfDocument::openBytes($signed);
        $this->assertTrue($doc->hasSignatures());
    }

    public function testSigningIntoAFieldTheDocumentDoesNotHaveThrows(): void
    {
        $pdf = (string) file_get_contents($this->fixture('empty_signature_field.pdf'));
        $signer = PdfSigner::fromPkcs12($this->fixture('test_signing.p12'), 'testpass');
        try {
            $this->expectException(PdfException::class);
            $signer->signIntoField($pdf, 'Missing');
        } finally {
            $signer->close();
        }
    }
}
