<?php

declare(strict_types=1);

namespace PdfOxide\Tests\Integration;

use PdfOxide\Exceptions\EncryptionException;
use PdfOxide\PdfDocument;

final class OpenWithPasswordTest extends IntegrationTestCase
{
    public function testAWrongPasswordDoesNotReturnADocument(): void
    {
        $this->expectException(EncryptionException::class);
        PdfDocument::openWithPassword($this->fixture('encrypted_needs_password.pdf'), 'totally-wrong-password');
    }

    public function testTheEmptyPasswordOpensAFileEncryptedWithAnEmptyUserPassword(): void
    {
        $doc = PdfDocument::openWithPassword($this->fixture('encrypted_cid_truetype.pdf'), '');
        try {
            $this->assertGreaterThanOrEqual(1, $doc->pageCount());
            $this->assertTrue($doc->isEncrypted());
        } finally {
            $doc->close();
        }
    }

    public function testAuthenticateReportsAWrongPasswordAsFalse(): void
    {
        $doc = PdfDocument::open($this->fixture('encrypted_needs_password.pdf'));
        try {
            $this->assertTrue($doc->isEncrypted());
            $this->assertFalse($doc->authenticate('totally-wrong-password'));
        } finally {
            $doc->close();
        }
    }

    public function testAPlainFileIsNotEncrypted(): void
    {
        $doc = PdfDocument::open($this->fixture('simple.pdf'));
        try {
            $this->assertFalse($doc->isEncrypted());
        } finally {
            $doc->close();
        }
    }
}
