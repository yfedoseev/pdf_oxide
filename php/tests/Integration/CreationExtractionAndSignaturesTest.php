<?php

/*
 * Copyright 2025-2026 Yury Fedoseev and pdf_oxide contributors.
 * Licensed under MIT OR Apache-2.0.
 */

declare(strict_types=1);

namespace PdfOxide\Tests\Integration;

use PdfOxide\Certificate;
use PdfOxide\DocumentBuilder;
use PdfOxide\EmbeddedFont;
use PdfOxide\Exceptions\PdfException;
use PdfOxide\Exceptions\UnsupportedException;
use PdfOxide\PageBuilder;
use PdfOxide\Pdf;
use PdfOxide\PdfDocument;
use PdfOxide\PdfPolicy;
use PdfOxide\StreamingTable;
use PdfOxide\Timestamp;
use PdfOxide\TsaClient;

/**
 * The C ABI families the PHP binding used to leave unbound: the document and
 * page builders, every page box, lines, paths, tables, form fields, fonts and
 * annotations, the certificate, signature, timestamp and DSS reads, and the
 * crypto inventory. Surface only: each call reaches the library and comes back
 * in the binding's shape; the semantics are tested in Rust.
 */
final class CreationExtractionAndSignaturesTest extends IntegrationTestCase
{
    private static function sample(): string
    {
        $pdf = Pdf::fromMarkdown("# Alpha\n\nBravo charlie bravo.\n");
        try {
            return $pdf->save();
        } finally {
            $pdf->close();
        }
    }

    /** Decoded JSON, typed as nothing in particular, to pass a malformed argument. */
    private static function untyped(string $json): mixed
    {
        return json_decode($json, true, 512, JSON_THROW_ON_ERROR);
    }

    public function testABuilderWritesPagesTextShapesFieldsTablesAndAnnotations(): void
    {
        $b = DocumentBuilder::create();
        try {
            $b->setTitle('Built')->setAuthor('PHP')->setSubject('Surface')->setKeywords('a, b')
                ->setCreator('test')->language('en-US');
            $b->a4Page(function (PageBuilder $pg): void {
                $pg->font('Helvetica', 12)->at(72, 760)->heading(1, 'Heading')
                    ->paragraph('First paragraph.')->space(6)->horizontalRule()
                    ->text('Go to the start')->linkNamed('start')
                    ->inline('plain ')->inlineBold('bold ')->inlineItalic('italic ')
                    ->inlineColor(0.2, 0.4, 0.6, 'colour')->newline()
                    ->columns(2, 12, 'one two three four')->footnote('1', 'A note.')
                    ->rect(50, 50, 20, 20)->filledRect(80, 50, 20, 20, 1, 0, 0)
                    ->line(50, 40, 150, 40)->strokeRect(110, 50, 20, 20, 1, 0, 0, 1)
                    ->strokeLine(50, 30, 150, 30, 1, 0, 1, 0)
                    ->strokeRectDashed(140, 50, 20, 20, 1, 0, 0, 0, [3, 2], 0)
                    ->strokeLineDashed(50, 20, 150, 20, 1, 0, 0, 0, [2, 2], 1)
                    ->textInRect(300, 700, 200, 40, 'Centred', 'center')
                    ->textField('name', 300, 600, 150, 20, 'x')
                    ->checkbox('agree', 300, 570, 15, 15, true)
                    ->comboBox('pick', 300, 540, 100, 20, ['a', 'b'], 'a')
                    ->radioGroup('size', [['s', 300, 510, 15, 15], ['m', 320, 510, 15, 15]], 'm')
                    ->pushButton('go', 300, 480, 60, 20, 'Go')
                    ->signatureField('sig', 300, 440, 120, 30)
                    ->table([100, 100], ['left', 'right'], [['h1', 'h2'], ['a', 'b']], true)
                    ->barcodeQr('hello', 400, 300, 60)->barcode1d('code128', 'ABC123', 400, 200, 120, 40)
                    ->stickyNote('note')->stickyNoteAt(500, 700, 'at')->stamp('Approved')
                    ->freetext(400, 650, 100, 30, 'free')->watermark('DRAFT')
                    ->highlight(1, 1, 0)->underline(0, 0, 1)->strikeout(1, 0, 0)->squiggly(0, 1, 0)
                    ->linkUrl('https://example.com')->linkPage(0)->linkJavascript('app.alert(1)')
                    ->onOpen('void 0')->onClose('void 0')
                    ->fieldKeystroke('void 0')->fieldFormat('void 0')
                    ->fieldValidate('void 0')->fieldCalculate('void 0');
            });
            $b->namedDestination('start', 0);
            $b->letterPage(function (PageBuilder $pg): void {
                $pg->watermarkConfidential()->watermarkDraft()->paragraph('Second.');
            });
            $b->page(300, 300, function (PageBuilder $pg): void {
                $pg->streamingTable(['k', 'v'], [80, 80], ['left', 'left'], true, function (StreamingTable $t): void {
                    $t->setBatchSize(2)->pushRow(['1', 'one'])->pushRow(['2', 'two'], [1, 1]);
                    self::assertGreaterThanOrEqual(0, $t->pendingRowCount());
                    self::assertGreaterThanOrEqual(0, $t->batchCount());
                    $t->flush();
                });
                $pg->newPageSameSize()->paragraph('Next page.');
            });
            $bytes = $b->build();
        } finally {
            $b->close();
        }
        self::assertStringStartsWith('%PDF-', $bytes);
        self::assertStringContainsString('/Dests', $bytes);
        $doc = PdfDocument::openBytes($bytes);
        try {
            self::assertGreaterThanOrEqual(4, $doc->pageCount());
            self::assertStringContainsString('First paragraph', $doc->extractText(0));
        } finally {
            $doc->close();
        }
    }

    public function testANamedLinkWithoutItsDestinationFailsTheBuild(): void
    {
        $b = DocumentBuilder::create();
        try {
            $b->a4Page(fn(PageBuilder $pg) => $pg->at(72, 720)->text('Dangling')->linkNamed('nowhere'));
            $this->expectException(PdfException::class);
            $b->build();
        } finally {
            $b->close();
        }
    }

    public function testATableCellThatIsACollectionIsRefusedBeforeTheNativeCall(): void
    {
        $b = DocumentBuilder::create();
        $pg = $b->a4Page();
        self::assertInstanceOf(PageBuilder::class, $pg);
        // Decoded from JSON: the rows break the declared types on purpose.
        $malformed = self::untyped('[[[[], "a"]], [[["x", "y"], "a"]], ["ab"]]');
        foreach ($malformed as $rows) {
            try {
                $pg->table([50, 50], ['left', 'left'], $rows);
                self::fail('a nested or malformed table row was accepted');
            } catch (\PdfOxide\Exceptions\ValidationException) {
                // Refused before the library reads rows x columns cells.
            }
        }
        $this->expectException(\PdfOxide\Exceptions\ValidationException::class);
        try {
            $pg->comboBox('c', 0, 0, 10, 10, self::untyped('[["a"], "b"]'));
        } finally {
            $pg->close();
            $b->close();
        }
    }

    public function testABuilderSavesAndEncrypts(): void
    {
        $dir = sys_get_temp_dir() . '/pdfoxide_php_' . getmypid();
        @mkdir($dir);
        $plain = "{$dir}/plain.pdf";
        $locked = "{$dir}/locked.pdf";
        $b = DocumentBuilder::create();
        $b->taggedPdfUa1()->language('en')->roleMap('Custom', 'P')->onOpen('void 0');
        $b->a4Page(fn(PageBuilder $pg) => $pg->paragraph('Saved.'));
        $b->save($plain);
        $b->close();
        self::assertStringStartsWith('%PDF-', (string) file_get_contents($plain));

        $b = DocumentBuilder::create();
        $b->a4Page(fn(PageBuilder $pg) => $pg->paragraph('Locked.'));
        $b->saveEncrypted($locked, 'user', 'owner');
        $b->close();
        self::assertStringContainsString('/Encrypt', (string) file_get_contents($locked));

        $b = DocumentBuilder::create();
        $b->a4Page(fn(PageBuilder $pg) => $pg->paragraph('Locked bytes.'));
        self::assertStringContainsString('/Encrypt', $b->toBytesEncrypted('user', 'owner'));
        $b->close();
        @unlink($plain);
        @unlink($locked);
        @rmdir($dir);
    }

    public function testAnEmbeddedFontAndImagesAreRegistered(): void
    {
        $font = $this->fixture('fonts/DejaVuSans.ttf');
        $doc = PdfDocument::openBytes(self::sample());
        $png = $doc->render(0, 10);
        $doc->close();
        $b = DocumentBuilder::create();
        $b->registerEmbeddedFont('Body', EmbeddedFont::fromFile($font));
        $b->registerEmbeddedFont('Copy', EmbeddedFont::fromBytes((string) file_get_contents($font), 'Copy'));
        $b->a4Page(fn(PageBuilder $pg) => $pg->font('Body', 12)->paragraph('Embedded.')
            ->image($png, 50, 50, 20, 20)->image($png, 80, 50, 20, 20, 'A dot')
            ->imageArtifact($png, 110, 50, 20, 20));
        $bytes = $b->build();
        $b->close();
        self::assertStringContainsString('/FontFile2', $bytes);
        self::assertStringContainsString('/Image', $bytes);
        $this->expectException(PdfException::class);
        EmbeddedFont::fromBytes("\x00\x01");
    }

    public function testEveryPageBoxReadsAndDefaultsToTheMediaBox(): void
    {
        $doc = PdfDocument::openBytes(self::sample());
        try {
            $media = $doc->mediaBox(0);
            self::assertGreaterThan(0, $media['width']);
            foreach ([$doc->cropBox(0), $doc->artBox(0), $doc->bleedBox(0), $doc->trimBox(0)] as $box) {
                self::assertSame($media, $box);
            }
            self::assertSame($media, $doc->page(0)->mediaBox());
            self::assertSame($media, $doc->page(0)->trimBox());
            $this->expectException(PdfException::class);
            $doc->mediaBox(99);
        } finally {
            $doc->close();
        }
    }

    public function testLinesPathsTablesFormsFontsAndAnnotationsRead(): void
    {
        $doc = PdfDocument::openBytes(self::sample());
        try {
            $lines = $doc->textLines(0);
            self::assertArrayHasKey('word_count', $lines[0]);
            self::assertStringContainsString('Bravo', implode(' ', array_column($lines, 'text')));
            self::assertArrayHasKey('name', $doc->fonts(0)[0]);
            self::assertSame([], $doc->annotations(0));
            self::assertSame([], $doc->formFields());
            self::assertContainsOnly('array', $doc->tables(0));
            self::assertCount(2, $doc->search('bravo'));
        } finally {
            $doc->close();
        }
        $b = DocumentBuilder::create();
        $b->a4Page(fn(PageBuilder $pg) => $pg->strokeRect(50, 50, 100, 100, 2, 0, 0, 0)
            ->textField('name', 300, 600, 150, 20, 'x')
            ->table([100, 100], ['left', 'left'], [['h1', 'h2'], ['a', 'b'], ['c', 'd']], true));
        $doc = PdfDocument::openBytes($b->build());
        $b->close();
        try {
            $path = $doc->paths(0)[0];
            self::assertTrue($path['stroke']);
            self::assertArrayHasKey('operation_count', $path);
            $field = $doc->formFields()[0];
            self::assertSame('name', $field['name']);
            self::assertArrayHasKey('required', $field);
            foreach ($doc->tables(0) as $table) {
                self::assertArrayHasKey('header', $table);
                self::assertIsArray($table['rows']);
            }
        } finally {
            $doc->close();
        }
    }

    public function testSignaturesCertificatesAndTheDssRead(): void
    {
        $cert = Certificate::load((string) file_get_contents($this->fixture('test_signing.p12')), 'testpass');
        self::assertNotSame('', $cert->subject());
        self::assertNotSame('', $cert->issuer());
        self::assertNotSame('', $cert->serial());
        [$from, $to] = $cert->validity();
        self::assertLessThan($to, $from);
        $cert->isValid();
        $signed = $cert->signBytes(self::sample(), 'Approval', 'Here');
        $cert->close();

        $pem = Certificate::loadFromPem(
            (string) file_get_contents($this->fixture('test_signing_cert.pem')),
            (string) file_get_contents($this->fixture('test_signing_key.pem')),
        );
        self::assertNotSame('', $pem->subject());
        $pem->close();

        $doc = PdfDocument::openBytes($signed);
        try {
            self::assertSame(1, $doc->signatureCount());
            $sig = $doc->signatures()[0];
            self::assertSame('Approval', $sig->signingReason());
            self::assertSame('Here', $sig->signingLocation());
            $sig->signerName();
            $sig->signingTime();
            self::assertContains($sig->verify(), ['valid', 'invalid', 'unknown']);
            self::assertContains($sig->verifyDetached($signed), ['valid', 'invalid', 'unknown']);
            self::assertNotSame('', $sig->certificate()->subject());
            self::assertNull($doc->dss());
            try {
                $sig->hasTimestamp();
                self::fail('a signature timestamp read is not implemented by the core');
            } catch (UnsupportedException) {
                // The core refuses it until it reads signature timestamps.
            }
            $sig->close();
            self::assertTrue($doc->authenticateWithCertificate('cert', 'key'));
        } finally {
            $doc->close();
        }
    }

    public function testTimestampsAndTsaClients(): void
    {
        $client = new TsaClient('https://tsa.example.invalid', timeout: 5);
        self::assertTrue($client->isOpen());
        $client->close();
        self::assertFalse($client->isOpen());
        $this->expectException(PdfException::class);
        Timestamp::parse("\x30\x00");
    }

    public function testTheCryptoInventoryAndBillOfMaterials(): void
    {
        self::assertContainsOnly('string', PdfPolicy::cryptoInventory());
        self::assertArrayHasKey('bomFormat', (array) json_decode(PdfPolicy::cbom(), true, 512, JSON_THROW_ON_ERROR));
    }
}
