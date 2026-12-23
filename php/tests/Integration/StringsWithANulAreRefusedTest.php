<?php

/*
 * Copyright 2025-2026 Yury Fedoseev and pdf_oxide contributors.
 * Licensed under MIT OR Apache-2.0.
 */

declare(strict_types=1);

namespace PdfOxide\Tests\Integration;

use PdfOxide\DocumentBuilder;
use PdfOxide\DocumentEditor;
use PdfOxide\EmbeddedFont;
use PdfOxide\Exceptions\ValidationException;
use PdfOxide\Pdf;
use PdfOxide\PdfDocument;

/**
 * The library reads a string up to its first NUL. One with a NUL inside is
 * refused: a password would be cut short (to nothing, when it starts with the
 * NUL) and a path would name another file than the one the caller checked.
 */
final class StringsWithANulAreRefusedTest extends IntegrationTestCase
{
    private function builder(): DocumentBuilder
    {
        $builder = DocumentBuilder::create();
        $builder->letterPage(fn($page) => $page->at(72, 700)->text('private text'));
        return $builder;
    }

    /** @param callable(): mixed $call */
    private function assertRefused(callable $call, string $what): void
    {
        try {
            $call();
        } catch (ValidationException $e) {
            self::assertStringContainsString('NUL', $e->getMessage(), $what);
            return;
        }
        self::fail("{$what} was not refused");
    }

    public function testAnEncryptionPasswordWithANulIsRefused(): void
    {
        $builder = $this->builder();
        $this->assertRefused(fn() => $builder->toBytesEncrypted("\0secret", 'owner'), 'user password');
        $this->assertRefused(fn() => $builder->toBytesEncrypted('user', "ow\0ner"), 'owner password');
        // The refused calls did not consume the builder.
        self::assertNotEmpty($builder->toBytesEncrypted('user', 'owner'));
    }

    public function testAPathWithANulIsRefusedAndWritesNothing(): void
    {
        $path = sys_get_temp_dir() . '/nul_' . bin2hex(random_bytes(8)) . '.pdf';
        $this->assertRefused(fn() => $this->builder()->save("{$path}\0.txt"), 'builder save');
        $editor = DocumentEditor::open($this->fixture('simple.pdf'));
        $this->assertRefused(fn() => $editor->saveTo("{$path}\0.txt"), 'editor save');
        $editor->close();
        $this->assertRefused(fn() => EmbeddedFont::fromFile("{$path}\0.txt"), 'font path');
        self::assertFileDoesNotExist($path);
    }

    public function testTextWithANulIsRefused(): void
    {
        $this->assertRefused(fn() => Pdf::fromText("cut\0here"), 'text');
        $page = DocumentBuilder::create()->letterPage();
        $this->assertRefused(fn() => $page->text("cut\0here"), 'page text');
        $this->assertRefused(fn() => $page->comboBox('name', 10, 10, 50, 20, ['a', "b\0c"]), 'an option');
        $page->close();
    }

    public function testBytesWithANulStillOpen(): void
    {
        $doc = PdfDocument::openBytes($this->builder()->build() . "\n%\0\n");
        self::assertStringContainsString('private text', $doc->extractText(0));
        $doc->close();
    }
}
