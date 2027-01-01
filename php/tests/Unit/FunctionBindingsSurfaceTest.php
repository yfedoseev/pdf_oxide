<?php

/*
 * Copyright 2025-2027 Yury Fedoseev and pdf_oxide contributors.
 * Licensed under MIT OR Apache-2.0.
 */

declare(strict_types=1);

namespace PdfOxide\Tests\Unit;

use PdfOxide\FFI\FunctionBindings;
use PHPUnit\Framework\Attributes\DataProvider;
use PHPUnit\Framework\TestCase;

/**
 * Surface of the FFI wrapper class: one implementation per native accessor,
 * the legacy duplicate names deprecated, wrappers grouped by domain.
 */
final class FunctionBindingsSurfaceTest extends TestCase
{
    /**
     * Legacy accessor name => the canonical accessor it forwards to.
     *
     * @return array<string, array{string, string}>
     */
    public static function legacyAccessors(): array
    {
        $pairs = [
            'oxideSearchResultCount' => 'pdfOxideSearchResultCount',
            'oxideSearchResultGetText' => 'pdfOxideSearchResultGetText',
            'oxideSearchResultGetPage' => 'pdfOxideSearchResultGetPage',
            'oxideSearchResultGetBbox' => 'pdfOxideSearchResultGetBbox',
            'oxideSearchResultFree' => 'pdfOxideSearchResultFree',
            'oxideAnnotationCount' => 'pdfOxideAnnotationCount',
            'oxideAnnotationGetType' => 'pdfOxideAnnotationGetType',
            'oxideAnnotationGetContent' => 'pdfOxideAnnotationGetContent',
            'oxideAnnotationFree' => 'pdfOxideAnnotationListFree',
            'oxideFontCount' => 'pdfOxideFontCount',
            'oxideFontGetName' => 'pdfOxideFontGetName',
            'oxideFontGetType' => 'pdfOxideFontGetType',
            'oxideFontIsEmbedded' => 'pdfOxideFontIsEmbedded',
            'oxideFontFree' => 'pdfOxideFontListFree',
            'oxideImageCount' => 'pdfOxideImageCount',
            'oxideImageGetWidth' => 'pdfOxideImageGetWidth',
            'oxideImageGetHeight' => 'pdfOxideImageGetHeight',
            'oxideImageGetFormat' => 'pdfOxideImageGetFormat',
            'oxideImageFree' => 'pdfOxideImageListFree',
        ];
        $cases = [];
        foreach ($pairs as $legacy => $canonical) {
            $cases[$legacy] = [$legacy, $canonical];
        }
        return $cases;
    }

    #[DataProvider('legacyAccessors')]
    public function testLegacyAccessorIsDeprecatedInFavourOfTheCanonicalOne(string $legacy, string $canonical): void
    {
        $class = new \ReflectionClass(FunctionBindings::class);
        self::assertTrue($class->hasMethod($canonical), "{$canonical} is missing");
        $canonicalDoc = (string) $class->getMethod($canonical)->getDocComment();
        self::assertStringNotContainsString('@deprecated', $canonicalDoc, "{$canonical} must not be deprecated");

        $doc = (string) $class->getMethod($legacy)->getDocComment();
        self::assertStringContainsString('@deprecated', $doc, "{$legacy} is not deprecated");
        self::assertStringContainsString($canonical, $doc, "{$legacy} does not name its replacement");
        self::assertStringContainsString('Removed in 0.4.0', $doc);
    }

    #[DataProvider('legacyAccessors')]
    public function testLegacyAccessorForwardsInsteadOfCallingTheLibraryItself(string $legacy, string $canonical): void
    {
        $method = new \ReflectionMethod(FunctionBindings::class, $legacy);
        $file = (string) $method->getFileName();
        $lines = array_slice(
            (array) file($file),
            $method->getStartLine() - 1,
            $method->getEndLine() - $method->getStartLine() + 1
        );
        $body = implode('', $lines);
        self::assertStringNotContainsString('$this->ffi->', $body, "{$legacy} still calls the library directly");
        self::assertStringContainsString("\$this->{$canonical}(", $body);
    }

    public function testTheRenderTimeEstimateOfAStubIsDeprecated(): void
    {
        $doc = (string) (new \ReflectionMethod(FunctionBindings::class, 'pdfEstimateRenderTime'))->getDocComment();
        self::assertStringContainsString('@deprecated', $doc);
        self::assertStringContainsString('Removed in 0.4.0', $doc);
    }

    public function testWrappersAreGroupedByDomain(): void
    {
        $traits = class_uses(FunctionBindings::class);
        self::assertIsArray($traits);
        foreach (['Document', 'Search', 'ResultList', 'Render', 'Signature', 'Editor'] as $domain) {
            self::assertContains("PdfOxide\\FFI\\Bindings\\{$domain}Bindings", $traits);
        }
    }
}
