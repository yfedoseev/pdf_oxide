<?php

/*
 * Copyright 2025-2026 Yury Fedoseev and pdf_oxide contributors.
 * Licensed under MIT OR Apache-2.0.
 */

declare(strict_types=1);

namespace PdfOxide\Tests\Unit;

use PHPUnit\Framework\TestCase;

/**
 * A native handle has one owner: a copy of the object holding it would free
 * the handle a second time, and read whatever took its address meanwhile.
 */
final class NativeHandlesHaveOneOwnerTest extends TestCase
{
    public function testEveryClassThatFreesAHandleRefusesToBeCopied(): void
    {
        $owners = [];
        foreach ((array) glob(dirname(__DIR__, 2) . '/src/*.php') as $file) {
            $name = 'PdfOxide\\' . basename((string) $file, '.php');
            self::assertTrue(class_exists($name), $name);
            $class = new \ReflectionClass($name);
            if ($class->hasMethod('__destruct')) {
                $owners[] = $class->getShortName();
                self::assertFalse($class->isCloneable(), "{$name} can be cloned");
            }
        }
        self::assertContains('PdfDocument', $owners);
        self::assertContains('DocumentEditor', $owners);
    }
}
