<?php

/*
 * Copyright 2025-2026 Yury Fedoseev and pdf_oxide contributors.
 * Licensed under MIT OR Apache-2.0.
 */

declare(strict_types=1);

namespace PdfOxide;

/**
 * One word of a page: its text, its box in PDF user space (the origin is the
 * page's bottom-left corner) and the font it is set in.
 */
final class PdfWord
{
    public function __construct(
        public readonly string $text,
        public readonly float $x,
        public readonly float $y,
        public readonly float $width,
        public readonly float $height,
        public readonly string $fontName,
        public readonly float $fontSize,
        public readonly bool $bold,
    ) {}
}
