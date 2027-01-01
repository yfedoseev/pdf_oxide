<?php

/*
 * Copyright 2025-2027 Yury Fedoseev and pdf_oxide contributors.
 * Licensed under MIT OR Apache-2.0.
 */

declare(strict_types=1);

namespace PdfOxide;

/**
 * The document information dictionary (`/Info`) of a PDF.
 *
 * A property is `null` when the document does not carry that entry. Dates
 * are the raw PDF date strings (e.g. `D:20090401163925-07'00'`).
 */
final class DocumentInfo
{
    public function __construct(
        public readonly ?string $title,
        public readonly ?string $author,
        public readonly ?string $subject,
        public readonly ?string $keywords,
        public readonly ?string $creator,
        public readonly ?string $producer,
        public readonly ?string $creationDate,
        public readonly ?string $modificationDate,
    ) {}

    /**
     * Build from the C ABI's JSON object.
     *
     * @throws \JsonException when the payload is not valid JSON
     */
    public static function fromJson(string $json): self
    {
        $raw = json_decode($json, true, 512, JSON_THROW_ON_ERROR);
        if (!is_array($raw)) {
            throw new \UnexpectedValueException('document info JSON is not an object');
        }
        $field = static fn(string $key): ?string => is_string($raw[$key] ?? null) ? $raw[$key] : null;

        return new self(
            $field('title'),
            $field('author'),
            $field('subject'),
            $field('keywords'),
            $field('creator'),
            $field('producer'),
            $field('creation_date'),
            $field('mod_date'),
        );
    }
}
