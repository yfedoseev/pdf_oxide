<?php

/*
 * Copyright 2025-2026 Yury Fedoseev and pdf_oxide contributors.
 * Licensed under MIT OR Apache-2.0.
 */

declare(strict_types=1);

namespace PdfOxide;

use JsonException;

/**
 * One structured diagnostic raised while a document was parsed.
 *
 * The C ABI hands warnings across as a JSON array because JSON is the right
 * *wire* format — it is the frozen contract, and fields can be added without
 * touching a C signature. It is the wrong API format, so the parse happens here
 * rather than in every application.
 *
 * `$category` is a plain string and deliberately NOT an enum. The Rust
 * `WarningCategory` it mirrors is `#[non_exhaustive]` and gains variants in
 * minor releases; a PHP 8.1 backed enum would throw `ValueError` on the first
 * token it had never seen, turning a routine minor release into a crash for
 * every consumer. Compare against the `CATEGORY_*` constants when you recognise
 * a token, and pass anything else through.
 */
final class PdfWarning
{
    /** PDF spec violations during xref / stream / content-stream parsing. */
    public const CATEGORY_SPEC_VIOLATION = 'spec_violation';
    /** Font has no `ToUnicode`; falling back to the AGL / CID chain. */
    public const CATEGORY_TO_UNICODE_MISSING = 'to_unicode_missing';
    /** Xref table corrupt; reconstructed by scan. */
    public const CATEGORY_XREF_RECOVERY = 'xref_recovery';
    /** Content stream exceeded the operator cap; truncated. */
    public const CATEGORY_OPERATOR_CAP_EXCEEDED = 'operator_cap_exceeded';
    /** Type 3 font detected. */
    public const CATEGORY_TYPE3_FONT = 'type3_font';
    /** Unexpected EOF while reading an object. */
    public const CATEGORY_EOF_PREMATURE = 'eof_premature';
    /** Encryption / decryption related warning. */
    public const CATEGORY_ENCRYPTION = 'encryption';
    /** Other font warnings. */
    public const CATEGORY_FONT = 'font';

    /**
     * @param string      $category    snake_case token; an OPEN set.
     * @param int|null    $page        0-based page index, or null for a
     *                                 document-scoped warning. null and 0 are
     *                                 different answers.
     * @param string      $message     free-form text, matching the log output.
     * @param string|null $specSection ISO 32000-1 clause, e.g. '7.3.8.1'.
     */
    public function __construct(
        public readonly string $category,
        public readonly ?int $page,
        public readonly string $message,
        public readonly ?string $specSection,
    ) {}

    /** True when the warning belongs to the document rather than to a page. */
    public function isDocumentScoped(): bool
    {
        return $this->page === null;
    }

    public function __toString(): string
    {
        return $this->isDocumentScoped()
            ? "[{$this->category}] {$this->message}"
            : "[{$this->category}] p{$this->page}: {$this->message}";
    }

    /**
     * Parse the C ABI's JSON array into records.
     *
     * Every "nothing to report" shape is an empty array and not an exception: a
     * clean document is the common case, and a caller who learns to swallow an
     * exception here stops noticing the real ones.
     *
     * @return list<self>
     *
     * @throws JsonException on a malformed payload.
     */
    public static function parseList(string $raw): array
    {
        if ($raw === '' || $raw === '[]' || $raw === 'null') {
            return [];
        }

        /** @var mixed $parsed */
        $parsed = json_decode($raw, true, 512, JSON_THROW_ON_ERROR);
        if (!is_array($parsed) || !array_is_list($parsed)) {
            throw new JsonException('structured warnings: expected a JSON array');
        }

        $out = [];
        foreach ($parsed as $e) {
            if (!is_array($e)) {
                throw new JsonException('structured warnings: expected an object per entry');
            }
            $out[] = new self(
                is_string($e['category'] ?? null) ? $e['category'] : '',
                is_int($e['page'] ?? null) ? $e['page'] : null,
                is_string($e['message'] ?? null) ? $e['message'] : '',
                is_string($e['spec_section'] ?? null) ? $e['spec_section'] : null,
            );
        }

        return $out;
    }
}
