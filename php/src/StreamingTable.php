<?php

/*
 * Copyright 2025-2026 Yury Fedoseev and pdf_oxide contributors.
 * Licensed under MIT OR Apache-2.0.
 */

declare(strict_types=1);

namespace PdfOxide;

use FFI;
use FFI\CData;
use PdfOxide\Exceptions\ValidationException;
use PdfOxide\FFI\Native;

/** A table being written a row at a time on a {@see PageBuilder}. */
final class StreamingTable
{
    /** @internal opened by {@see PageBuilder::streamingTable()} */
    public function __construct(private readonly PageBuilder $page) {}

    /** Rows buffered before they are laid out. */
    public function setBatchSize(int $rows): self
    {
        Native::count($rows, 'setBatchSize', 'rows');
        $this->page->op('setBatchSize', fn(FFI $ffi, CData $h, CData $e): int
            => $ffi->pdf_page_builder_streaming_table_set_batch_size($h, $rows, $e));
        return $this;
    }

    /**
     * Add one row; `$rowspans` gives each cell's row span (1 for none).
     *
     * @param list<string> $cells
     * @param list<int>|null $rowspans
     */
    public function pushRow(array $cells, ?array $rowspans = null): self
    {
        [$arr, $keep] = Native::stringArray($cells);
        $n = count($cells);
        if ($rowspans === null) {
            $this->page->op('pushRow', fn(FFI $ffi, CData $h, CData $e): int
                => $ffi->pdf_page_builder_streaming_table_push_row($h, $n, $arr, $e));
        } else {
            if (count($rowspans) !== $n) {
                throw new ValidationException('rowspans must match cells');
            }
            foreach ($rowspans as $span) {
                Native::count((int) $span, 'pushRow', 'rowspan');
            }
            $spans = Native::sizeArray($rowspans);
            $this->page->op('pushRow', fn(FFI $ffi, CData $h, CData $e): int
                => $ffi->pdf_page_builder_streaming_table_push_row_v2($h, $n, $arr, $spans, $e));
        }
        unset($keep);
        return $this;
    }

    /** Rows pushed and not yet laid out. */
    public function pendingRowCount(): int
    {
        $ffi = Native::ffi();
        return (int) $ffi->pdf_page_builder_streaming_table_pending_row_count($this->page->getHandle());
    }

    /** Batches laid out so far. */
    public function batchCount(): int
    {
        $ffi = Native::ffi();
        return (int) $ffi->pdf_page_builder_streaming_table_batch_count($this->page->getHandle());
    }

    /** Lay out the pending rows now. */
    public function flush(): self
    {
        $this->page->op('flush', fn(FFI $ffi, CData $h, CData $e): int
            => $ffi->pdf_page_builder_streaming_table_flush($h, $e));
        return $this;
    }

    /** End the table. */
    public function finish(): void
    {
        $this->page->op('finish', fn(FFI $ffi, CData $h, CData $e): int
            => $ffi->pdf_page_builder_streaming_table_finish($h, $e));
    }
}
