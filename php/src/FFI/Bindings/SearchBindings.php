<?php

declare(strict_types=1);

namespace PdfOxide\FFI\Bindings;

use FFI;
use FFI\CData;
use PdfOxide\FFI\ErrorHandler;
use PdfOxide\FFI\StringMarshaller;

/**
 * Text search and search-result accessors.
 *
 * Part of {@see \PdfOxide\FFI\FunctionBindings}, which supplies `$this->ffi`.
 */
trait SearchBindings
{
    /**
     * Search in a specific page.
     *
     * @param CData $handle The document handle
     * @param string $searchTerm The text to search for
     * @param int $pageIndex Zero-based page index
     * @param bool $caseSensitive Whether search is case-sensitive
     * @return CData Search results handle
     */
    public function pdfDocumentSearchPage(
        CData $handle,
        string $searchTerm,
        int $pageIndex,
        bool $caseSensitive = false
    ): CData {
        $cTerm = StringMarshaller::toCString($searchTerm);
        $errorCode = $this->ffi->new('int32_t');

        try {
            $results = $this->ffi->pdf_document_search_page(
                $handle,
                $cTerm,
                $pageIndex,
                $caseSensitive ? 1 : 0,
                FFI::addr($errorCode)
            );
            ErrorHandler::check((int) $errorCode->cdata, 'pdf_document_search_page', [
                'term' => $searchTerm,
                'page' => $pageIndex,
            ]);
            return $results;
        } finally {
            unset($cTerm);
        }
    }

    /**
     * Search entire document.
     *
     * @param CData $handle The document handle
     * @param string $searchTerm The text to search for
     * @param bool $caseSensitive Whether search is case-sensitive
     * @return CData Search results handle
     */
    public function pdfDocumentSearchAll(
        CData $handle,
        string $searchTerm,
        bool $caseSensitive = false
    ): CData {
        $cTerm = StringMarshaller::toCString($searchTerm);
        $errorCode = $this->ffi->new('int32_t');

        try {
            $results = $this->ffi->pdf_document_search_all(
                $handle,
                $cTerm,
                $caseSensitive ? 1 : 0,
                FFI::addr($errorCode)
            );
            ErrorHandler::check((int) $errorCode->cdata, 'pdf_document_search_all', [
                'term' => $searchTerm,
            ]);
            return $results;
        } finally {
            unset($cTerm);
        }
    }

    /**
     * Build the search index for every page up front, instead of the
     * lazy per-page build search/searchPage otherwise do on first use.
     *
     * @param CData $handle The document handle
     */
    public function pdfDocumentPrepareSearch(CData $handle): void
    {
        $errorCode = $this->ffi->new('int32_t');
        $this->ffi->pdf_document_prepare_search($handle, FFI::addr($errorCode));
        ErrorHandler::check((int) $errorCode->cdata, 'pdf_document_prepare_search');
    }

    /**
     * Drop the cached search index, if any, freeing its memory.
     * search/searchPage rebuild it lazily on next use.
     *
     * @param CData $handle The document handle
     */
    public function pdfDocumentClearSearchIndex(CData $handle): void
    {
        $errorCode = $this->ffi->new('int32_t');
        $this->ffi->pdf_document_clear_search_index($handle, FFI::addr($errorCode));
        ErrorHandler::check((int) $errorCode->cdata, 'pdf_document_clear_search_index');
    }

    /**
     * @deprecated Duplicate of pdfOxideSearchResultCount(); use that. Removed in 0.4.0.
     */
    public function oxideSearchResultCount(CData $resultsHandle): int
    {
        return $this->pdfOxideSearchResultCount($resultsHandle);
    }

    /**
     * @deprecated Duplicate of pdfOxideSearchResultGetText(); use that. Removed in 0.4.0.
     */
    public function oxideSearchResultGetText(CData $resultsHandle, int $index): string
    {
        return $this->pdfOxideSearchResultGetText($resultsHandle, $index);
    }

    /**
     * @deprecated Duplicate of pdfOxideSearchResultGetPage(); use that. Removed in 0.4.0.
     */
    public function oxideSearchResultGetPage(CData $resultsHandle, int $index): int
    {
        return $this->pdfOxideSearchResultGetPage($resultsHandle, $index);
    }

    /**
     * @deprecated Duplicate of pdfOxideSearchResultGetBbox(); use that. Removed in 0.4.0.
     */
    public function oxideSearchResultGetBbox(CData $resultsHandle, int $index): array
    {
        return $this->pdfOxideSearchResultGetBbox($resultsHandle, $index);
    }

    /**
     * @deprecated Duplicate of pdfOxideSearchResultFree(); use that. Removed in 0.4.0.
     */
    public function oxideSearchResultFree(CData $resultsHandle): void
    {
        $this->pdfOxideSearchResultFree($resultsHandle);
    }

    /**
     * Get search result count.
     */
    public function pdfOxideSearchResultCount(CData $results): int
    {
        return (int) $this->ffi->pdf_oxide_search_result_count($results);
    }

    /**
     * Get search result text by index.
     */
    public function pdfOxideSearchResultGetText(CData $results, int $index): string
    {
        $errorCode = $this->ffi->new('int32_t');
        try {
            $cStr = $this->ffi->pdf_oxide_search_result_get_text($results, $index, FFI::addr($errorCode));
            ErrorHandler::check((int) $errorCode->cdata, 'pdf_oxide_search_result_get_text');
            return StringMarshaller::fromCString($cStr, true);
        } finally {
            unset($errorCode, $cStr);
        }
    }

    /**
     * Get search result page number by index.
     */
    public function pdfOxideSearchResultGetPage(CData $results, int $index): int
    {
        // C: int32_t pdf_oxide_search_result_get_page(results, index, *err)
        // Same off-by-one trailing-error-argument bug class as an earlier binding had.
        $errorCode = $this->ffi->new('int32_t');
        $page = $this->ffi->pdf_oxide_search_result_get_page($results, $index, FFI::addr($errorCode));
        ErrorHandler::check((int) $errorCode->cdata, 'pdf_oxide_search_result_get_page');
        return (int) $page;
    }

    /**
     * Get search result bounding box by index.
     */
    public function pdfOxideSearchResultGetBbox(CData $results, int $index): array
    {
        $x = $this->ffi->new('float');
        $y = $this->ffi->new('float');
        $width = $this->ffi->new('float');
        $height = $this->ffi->new('float');
        $errorCode = $this->ffi->new('int32_t');

        try {
            $this->ffi->pdf_oxide_search_result_get_bbox(
                $results,
                $index,
                FFI::addr($x),
                FFI::addr($y),
                FFI::addr($width),
                FFI::addr($height),
                FFI::addr($errorCode)
            );
            ErrorHandler::check((int) $errorCode->cdata, 'pdf_oxide_search_result_get_bbox');
            return [
                'x' => $x->cdata,
                'y' => $y->cdata,
                'width' => $width->cdata,
                'height' => $height->cdata,
            ];
        } finally {
            unset($x, $y, $width, $height, $errorCode);
        }
    }

    /**
     * Number of per-run boxes of search result `$index`: one for each text
     * run the match touches, so one per line.
     */
    public function pdfOxideSearchResultGetSpanBoxCount(CData $results, int $index): int
    {
        $errorCode = $this->ffi->new('int32_t');
        $count = $this->ffi->pdf_oxide_search_result_get_span_box_count($results, $index, FFI::addr($errorCode));
        ErrorHandler::check((int) $errorCode->cdata, 'pdf_oxide_search_result_get_span_box_count');
        return (int) $count;
    }

    /**
     * Box `$boxIndex` of search result `$index`: the part of one text run
     * the match covers.
     *
     * @return array{x: float, y: float, width: float, height: float}
     */
    public function pdfOxideSearchResultGetSpanBox(CData $results, int $index, int $boxIndex): array
    {
        $x = $this->ffi->new('float');
        $y = $this->ffi->new('float');
        $width = $this->ffi->new('float');
        $height = $this->ffi->new('float');
        $errorCode = $this->ffi->new('int32_t');
        $this->ffi->pdf_oxide_search_result_get_span_box(
            $results,
            $index,
            $boxIndex,
            FFI::addr($x),
            FFI::addr($y),
            FFI::addr($width),
            FFI::addr($height),
            FFI::addr($errorCode)
        );
        ErrorHandler::check((int) $errorCode->cdata, 'pdf_oxide_search_result_get_span_box');
        return [
            'x' => (float) $x->cdata,
            'y' => (float) $y->cdata,
            'width' => (float) $width->cdata,
            'height' => (float) $height->cdata,
        ];
    }

    /**
     * Whether every box of search result `$index` was measured from the
     * matched glyphs.
     */
    public function pdfOxideSearchResultGetBboxFromGlyphs(CData $results, int $index): bool
    {
        $errorCode = $this->ffi->new('int32_t');
        $measured = $this->ffi->pdf_oxide_search_result_get_bbox_from_glyphs($results, $index, FFI::addr($errorCode));
        ErrorHandler::check((int) $errorCode->cdata, 'pdf_oxide_search_result_get_bbox_from_glyphs');
        return (bool) $measured;
    }

    /**
     * Free search results.
     */
    public function pdfOxideSearchResultFree(CData $results): void
    {
        $this->ffi->pdf_oxide_search_result_free($results);
    }
}
