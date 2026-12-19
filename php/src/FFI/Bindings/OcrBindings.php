<?php

declare(strict_types=1);

namespace PdfOxide\FFI\Bindings;

use FFI;
use FFI\CData;
use PdfOxide\FFI\ErrorHandler;
use PdfOxide\FFI\StringMarshaller;

/**
 * OCR engine and OCR model provisioning.
 *
 * Part of {@see \PdfOxide\FFI\FunctionBindings}, which supplies `$this->ffi`.
 */
trait OcrBindings
{
    /**
     * Create an OCR engine from model assets on disk.
     *
     * @param string $detectionModelPath PaddleOCR detection ONNX model path
     * @param string $recognitionModelPath PaddleOCR recognition ONNX model path
     * @param string $dictionaryPath Character dictionary path
     * @return CData OCR engine handle
     */
    public function pdfOcrEngineCreate(
        string $detectionModelPath,
        string $recognitionModelPath,
        string $dictionaryPath
    ): CData {
        // C: void *pdf_ocr_engine_create(const char *det_model_path,
        //     const char *rec_model_path, const char *dict_path,
        //     int32_t *err)
        // Pre-fix passed only `FFI::addr($err)` — the err pointer landed
        // in the det_model_path slot (read as `const char*` → crash on
        // first use).
        $cDet = StringMarshaller::toCString($detectionModelPath);
        $cRec = StringMarshaller::toCString($recognitionModelPath);
        $cDict = StringMarshaller::toCString($dictionaryPath);
        $errorCode = $this->ffi->new('int32_t');
        try {
            $engine = $this->ffi->pdf_ocr_engine_create(
                $cDet,
                $cRec,
                $cDict,
                FFI::addr($errorCode)
            );
            ErrorHandler::check((int) $errorCode->cdata, 'pdf_ocr_engine_create');
            return $engine;
        } finally {
            unset($cDet, $cRec, $cDict);
        }
    }

    /**
     * Free OCR engine.
     *
     * @param CData $engine OCR engine handle
     */
    public function pdfOcrEngineFree(CData $engine): void
    {
        $this->ffi->pdf_ocr_engine_free($engine);
    }

    /**
     * Check if page needs OCR.
     *
     * @param CData $handle Document handle
     * @param int $pageIndex Page index
     * @return bool True if page needs OCR
     */
    public function pdfOcrPageNeedsOcr(CData $handle, int $pageIndex): bool
    {
        $errorCode = $this->ffi->new('int32_t');
        $needs = $this->ffi->pdf_ocr_page_needs_ocr($handle, $pageIndex, FFI::addr($errorCode));
        ErrorHandler::check((int) $errorCode->cdata, 'pdf_ocr_page_needs_ocr');
        return (bool) $needs;
    }

    /**
     * Extract OCR'd text from a single page.
     *
     * @param CData $docHandle Document handle
     * @param int $pageIndex 0-based page index
     * @param CData $engine OCR engine handle (from {@see pdfOcrEngineCreate})
     * @return string Extracted text
     */
    public function pdfOcrExtractText(CData $docHandle, int $pageIndex, CData $engine): string
    {
        // C: char *pdf_ocr_extract_text(PdfDocument *doc,
        //     int32_t page_index, const void *engine, int32_t *err)
        // Pre-fix passed only `(results)` — treated as `doc`,
        // remaining 3 slots were register garbage.
        $errorCode = $this->ffi->new('int32_t');
        $text = $this->ffi->pdf_ocr_extract_text(
            $docHandle,
            $pageIndex,
            $engine,
            FFI::addr($errorCode)
        );
        ErrorHandler::check((int) $errorCode->cdata, 'pdf_ocr_extract_text');
        return StringMarshaller::fromCString($text);
    }

    /**
     * Provision OCR models for the given languages (CSV: "eng,rus").
     * Returns the cache directory path. NOTE: per the Rust contract,
     * this only *prepares* the cache dir; downloads happen lazily on
     * first OCR call. Returns "" gracefully if the build lacks OCR.
     */
    public function pdfOxidePrefetchModels(string $languagesCsv): string
    {
        $errorCode = $this->ffi->new('int');
        $cCsv = StringMarshaller::toCString($languagesCsv);
        try {
            $path = $this->ffi->pdf_oxide_prefetch_models($cCsv, FFI::addr($errorCode));
            ErrorHandler::check($errorCode->cdata, 'pdf_oxide_prefetch_models', ['languages' => $languagesCsv]);
            return StringMarshaller::fromCString($path);
        } finally {
            unset($cCsv);
        }
    }

    /**
     * Return the model manifest as JSON. Always returns a string —
     * empty / minimal JSON if the `ocr` cargo feature is off.
     */
    public function pdfOxideModelManifest(): string
    {
        $json = $this->ffi->pdf_oxide_model_manifest();
        return StringMarshaller::fromCString($json);
    }

    /**
     * Whether the build was compiled with the `ocr` feature AND a model
     * cache appears available. Used by AutoExtractor's graceful-fallback
     * decision: false → ExtractReason::OcrRequestedButUnavailable.
     */
    public function pdfOxidePrefetchAvailable(): bool
    {
        return $this->ffi->pdf_oxide_prefetch_available() !== 0;
    }
}
