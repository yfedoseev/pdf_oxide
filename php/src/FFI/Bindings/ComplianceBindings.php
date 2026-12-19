<?php

declare(strict_types=1);

namespace PdfOxide\FFI\Bindings;

use FFI;
use FFI\CData;
use PdfOxide\FFI\ErrorHandler;
use PdfOxide\FFI\StringMarshaller;

/**
 * PDF/A, PDF/X, PDF/UA validation and conversion, XFA detection.
 *
 * Part of {@see \PdfOxide\FFI\FunctionBindings}, which supplies `$this->ffi`.
 */
trait ComplianceBindings
{
    /**
     * Check if PDF/A compliant.
     *
     * @param CData $resultHandle Validation result handle
     * @return bool True if document is PDF/A compliant
     */
    public function pdfPdfAIsCompliant(CData $resultHandle): bool
    {
        // C: bool pdf_pdf_a_is_compliant(const FfiPdfAResults *results, int32_t *err)
        $errorCode = $this->ffi->new('int32_t');
        $compliant = $this->ffi->pdf_pdf_a_is_compliant($resultHandle, FFI::addr($errorCode));
        ErrorHandler::check((int) $errorCode->cdata, 'pdf_pdf_a_is_compliant');
        return (bool) $compliant;
    }

    /**
     * Get PDF/A error count.
     *
     * @param CData $resultHandle Validation result handle
     * @return int Number of errors
     */
    public function pdfPdfAErrorCount(CData $resultHandle): int
    {
        return (int) $this->ffi->pdf_pdf_a_error_count($resultHandle);
    }

    /**
     * Get PDF/A warning count.
     *
     * @param CData $resultHandle Validation result handle
     * @return int Number of warnings
     */
    public function pdfPdfAWarningCount(CData $resultHandle): int
    {
        return (int) $this->ffi->pdf_pdf_a_warning_count($resultHandle);
    }

    /**
     * Get PDF/A error by index.
     *
     * @param CData $resultHandle Validation result handle
     * @param int $index Error index
     * @return string Error message
     */
    public function pdfPdfAGetError(CData $resultHandle, int $index): string
    {
        $errorCode = $this->ffi->new('int32_t');
        $error = $this->ffi->pdf_pdf_a_get_error($resultHandle, $index, FFI::addr($errorCode));
        ErrorHandler::check((int) $errorCode->cdata, 'pdf_pdf_a_get_error');
        return StringMarshaller::fromCString($error);
    }

    /**
     * Check if PDF/X compliant.
     *
     * @param CData $resultHandle Validation result handle
     * @return bool True if document is PDF/X compliant
     */
    public function pdfPdfXIsCompliant(CData $resultHandle): bool
    {
        $errorCode = $this->ffi->new('int32_t');
        $compliant = $this->ffi->pdf_pdf_x_is_compliant($resultHandle, FFI::addr($errorCode));
        ErrorHandler::check((int) $errorCode->cdata, 'pdf_pdf_x_is_compliant');
        return (bool) $compliant;
    }

    /**
     * Get PDF/X error count.
     *
     * @param CData $resultHandle Validation result handle
     * @return int Number of errors
     */
    public function pdfPdfXErrorCount(CData $resultHandle): int
    {
        return (int) $this->ffi->pdf_pdf_x_error_count($resultHandle);
    }

    /**
     * Get the PDF/X warnings.
     *
     * @param CData $resultHandle Validation result handle
     * @return list<string> Warning messages
     */
    public function pdfPdfXWarnings(CData $resultHandle): array
    {
        $warnings = [];
        $count = (int) $this->ffi->pdf_pdf_x_warning_count($resultHandle);
        for ($i = 0; $i < $count; $i++) {
            $errorCode = $this->ffi->new('int32_t');
            $text = $this->ffi->pdf_pdf_x_get_warning($resultHandle, $i, FFI::addr($errorCode));
            ErrorHandler::check((int) $errorCode->cdata, 'pdf_pdf_x_get_warning');
            $warnings[] = StringMarshaller::fromCString($text);
        }
        return $warnings;
    }

    /**
     * Get the PDF/X rules the validator did not check: their absence from
     * the errors is no pass.
     *
     * @param CData $resultHandle Validation result handle
     * @return list<string> Rules not checked
     */
    public function pdfPdfXUncheckedRules(CData $resultHandle): array
    {
        $rules = [];
        $count = (int) $this->ffi->pdf_pdf_x_unchecked_rule_count($resultHandle);
        for ($i = 0; $i < $count; $i++) {
            $errorCode = $this->ffi->new('int32_t');
            $text = $this->ffi->pdf_pdf_x_get_unchecked_rule($resultHandle, $i, FFI::addr($errorCode));
            ErrorHandler::check((int) $errorCode->cdata, 'pdf_pdf_x_get_unchecked_rule');
            $rules[] = StringMarshaller::fromCString($text);
        }
        return $rules;
    }

    /**
     * Validate PDF/UA accessibility at the requested level.
     *
     * @param CData $handle Document handle
     * @param int $level PDF/UA level ordinal (see {@see \PdfOxide\PdfValidator::PDFUA_1} / `PDFUA_2`)
     * @return CData Validation result handle
     */
    public function pdfValidatePdfUa(CData $handle, int $level = 1): CData
    {
        // C: FfiUaResults *pdf_validate_pdf_ua(PdfDocument *document,
        //                                      int32_t level, int32_t *err)
        // Pre-fix omitted `level` — `*err` landed in the level slot
        // and *err slot was register garbage. The cdylib defaults
        // level == 2 → UA-2, else UA-1.
        $errorCode = $this->ffi->new('int32_t');
        $resultHandle = $this->ffi->pdf_validate_pdf_ua($handle, $level, FFI::addr($errorCode));
        ErrorHandler::check((int) $errorCode->cdata, 'pdf_validate_pdf_ua');
        return $resultHandle;
    }

    /**
     * Check if PDF/UA accessible.
     *
     * @param CData $resultHandle Validation result handle
     * @return bool True if document is PDF/UA accessible
     */
    public function pdfPdfUaIsAccessible(CData $resultHandle): bool
    {
        $errorCode = $this->ffi->new('int32_t');
        $accessible = $this->ffi->pdf_pdf_ua_is_accessible($resultHandle, FFI::addr($errorCode));
        ErrorHandler::check((int) $errorCode->cdata, 'pdf_pdf_ua_is_accessible');
        return (bool) $accessible;
    }

    /**
     * Get PDF/UA error count.
     *
     * @param CData $resultHandle Validation result handle
     * @return int Number of accessibility issues
     */
    public function pdfPdfUaErrorCount(CData $resultHandle): int
    {
        return (int) $this->ffi->pdf_pdf_ua_error_count($resultHandle);
    }

    /**
     * Convert document to PDF/A.
     *
     * @param CData $handle Document handle
     * @param string $level PDF/A level
     */
    public function pdfConvertToPdfA(CData $handle, string $level): void
    {
        $cLevel = StringMarshaller::toCString($level);
        $errorCode = $this->ffi->new('int');

        try {
            $this->ffi->pdf_convert_to_pdf_a($handle, $cLevel, FFI::addr($errorCode));
            ErrorHandler::check($errorCode->cdata, 'pdf_convert_to_pdf_a');
        } finally {
            unset($cLevel);
        }
    }

    /**
     * Check if document has XFA form.
     */
    public function pdfDocumentHasXfa(CData $handle): bool
    {
        return (bool) $this->ffi->pdf_document_has_xfa($handle);
    }
}
