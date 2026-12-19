<?php

declare(strict_types=1);

namespace PdfOxide\FFI\Bindings;

use FFI;
use FFI\CData;
use PdfOxide\FFI\ErrorHandler;
use PdfOxide\FFI\StringMarshaller;

/**
 * Accessors over native font, image, annotation, word and path lists.
 *
 * Part of {@see \PdfOxide\FFI\FunctionBindings}, which supplies `$this->ffi`.
 */
trait ResultListBindings
{
    /**
     * Get annotation count.
     *
     * @param CData $listHandle The annotation list handle
     * @return int Number of annotations
     */
    public function pdfOxideAnnotationCount(CData $listHandle): int
    {
        return (int) $this->ffi->pdf_oxide_annotation_count($listHandle);
    }

    /**
     * @deprecated Duplicate of pdfOxideAnnotationCount(); use that. Removed in 0.4.0.
     */
    public function oxideAnnotationCount(CData $listHandle): int
    {
        return $this->pdfOxideAnnotationCount($listHandle);
    }

    /**
     * Get annotation type.
     *
     * @param CData $listHandle The annotation list handle
     * @param int $index Annotation index
     * @return string The annotation type
     */
    public function pdfOxideAnnotationGetType(CData $listHandle, int $index): string
    {
        // C: char *pdf_oxide_annotation_get_type(annotations, index, *err)
        $errorCode = $this->ffi->new('int32_t');
        $type = $this->ffi->pdf_oxide_annotation_get_type($listHandle, $index, FFI::addr($errorCode));
        ErrorHandler::check((int) $errorCode->cdata, 'pdf_oxide_annotation_get_type');
        return StringMarshaller::fromCString($type);
    }

    /**
     * @deprecated Duplicate of pdfOxideAnnotationGetType(); use that. Removed in 0.4.0.
     */
    public function oxideAnnotationGetType(CData $listHandle, int $index): string
    {
        return $this->pdfOxideAnnotationGetType($listHandle, $index);
    }

    /**
     * Get annotation content.
     *
     * @param CData $listHandle The annotation list handle
     * @param int $index Annotation index
     * @return string The annotation content
     */
    public function pdfOxideAnnotationGetContent(CData $listHandle, int $index): string
    {
        $errorCode = $this->ffi->new('int32_t');
        $content = $this->ffi->pdf_oxide_annotation_get_content($listHandle, $index, FFI::addr($errorCode));
        ErrorHandler::check((int) $errorCode->cdata, 'pdf_oxide_annotation_get_content');
        return StringMarshaller::fromCString($content);
    }

    /**
     * @deprecated Duplicate of pdfOxideAnnotationGetContent(); use that. Removed in 0.4.0.
     */
    public function oxideAnnotationGetContent(CData $listHandle, int $index): string
    {
        return $this->pdfOxideAnnotationGetContent($listHandle, $index);
    }

    /**
     * Free annotation list.
     *
     * @param CData $listHandle The annotation list handle
     */
    public function pdfOxideAnnotationListFree(CData $listHandle): void
    {
        $this->ffi->pdf_oxide_annotation_list_free($listHandle);
    }

    /**
     * @deprecated Duplicate of pdfOxideAnnotationListFree(); use that. Removed in 0.4.0.
     */
    public function oxideAnnotationFree(CData $listHandle): void
    {
        $this->pdfOxideAnnotationListFree($listHandle);
    }

    /**
     * @deprecated Duplicate of pdfOxideFontCount(); use that. Removed in 0.4.0.
     */
    public function oxideFontCount(CData $listHandle): int
    {
        return $this->pdfOxideFontCount($listHandle);
    }

    /**
     * @deprecated Duplicate of pdfOxideFontGetName(); use that. Removed in 0.4.0.
     */
    public function oxideFontGetName(CData $listHandle, int $index): string
    {
        return $this->pdfOxideFontGetName($listHandle, $index);
    }

    /**
     * @deprecated Duplicate of pdfOxideFontGetType(); use that. Removed in 0.4.0.
     */
    public function oxideFontGetType(CData $listHandle, int $index): string
    {
        return $this->pdfOxideFontGetType($listHandle, $index);
    }

    /**
     * @deprecated Duplicate of pdfOxideFontIsEmbedded(); use that. Removed in 0.4.0.
     */
    public function oxideFontIsEmbedded(CData $listHandle, int $index): bool
    {
        return $this->pdfOxideFontIsEmbedded($listHandle, $index);
    }

    /**
     * @deprecated Duplicate of pdfOxideFontListFree(); use that. Removed in 0.4.0.
     */
    public function oxideFontFree(CData $listHandle): void
    {
        $this->pdfOxideFontListFree($listHandle);
    }

    /**
     * @deprecated Duplicate of pdfOxideImageCount(); use that. Removed in 0.4.0.
     */
    public function oxideImageCount(CData $listHandle): int
    {
        return $this->pdfOxideImageCount($listHandle);
    }

    /**
     * @deprecated Duplicate of pdfOxideImageGetWidth(); use that. Removed in 0.4.0.
     */
    public function oxideImageGetWidth(CData $listHandle, int $index): int
    {
        return $this->pdfOxideImageGetWidth($listHandle, $index);
    }

    /**
     * @deprecated Duplicate of pdfOxideImageGetHeight(); use that. Removed in 0.4.0.
     */
    public function oxideImageGetHeight(CData $listHandle, int $index): int
    {
        return $this->pdfOxideImageGetHeight($listHandle, $index);
    }

    /**
     * @deprecated Duplicate of pdfOxideImageGetFormat(); use that. Removed in 0.4.0.
     */
    public function oxideImageGetFormat(CData $listHandle, int $index): string
    {
        return $this->pdfOxideImageGetFormat($listHandle, $index);
    }

    /**
     * @deprecated Duplicate of pdfOxideImageListFree(); use that. Removed in 0.4.0.
     */
    public function oxideImageFree(CData $listHandle): void
    {
        $this->pdfOxideImageListFree($listHandle);
    }

    /**
     * Get font list count.
     */
    public function pdfOxideFontCount(CData $fontList): int
    {
        return (int) $this->ffi->pdf_oxide_font_count($fontList);
    }

    /**
     * Get font name by index.
     */
    public function pdfOxideFontGetName(CData $fontList, int $index): string
    {
        $errorCode = $this->ffi->new('int32_t');
        try {
            $cStr = $this->ffi->pdf_oxide_font_get_name($fontList, $index, FFI::addr($errorCode));
            ErrorHandler::check((int) $errorCode->cdata, 'pdf_oxide_font_get_name');
            return StringMarshaller::fromCString($cStr, true);
        } finally {
            unset($errorCode, $cStr);
        }
    }

    /**
     * Get font type by index.
     */
    public function pdfOxideFontGetType(CData $fontList, int $index): string
    {
        $errorCode = $this->ffi->new('int32_t');
        try {
            $cStr = $this->ffi->pdf_oxide_font_get_type($fontList, $index, FFI::addr($errorCode));
            ErrorHandler::check((int) $errorCode->cdata, 'pdf_oxide_font_get_type');
            return StringMarshaller::fromCString($cStr, true);
        } finally {
            unset($errorCode, $cStr);
        }
    }

    /**
     * Get font encoding by index.
     */
    public function pdfOxideFontGetEncoding(CData $fontList, int $index): string
    {
        $errorCode = $this->ffi->new('int32_t');
        try {
            $cStr = $this->ffi->pdf_oxide_font_get_encoding($fontList, $index, FFI::addr($errorCode));
            ErrorHandler::check((int) $errorCode->cdata, 'pdf_oxide_font_get_encoding');
            return StringMarshaller::fromCString($cStr, true);
        } finally {
            unset($errorCode, $cStr);
        }
    }

    /**
     * Check if font is embedded.
     */
    public function pdfOxideFontIsEmbedded(CData $fontList, int $index): bool
    {
        // C: int32_t pdf_oxide_font_is_embedded(const FfiFontList *fonts, int32_t index, int32_t *err)
        $errorCode = $this->ffi->new('int32_t');
        $embedded = $this->ffi->pdf_oxide_font_is_embedded($fontList, $index, FFI::addr($errorCode));
        ErrorHandler::check((int) $errorCode->cdata, 'pdf_oxide_font_is_embedded');
        return ((int) $embedded) !== 0;
    }

    /**
     * Check if font is subset.
     */
    public function pdfOxideFontIsSubset(CData $fontList, int $index): bool
    {
        $errorCode = $this->ffi->new('int32_t');
        $subset = $this->ffi->pdf_oxide_font_is_subset($fontList, $index, FFI::addr($errorCode));
        ErrorHandler::check((int) $errorCode->cdata, 'pdf_oxide_font_is_subset');
        return ((int) $subset) !== 0;
    }

    /**
     * Get font size by index.
     */
    public function pdfOxideFontGetSize(CData $fontList, int $index): float
    {
        $errorCode = $this->ffi->new('int32_t');
        $size = $this->ffi->pdf_oxide_font_get_size($fontList, $index, FFI::addr($errorCode));
        ErrorHandler::check((int) $errorCode->cdata, 'pdf_oxide_font_get_size');
        return (float) $size;
    }

    /**
     * Free font list.
     */
    public function pdfOxideFontListFree(CData $fontList): void
    {
        $this->ffi->pdf_oxide_font_list_free($fontList);
    }

    /**
     * Get image list count.
     */
    public function pdfOxideImageCount(CData $imageList): int
    {
        return (int) $this->ffi->pdf_oxide_image_count($imageList);
    }

    /**
     * Get image width by index.
     */
    public function pdfOxideImageGetWidth(CData $imageList, int $index): int
    {
        $errorCode = $this->ffi->new('int32_t');
        $w = $this->ffi->pdf_oxide_image_get_width($imageList, $index, FFI::addr($errorCode));
        ErrorHandler::check((int) $errorCode->cdata, 'pdf_oxide_image_get_width');
        return (int) $w;
    }

    /**
     * Get image height by index.
     */
    public function pdfOxideImageGetHeight(CData $imageList, int $index): int
    {
        $errorCode = $this->ffi->new('int32_t');
        $h = $this->ffi->pdf_oxide_image_get_height($imageList, $index, FFI::addr($errorCode));
        ErrorHandler::check((int) $errorCode->cdata, 'pdf_oxide_image_get_height');
        return (int) $h;
    }

    /**
     * Get image format by index.
     */
    public function pdfOxideImageGetFormat(CData $imageList, int $index): string
    {
        $errorCode = $this->ffi->new('int32_t');
        try {
            $cStr = $this->ffi->pdf_oxide_image_get_format($imageList, $index, FFI::addr($errorCode));
            ErrorHandler::check((int) $errorCode->cdata, 'pdf_oxide_image_get_format');
            return StringMarshaller::fromCString($cStr, true);
        } finally {
            unset($errorCode, $cStr);
        }
    }

    /**
     * Get image colorspace by index.
     */
    public function pdfOxideImageGetColorspace(CData $imageList, int $index): string
    {
        $errorCode = $this->ffi->new('int32_t');
        try {
            $cStr = $this->ffi->pdf_oxide_image_get_colorspace($imageList, $index, FFI::addr($errorCode));
            ErrorHandler::check((int) $errorCode->cdata, 'pdf_oxide_image_get_colorspace');
            return StringMarshaller::fromCString($cStr, true);
        } finally {
            unset($errorCode, $cStr);
        }
    }

    /**
     * Get image bits per component by index.
     */
    public function pdfOxideImageGetBitsPerComponent(CData $imageList, int $index): int
    {
        $errorCode = $this->ffi->new('int32_t');
        $bpc = $this->ffi->pdf_oxide_image_get_bits_per_component($imageList, $index, FFI::addr($errorCode));
        ErrorHandler::check((int) $errorCode->cdata, 'pdf_oxide_image_get_bits_per_component');
        return (int) $bpc;
    }

    /**
     * Get image data by index.
     */
    public function pdfOxideImageGetData(CData $imageList, int $index): string
    {
        $outSize = $this->ffi->new('int32_t');
        $errorCode = $this->ffi->new('int32_t');

        $dataPtr = $this->ffi->pdf_oxide_image_get_data(
            $imageList,
            $index,
            FFI::addr($outSize),
            FFI::addr($errorCode)
        );
        ErrorHandler::check((int) $errorCode->cdata, 'pdf_oxide_image_get_data');

        $size = (int) $outSize->cdata;
        if ($dataPtr === null || $size === 0) {
            return '';
        }
        $bytes = FFI::string($dataPtr, $size);
        // Owned uint8_t* — free via the cdylib's free_bytes.
        $this->ffi->free_bytes($this->ffi->cast('uint8_t*', $dataPtr));
        return $bytes;
    }

    /**
     * Get where the image is drawn on the page, in PDF user space.
     *
     * @return array{x: float, y: float, width: float, height: float}|null
     *         The placement box, or null when the image has no placement.
     */
    public function pdfOxideImageGetBbox(CData $imageList, int $index): ?array
    {
        $x = $this->ffi->new('float');
        $y = $this->ffi->new('float');
        $width = $this->ffi->new('float');
        $height = $this->ffi->new('float');
        $errorCode = $this->ffi->new('int32_t');

        // C: bool pdf_oxide_image_get_bbox(images, index, *x, *y, *w, *h, *err)
        // — false with err == 0 means the image has no placement.
        $hasBbox = $this->ffi->pdf_oxide_image_get_bbox(
            $imageList,
            $index,
            FFI::addr($x),
            FFI::addr($y),
            FFI::addr($width),
            FFI::addr($height),
            FFI::addr($errorCode)
        );
        ErrorHandler::check((int) $errorCode->cdata, 'pdf_oxide_image_get_bbox');
        if (! $hasBbox) {
            return null;
        }

        return [
            'x' => (float) $x->cdata,
            'y' => (float) $y->cdata,
            'width' => (float) $width->cdata,
            'height' => (float) $height->cdata,
        ];
    }

    /**
     * Get the image's rotation on the page in degrees (0 when drawn upright).
     */
    public function pdfOxideImageGetRotation(CData $imageList, int $index): int
    {
        $errorCode = $this->ffi->new('int32_t');
        $rotation = $this->ffi->pdf_oxide_image_get_rotation($imageList, $index, FFI::addr($errorCode));
        ErrorHandler::check((int) $errorCode->cdata, 'pdf_oxide_image_get_rotation');
        return (int) $rotation;
    }

    /**
     * Get the transformation matrix [a, b, c, d, e, f] in force when the
     * image was painted.
     *
     * @return list<float> Six floats.
     */
    public function pdfOxideImageGetMatrix(CData $imageList, int $index): array
    {
        $matrix = $this->ffi->new('float[6]');
        $errorCode = $this->ffi->new('int32_t');
        $this->ffi->pdf_oxide_image_get_matrix($imageList, $index, $matrix, FFI::addr($errorCode));
        ErrorHandler::check((int) $errorCode->cdata, 'pdf_oxide_image_get_matrix');

        $values = [];
        for ($i = 0; $i < 6; $i++) {
            $values[] = (float) $matrix[$i];
        }
        return $values;
    }

    /**
     * Free image list.
     */
    public function pdfOxideImageListFree(CData $imageList): void
    {
        $this->ffi->pdf_oxide_image_list_free($imageList);
    }

    /**
     * Get the number of words in a word list.
     */
    public function pdfOxideWordCount(CData $words): int
    {
        return (int) $this->ffi->pdf_oxide_word_count($words);
    }

    /**
     * Content-stream emission order of the word's originating span (draw
     * order during the Tj/TJ walk), independent of reading order.
     */
    public function pdfOxideWordGetSequence(CData $words, int $index): int
    {
        $errorCode = $this->ffi->new('int32_t');
        $sequence = $this->ffi->pdf_oxide_word_get_sequence($words, $index, FFI::addr($errorCode));
        ErrorHandler::check((int) $errorCode->cdata, 'pdf_oxide_word_get_sequence');
        return (int) $sequence;
    }

    /**
     * Rotation of the word's glyph run in degrees, snapped to a quadrant
     * (0 / 90 / 180 / -90). 90 means the text reads bottom-to-top on an
     * unrotated page.
     */
    public function pdfOxideWordGetRotation(CData $words, int $index): float
    {
        $errorCode = $this->ffi->new('int32_t');
        $rotation = $this->ffi->pdf_oxide_word_get_rotation($words, $index, FFI::addr($errorCode));
        ErrorHandler::check((int) $errorCode->cdata, 'pdf_oxide_word_get_rotation');
        return (float) $rotation;
    }

    /** The word's text. */
    public function pdfOxideWordGetText(CData $words, int $index): string
    {
        $errorCode = $this->ffi->new('int32_t');
        $text = $this->ffi->pdf_oxide_word_get_text($words, $index, FFI::addr($errorCode));
        ErrorHandler::check((int) $errorCode->cdata, 'pdf_oxide_word_get_text');
        return StringMarshaller::fromCString($text, true);
    }

    /**
     * The word's box in PDF user space.
     *
     * @return array{x: float, y: float, width: float, height: float}
     */
    public function pdfOxideWordGetBbox(CData $words, int $index): array
    {
        $errorCode = $this->ffi->new('int32_t');
        $x = $this->ffi->new('float');
        $y = $this->ffi->new('float');
        $w = $this->ffi->new('float');
        $h = $this->ffi->new('float');
        $this->ffi->pdf_oxide_word_get_bbox(
            $words,
            $index,
            FFI::addr($x),
            FFI::addr($y),
            FFI::addr($w),
            FFI::addr($h),
            FFI::addr($errorCode)
        );
        ErrorHandler::check((int) $errorCode->cdata, 'pdf_oxide_word_get_bbox');
        return ['x' => (float) $x->cdata, 'y' => (float) $y->cdata, 'width' => (float) $w->cdata, 'height' => (float) $h->cdata];
    }

    /** The name of the font the word is mostly set in. */
    public function pdfOxideWordGetFontName(CData $words, int $index): string
    {
        $errorCode = $this->ffi->new('int32_t');
        $name = $this->ffi->pdf_oxide_word_get_font_name($words, $index, FFI::addr($errorCode));
        ErrorHandler::check((int) $errorCode->cdata, 'pdf_oxide_word_get_font_name');
        return StringMarshaller::fromCString($name, true);
    }

    /** The word's font size in points. */
    public function pdfOxideWordGetFontSize(CData $words, int $index): float
    {
        $errorCode = $this->ffi->new('int32_t');
        $size = $this->ffi->pdf_oxide_word_get_font_size($words, $index, FFI::addr($errorCode));
        ErrorHandler::check((int) $errorCode->cdata, 'pdf_oxide_word_get_font_size');
        return (float) $size;
    }

    /** Whether the word is set in a bold face. */
    public function pdfOxideWordIsBold(CData $words, int $index): bool
    {
        $errorCode = $this->ffi->new('int32_t');
        $bold = $this->ffi->pdf_oxide_word_is_bold($words, $index, FFI::addr($errorCode));
        ErrorHandler::check((int) $errorCode->cdata, 'pdf_oxide_word_is_bold');
        return (bool) $bold;
    }

    /**
     * Free a word list handle.
     */
    public function pdfOxideWordListFree(CData $words): void
    {
        $this->ffi->pdf_oxide_word_list_free($words);
    }

    /**
     * Get the number of paths in a path list.
     */
    public function pdfOxidePathCount(CData $paths): int
    {
        return (int) $this->ffi->pdf_oxide_path_count($paths);
    }

    /**
     * Get the geometric bounding box of a path by index.
     */
    public function pdfOxidePathGetBbox(CData $paths, int $index): array
    {
        $x = $this->ffi->new('float');
        $y = $this->ffi->new('float');
        $width = $this->ffi->new('float');
        $height = $this->ffi->new('float');
        $errorCode = $this->ffi->new('int32_t');

        try {
            $this->ffi->pdf_oxide_path_get_bbox(
                $paths,
                $index,
                FFI::addr($x),
                FFI::addr($y),
                FFI::addr($width),
                FFI::addr($height),
                FFI::addr($errorCode)
            );
            ErrorHandler::check((int) $errorCode->cdata, 'pdf_oxide_path_get_bbox');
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
     * Get the rendered bounding box of a path by index: the geometric bbox
     * inflated by the stroke (half the line width on each side). Identical
     * to {@see pdfOxidePathGetBbox} for unstroked paths.
     */
    public function pdfOxidePathGetRenderedBbox(CData $paths, int $index): array
    {
        $x = $this->ffi->new('float');
        $y = $this->ffi->new('float');
        $width = $this->ffi->new('float');
        $height = $this->ffi->new('float');
        $errorCode = $this->ffi->new('int32_t');

        try {
            $this->ffi->pdf_oxide_path_get_rendered_bbox(
                $paths,
                $index,
                FFI::addr($x),
                FFI::addr($y),
                FFI::addr($width),
                FFI::addr($height),
                FFI::addr($errorCode)
            );
            ErrorHandler::check((int) $errorCode->cdata, 'pdf_oxide_path_get_rendered_bbox');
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
     * Free a path list handle.
     */
    public function pdfOxidePathListFree(CData $paths): void
    {
        $this->ffi->pdf_oxide_path_list_free($paths);
    }
}
