<?php

/*
 * Copyright 2025-2026 Yury Fedoseev and pdf_oxide contributors.
 * Licensed under MIT OR Apache-2.0.
 */

declare(strict_types=1);

namespace PdfOxide;

use FFI;
use FFI\CData;
use PdfOxide\Exceptions\InvalidStateException;
use PdfOxide\Exceptions\PdfException;
use PdfOxide\Exceptions\ValidationException;
use PdfOxide\FFI\Native;

/**
 * One page of a {@see DocumentBuilder}. Each call buffers an operation and
 * returns the page; {@see done()} commits it to its builder. Coordinates are
 * PDF points from the page's lower-left corner; colours are 0..1.
 */
final class PageBuilder
{
    /** Text alignment codes. */
    public const ALIGN = ['left' => 0, 'center' => 1, 'right' => 2];

    /** One-dimensional barcode type codes. */
    public const BARCODE = [
        'code128' => 0, 'code39' => 1, 'ean13' => 2, 'ean8' => 3,
        'upca' => 4, 'itf' => 5, 'code93' => 6, 'codabar' => 7,
    ];

    private ?CData $handle;

    /** @internal opened by {@see DocumentBuilder} */
    public function __construct(CData $handle, private readonly DocumentBuilder $builder)
    {
        $this->handle = $handle;
    }

    /** @internal */
    public function getHandle(): CData
    {
        if ($this->handle === null) {
            throw new InvalidStateException('PageBuilder is done or closed');
        }
        return $this->handle;
    }

    /** The font for later text: a standard font name or one registered with {@see DocumentBuilder::registerEmbeddedFont()}. */
    public function font(string $name, float $size): self
    {
        return $this->op('font', fn(FFI $ffi, CData $h, CData $e): int
            => $ffi->pdf_page_builder_font($h, Native::text($name), $size, $e));
    }

    /** Move the cursor to `($x, $y)`. */
    public function at(float $x, float $y): self
    {
        return $this->op('at', fn(FFI $ffi, CData $h, CData $e): int
            => $ffi->pdf_page_builder_at($h, $x, $y, $e));
    }

    /** Text at the cursor. */
    public function text(string $text): self
    {
        return $this->op('text', fn(FFI $ffi, CData $h, CData $e): int
            => $ffi->pdf_page_builder_text($h, Native::text($text), $e));
    }

    /** A wrapped paragraph. */
    public function paragraph(string $text): self
    {
        return $this->op('paragraph', fn(FFI $ffi, CData $h, CData $e): int
            => $ffi->pdf_page_builder_paragraph($h, Native::text($text), $e));
    }

    /** Vertical space. */
    public function space(float $points): self
    {
        return $this->op('space', fn(FFI $ffi, CData $h, CData $e): int
            => $ffi->pdf_page_builder_space($h, $points, $e));
    }

    /** A horizontal rule. */
    public function horizontalRule(): self
    {
        return $this->op('horizontalRule', fn(FFI $ffi, CData $h, CData $e): int
            => $ffi->pdf_page_builder_horizontal_rule($h, $e));
    }

    /** An inline run of text. */
    public function inline(string $text): self
    {
        return $this->op('inline', fn(FFI $ffi, CData $h, CData $e): int
            => $ffi->pdf_page_builder_inline($h, Native::text($text), $e));
    }

    /** A bold inline run. */
    public function inlineBold(string $text): self
    {
        return $this->op('inlineBold', fn(FFI $ffi, CData $h, CData $e): int
            => $ffi->pdf_page_builder_inline_bold($h, Native::text($text), $e));
    }

    /** An italic inline run. */
    public function inlineItalic(string $text): self
    {
        return $this->op('inlineItalic', fn(FFI $ffi, CData $h, CData $e): int
            => $ffi->pdf_page_builder_inline_italic($h, Native::text($text), $e));
    }

    /** A coloured inline run (0..1 components). */
    public function inlineColor(float $red, float $green, float $blue, string $text): self
    {
        return $this->op('inlineColor', fn(FFI $ffi, CData $h, CData $e): int
            => $ffi->pdf_page_builder_inline_color($h, $red, $green, $blue, Native::text($text), $e));
    }

    /** End the inline line. */
    public function newline(): self
    {
        return $this->op('newline', fn(FFI $ffi, CData $h, CData $e): int
            => $ffi->pdf_page_builder_newline($h, $e));
    }

    /** A footnote marker and its note. */
    public function footnote(string $refMark, string $note): self
    {
        return $this->op('footnote', fn(FFI $ffi, CData $h, CData $e): int
            => $ffi->pdf_page_builder_footnote($h, Native::text($refMark), Native::text($note), $e));
    }

    /** Link the previous text to a URL. */
    public function linkUrl(string $url): self
    {
        return $this->op('linkUrl', fn(FFI $ffi, CData $h, CData $e): int
            => $ffi->pdf_page_builder_link_url($h, Native::text($url), $e));
    }

    /** Link the previous text to a named destination ({@see DocumentBuilder::namedDestination()}). */
    public function linkNamed(string $destination): self
    {
        return $this->op('linkNamed', fn(FFI $ffi, CData $h, CData $e): int
            => $ffi->pdf_page_builder_link_named($h, Native::text($destination), $e));
    }

    /** Link the previous text to a JavaScript action. */
    public function linkJavascript(string $script): self
    {
        return $this->op('linkJavascript', fn(FFI $ffi, CData $h, CData $e): int
            => $ffi->pdf_page_builder_link_javascript($h, Native::text($script), $e));
    }

    /** JavaScript run when the page opens. */
    public function onOpen(string $script): self
    {
        return $this->op('onOpen', fn(FFI $ffi, CData $h, CData $e): int
            => $ffi->pdf_page_builder_on_open($h, Native::text($script), $e));
    }

    /** JavaScript run when the page closes. */
    public function onClose(string $script): self
    {
        return $this->op('onClose', fn(FFI $ffi, CData $h, CData $e): int
            => $ffi->pdf_page_builder_on_close($h, Native::text($script), $e));
    }

    /** Keystroke JavaScript of the previous field. */
    public function fieldKeystroke(string $script): self
    {
        return $this->op('fieldKeystroke', fn(FFI $ffi, CData $h, CData $e): int
            => $ffi->pdf_page_builder_field_keystroke($h, Native::text($script), $e));
    }

    /** Format JavaScript of the previous field. */
    public function fieldFormat(string $script): self
    {
        return $this->op('fieldFormat', fn(FFI $ffi, CData $h, CData $e): int
            => $ffi->pdf_page_builder_field_format($h, Native::text($script), $e));
    }

    /** Validation JavaScript of the previous field. */
    public function fieldValidate(string $script): self
    {
        return $this->op('fieldValidate', fn(FFI $ffi, CData $h, CData $e): int
            => $ffi->pdf_page_builder_field_validate($h, Native::text($script), $e));
    }

    /** Calculation JavaScript of the previous field. */
    public function fieldCalculate(string $script): self
    {
        return $this->op('fieldCalculate', fn(FFI $ffi, CData $h, CData $e): int
            => $ffi->pdf_page_builder_field_calculate($h, Native::text($script), $e));
    }

    /** Highlight the previous text. */
    public function highlight(float $red, float $green, float $blue): self
    {
        return $this->op('highlight', fn(FFI $ffi, CData $h, CData $e): int
            => $ffi->pdf_page_builder_highlight($h, $red, $green, $blue, $e));
    }

    /** Underline the previous text. */
    public function underline(float $red, float $green, float $blue): self
    {
        return $this->op('underline', fn(FFI $ffi, CData $h, CData $e): int
            => $ffi->pdf_page_builder_underline($h, $red, $green, $blue, $e));
    }

    /** Strike out the previous text. */
    public function strikeout(float $red, float $green, float $blue): self
    {
        return $this->op('strikeout', fn(FFI $ffi, CData $h, CData $e): int
            => $ffi->pdf_page_builder_strikeout($h, $red, $green, $blue, $e));
    }

    /** Squiggly-underline the previous text. */
    public function squiggly(float $red, float $green, float $blue): self
    {
        return $this->op('squiggly', fn(FFI $ffi, CData $h, CData $e): int
            => $ffi->pdf_page_builder_squiggly($h, $red, $green, $blue, $e));
    }

    /** A note on the previous text. */
    public function stickyNote(string $text): self
    {
        return $this->op('stickyNote', fn(FFI $ffi, CData $h, CData $e): int
            => $ffi->pdf_page_builder_sticky_note($h, Native::text($text), $e));
    }

    /** A note at `($x, $y)`. */
    public function stickyNoteAt(float $x, float $y, string $text): self
    {
        return $this->op('stickyNoteAt', fn(FFI $ffi, CData $h, CData $e): int
            => $ffi->pdf_page_builder_sticky_note_at($h, $x, $y, Native::text($text), $e));
    }

    /** A diagonal watermark. */
    public function watermark(string $text): self
    {
        return $this->op('watermark', fn(FFI $ffi, CData $h, CData $e): int
            => $ffi->pdf_page_builder_watermark($h, Native::text($text), $e));
    }

    /** The CONFIDENTIAL watermark. */
    public function watermarkConfidential(): self
    {
        return $this->op('watermarkConfidential', fn(FFI $ffi, CData $h, CData $e): int
            => $ffi->pdf_page_builder_watermark_confidential($h, $e));
    }

    /** The DRAFT watermark. */
    public function watermarkDraft(): self
    {
        return $this->op('watermarkDraft', fn(FFI $ffi, CData $h, CData $e): int
            => $ffi->pdf_page_builder_watermark_draft($h, $e));
    }

    /** A stamp annotation (Approved, Draft, Confidential, ...; another name is a custom stamp). */
    public function stamp(string $typeName): self
    {
        return $this->op('stamp', fn(FFI $ffi, CData $h, CData $e): int
            => $ffi->pdf_page_builder_stamp($h, Native::text($typeName), $e));
    }

    /** A free-text annotation. */
    public function freetext(float $x, float $y, float $width, float $height, string $text): self
    {
        return $this->op('freetext', fn(FFI $ffi, CData $h, CData $e): int
            => $ffi->pdf_page_builder_freetext($h, $x, $y, $width, $height, Native::text($text), $e));
    }

    /** A text field. */
    public function textField(string $name, float $x, float $y, float $width, float $height, ?string $defaultValue = null): self
    {
        return $this->op('textField', fn(FFI $ffi, CData $h, CData $e): int
            => $ffi->pdf_page_builder_text_field($h, Native::text($name), $x, $y, $width, $height, Native::text($defaultValue), $e));
    }

    /** A check box. */
    public function checkbox(string $name, float $x, float $y, float $width, float $height, bool $checked = false): self
    {
        return $this->op('checkbox', fn(FFI $ffi, CData $h, CData $e): int
            => $ffi->pdf_page_builder_checkbox($h, Native::text($name), $x, $y, $width, $height, $checked ? 1 : 0, $e));
    }

    /** A push button. */
    public function pushButton(string $name, float $x, float $y, float $width, float $height, string $caption): self
    {
        return $this->op('pushButton', fn(FFI $ffi, CData $h, CData $e): int
            => $ffi->pdf_page_builder_push_button($h, Native::text($name), $x, $y, $width, $height, Native::text($caption), $e));
    }

    /** An empty signature field. */
    public function signatureField(string $name, float $x, float $y, float $width, float $height): self
    {
        return $this->op('signatureField', fn(FFI $ffi, CData $h, CData $e): int
            => $ffi->pdf_page_builder_signature_field($h, Native::text($name), $x, $y, $width, $height, $e));
    }

    /** A QR code. */
    public function barcodeQr(string $data, float $x, float $y, float $size): self
    {
        return $this->op('barcodeQr', fn(FFI $ffi, CData $h, CData $e): int
            => $ffi->pdf_page_builder_barcode_qr($h, Native::text($data), $x, $y, $size, $e));
    }

    /** A rectangle outline. */
    public function rect(float $x, float $y, float $width, float $height): self
    {
        return $this->op('rect', fn(FFI $ffi, CData $h, CData $e): int
            => $ffi->pdf_page_builder_rect($h, $x, $y, $width, $height, $e));
    }

    /** A filled rectangle. */
    public function filledRect(float $x, float $y, float $width, float $height, float $red, float $green, float $blue): self
    {
        return $this->op('filledRect', fn(FFI $ffi, CData $h, CData $e): int
            => $ffi->pdf_page_builder_filled_rect($h, $x, $y, $width, $height, $red, $green, $blue, $e));
    }

    /** A line. */
    public function line(float $x1, float $y1, float $x2, float $y2): self
    {
        return $this->op('line', fn(FFI $ffi, CData $h, CData $e): int
            => $ffi->pdf_page_builder_line($h, $x1, $y1, $x2, $y2, $e));
    }

    /** A stroked rectangle. */
    public function strokeRect(float $x, float $y, float $width, float $height, float $lineWidth, float $red, float $green, float $blue): self
    {
        return $this->op('strokeRect', fn(FFI $ffi, CData $h, CData $e): int
            => $ffi->pdf_page_builder_stroke_rect($h, $x, $y, $width, $height, $lineWidth, $red, $green, $blue, $e));
    }

    /** A stroked line. */
    public function strokeLine(float $x1, float $y1, float $x2, float $y2, float $lineWidth, float $red, float $green, float $blue): self
    {
        return $this->op('strokeLine', fn(FFI $ffi, CData $h, CData $e): int
            => $ffi->pdf_page_builder_stroke_line($h, $x1, $y1, $x2, $y2, $lineWidth, $red, $green, $blue, $e));
    }

    /** Continue on a new page of the same size; later calls draw there. */
    public function newPageSameSize(): self
    {
        return $this->op('newPageSameSize', fn(FFI $ffi, CData $h, CData $e): int
            => $ffi->pdf_page_builder_new_page_same_size($h, $e));
    }

    /** A heading of level 1..6. */
    public function heading(int $level, string $text): self
    {
        if ($level < 1 || $level > 6) {
            throw new ValidationException('heading level must be 1..6');
        }
        return $this->op('heading', fn(FFI $ffi, CData $h, CData $e): int
            => $ffi->pdf_page_builder_heading($h, $level, Native::text($text), $e));
    }

    /** Text laid out in `$count` balanced columns `$gap` points apart. */
    public function columns(int $count, float $gap, string $text): self
    {
        if ($count < 1) {
            throw new ValidationException('column count must be positive');
        }
        Native::count32($count, 'columns', 'column count');
        return $this->op('columns', fn(FFI $ffi, CData $h, CData $e): int
            => $ffi->pdf_page_builder_columns($h, $count, $gap, Native::text($text), $e));
    }

    /** Text in a box, aligned `left`, `center` or `right`. */
    public function textInRect(float $x, float $y, float $width, float $height, string $text, string $align = 'left'): self
    {
        $code = self::code(self::ALIGN, $align, 'align');
        return $this->op('textInRect', fn(FFI $ffi, CData $h, CData $e): int
            => $ffi->pdf_page_builder_text_in_rect($h, $x, $y, $width, $height, Native::text($text), $code, $e));
    }

    /** Link the previous text to a 0-based page. */
    public function linkPage(int $pageIndex): self
    {
        if ($pageIndex < 0) {
            throw new ValidationException('pageIndex must be >= 0');
        }
        return $this->op('linkPage', fn(FFI $ffi, CData $h, CData $e): int
            => $ffi->pdf_page_builder_link_page($h, $pageIndex, $e));
    }

    /**
     * A drop-down list of `$options`.
     *
     * @param list<string> $options
     */
    public function comboBox(
        string $name,
        float $x,
        float $y,
        float $width,
        float $height,
        array $options,
        ?string $selected = null,
    ): self {
        [$arr, $keep] = Native::stringArray($options);
        $n = count($options);
        $this->op('comboBox', fn(FFI $ffi, CData $h, CData $e): int
            => $ffi->pdf_page_builder_combo_box($h, Native::text($name), $x, $y, $width, $height, $arr, $n, Native::text($selected), $e));
        unset($keep);
        return $this;
    }

    /**
     * A radio-button group; each button is `[value, x, y, width, height]`.
     *
     * @param list<array{0: string, 1: float|int, 2: float|int, 3: float|int, 4: float|int}> $buttons
     */
    public function radioGroup(string $name, array $buttons, ?string $selected = null): self
    {
        if ($buttons === [] || !array_is_list($buttons)) {
            throw new ValidationException('a radio group needs a list of buttons');
        }
        // Every button is exactly [value, x, y, width, height]: the library
        // reads count values from each of the five arrays.
        foreach ($buttons as $button) {
            if (!is_array($button) || !array_is_list($button) || count($button) !== 5
                || !is_scalar($button[0]) || !is_numeric($button[1]) || !is_numeric($button[2])
                || !is_numeric($button[3]) || !is_numeric($button[4])) {
                throw new ValidationException('each radio button must be [value, x, y, width, height]');
            }
        }
        [$values, $keep] = Native::stringArray(array_column($buttons, 0));
        $xs = Native::floatArray(array_column($buttons, 1));
        $ys = Native::floatArray(array_column($buttons, 2));
        $ws = Native::floatArray(array_column($buttons, 3));
        $hs = Native::floatArray(array_column($buttons, 4));
        $n = count($buttons);
        $this->op('radioGroup', fn(FFI $ffi, CData $h, CData $e): int
            => $ffi->pdf_page_builder_radio_group($h, Native::text($name), $values, $xs, $ys, $ws, $hs, $n, Native::text($selected), $e));
        unset($keep);
        return $this;
    }

    /** A one-dimensional barcode; `$type` is a key of {@see BARCODE}. */
    public function barcode1d(string $type, string $data, float $x, float $y, float $width, float $height): self
    {
        $code = self::code(self::BARCODE, $type, 'barcode type');
        return $this->op('barcode1d', fn(FFI $ffi, CData $h, CData $e): int
            => $ffi->pdf_page_builder_barcode_1d($h, $code, Native::text($data), $x, $y, $width, $height, $e));
    }

    /**
     * An image (JPEG, PNG or WebP bytes); with `$alt`, tagged with that
     * alternative text.
     */
    public function image(string $bytes, float $x, float $y, float $width, float $height, ?string $alt = null): self
    {
        $buf = Native::bytes($bytes);
        $len = strlen($bytes);
        if ($alt === null) {
            return $this->op('image', fn(FFI $ffi, CData $h, CData $e): int
                => $ffi->pdf_page_builder_image($h, $buf, $len, $x, $y, $width, $height, $e));
        }
        return $this->op('image', fn(FFI $ffi, CData $h, CData $e): int
            => $ffi->pdf_page_builder_image_with_alt($h, $buf, $len, $x, $y, $width, $height, Native::text($alt), $e));
    }

    /** An image marked as an artifact (decoration, not content). */
    public function imageArtifact(string $bytes, float $x, float $y, float $width, float $height): self
    {
        $buf = Native::bytes($bytes);
        $len = strlen($bytes);
        return $this->op('imageArtifact', fn(FFI $ffi, CData $h, CData $e): int
            => $ffi->pdf_page_builder_image_artifact($h, $buf, $len, $x, $y, $width, $height, $e));
    }

    /**
     * A dashed rectangle outline.
     *
     * @param list<float|int> $dash
     */
    public function strokeRectDashed(
        float $x,
        float $y,
        float $width,
        float $height,
        float $lineWidth,
        float $red,
        float $green,
        float $blue,
        array $dash,
        float $phase,
    ): self {
        $arr = Native::floatArray($dash);
        $n = count($dash);
        return $this->op('strokeRectDashed', fn(FFI $ffi, CData $h, CData $e): int
            => $ffi->pdf_page_builder_stroke_rect_dashed(
                $h,
                $x,
                $y,
                $width,
                $height,
                $lineWidth,
                $red,
                $green,
                $blue,
                $arr,
                $n,
                $phase,
                $e
            ));
    }

    /**
     * A dashed line.
     *
     * @param list<float|int> $dash
     */
    public function strokeLineDashed(
        float $x1,
        float $y1,
        float $x2,
        float $y2,
        float $lineWidth,
        float $red,
        float $green,
        float $blue,
        array $dash,
        float $phase,
    ): self {
        $arr = Native::floatArray($dash);
        $n = count($dash);
        return $this->op('strokeLineDashed', fn(FFI $ffi, CData $h, CData $e): int
            => $ffi->pdf_page_builder_stroke_line_dashed(
                $h,
                $x1,
                $y1,
                $x2,
                $y2,
                $lineWidth,
                $red,
                $green,
                $blue,
                $arr,
                $n,
                $phase,
                $e
            ));
    }

    /**
     * A table of `$rows` (lists of cell text), one width and alignment
     * (`left`, `center`, `right`) per column; `$header` makes the first row a
     * header.
     *
     * @param list<float|int> $widths
     * @param list<string> $aligns
     * @param list<list<string>> $rows
     */
    public function table(array $widths, array $aligns, array $rows, bool $header = false): self
    {
        $n = count($widths);
        if (count($aligns) !== $n) {
            throw new ValidationException('aligns must match widths');
        }
        $flat = [];
        foreach ($rows as $row) {
            if (!is_array($row) || count($row) !== $n) {
                throw new ValidationException("each row must be a list of {$n} cells");
            }
            foreach ($row as $cell) {
                if (!is_scalar($cell) && $cell !== null) {
                    throw new ValidationException('a table cell must be a single value, not a collection');
                }
                $flat[] = (string) $cell;
            }
        }
        // The library reads exactly rows x columns cells.
        if (count($flat) !== count($rows) * $n) {
            throw new ValidationException('cell count does not match rows x columns');
        }
        [$cells, $keep] = Native::stringArray($flat);
        $w = Native::floatArray($widths);
        $a = Native::int32Array(array_map(fn(string $al): int => self::code(self::ALIGN, $al, 'align'), $aligns));
        $nRows = count($rows);
        $hdr = $header ? 1 : 0;
        $this->op('table', fn(FFI $ffi, CData $h, CData $e): int
            => $ffi->pdf_page_builder_table($h, $n, $w, $a, $nRows, $cells, $hdr, $e));
        unset($keep);
        return $this;
    }

    /**
     * Begin a table written a row at a time. `$mode` is `fixed` (the given
     * widths) or `sample` (widths measured over the first `$sampleRows` rows,
     * within `$minColWidth`..`$maxColWidth`); `$maxRowspan` above 1 lets a cell
     * span rows. With `$fill`, the {@see StreamingTable} is passed to it and
     * finished when it returns and the page is returned; without it the table
     * is returned.
     *
     * @param list<string> $headers
     * @param list<float|int> $widths
     * @param list<string> $aligns
     * @param (callable(StreamingTable): mixed)|null $fill
     */
    public function streamingTable(
        array $headers,
        array $widths,
        array $aligns,
        bool $repeatHeader = true,
        ?callable $fill = null,
        string $mode = 'fixed',
        int $sampleRows = 0,
        float $minColWidth = 0.0,
        float $maxColWidth = 0.0,
        int $maxRowspan = 0,
    ): self|StreamingTable {
        $n = count($headers);
        if (count($widths) !== $n || count($aligns) !== $n) {
            throw new ValidationException('headers, widths and aligns must have the same length');
        }
        $modeCode = self::code(['fixed' => 0, 'sample' => 1], $mode, 'mode');
        Native::count($sampleRows, 'streamingTable', 'sampleRows');
        Native::count($maxRowspan, 'streamingTable', 'maxRowspan');
        [$hdrs, $keep] = Native::stringArray($headers);
        $w = Native::floatArray($widths);
        $a = Native::int32Array(array_map(fn(string $al): int => self::code(self::ALIGN, $al, 'align'), $aligns));
        $repeat = $repeatHeader ? 1 : 0;
        if ($modeCode === 0 && $maxRowspan === 0) {
            $this->op('streamingTable', fn(FFI $ffi, CData $h, CData $e): int
                => $ffi->pdf_page_builder_streaming_table_begin($h, $n, $hdrs, $w, $a, $repeat, $e));
        } else {
            $this->op('streamingTable', fn(FFI $ffi, CData $h, CData $e): int
                => $ffi->pdf_page_builder_streaming_table_begin_v2(
                    $h,
                    $n,
                    $hdrs,
                    $w,
                    $a,
                    $repeat,
                    $modeCode,
                    $sampleRows,
                    $minColWidth,
                    $maxColWidth,
                    $maxRowspan,
                    $e
                ));
        }
        unset($keep);
        $table = new StreamingTable($this);
        if ($fill === null) {
            return $table;
        }
        $fill($table);
        $table->finish();
        return $this;
    }

    /**
     * Commit the page to its builder.
     *
     * @throws PdfException when the page cannot be committed; the page is then freed
     */
    public function done(): DocumentBuilder
    {
        try {
            $this->op('done', fn(FFI $ffi, CData $h, CData $e): int => $ffi->pdf_page_builder_done($h, $e));
        } catch (PdfException $e) {
            $this->close();
            throw $e;
        }
        $this->handle = null;
        return $this->builder;
    }

    public function isOpen(): bool
    {
        return $this->handle !== null;
    }

    /** Drop the page without committing it. Idempotent. */
    public function close(): void
    {
        if ($this->handle !== null) {
            $ffi = Native::ffi();
            $ffi->pdf_page_builder_free($this->handle);
            $this->handle = null;
        }
    }

    /** Not copyable: a copy would free the same native handle again. */
    private function __clone() {}

    public function __destruct()
    {
        $this->close();
    }

    /**
     * @internal
     * @param callable(FFI, CData, CData): int $call
     */
    public function op(string $op, callable $call): self
    {
        $err = Native::err();
        $rc = $call(Native::ffi(), $this->getHandle(), FFI::addr($err));
        Native::check($err, $op, $rc !== 0);
        return $this;
    }

    /** @param array<string, int> $codes */
    private static function code(array $codes, string $key, string $what): int
    {
        if (!array_key_exists($key, $codes)) {
            throw new ValidationException("{$what} must be one of " . implode(', ', array_keys($codes)) . ", got {$key}");
        }
        return $codes[$key];
    }
}
