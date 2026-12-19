<?php

declare(strict_types=1);

namespace PdfOxide\Tests\Integration;

use FFI;
use FFI\CData;
use PdfOxide\FFI\Native;
use PdfOxide\PdfDocument;

/**
 * The word, line, table and character reads (one native call per list)
 * answer, field for field, what the per-field C getters answer on the same
 * page; the record types have the layout the library writes; and a table
 * cell past the end of its row reads as empty.
 */
final class ListReadsMatchThePerFieldGettersTest extends IntegrationTestCase
{
    private int $absent = 0;

    private static function take(?CData $p): string
    {
        return (string) Native::takeString($p);
    }

    /** @return array{x: float, y: float, width: float, height: float} */
    private static function bbox(string $fn, CData $list, int $i): array
    {
        $ffi = Native::ffi();
        $out = [$ffi->new('float'), $ffi->new('float'), $ffi->new('float'), $ffi->new('float')];
        $err = Native::err();
        $ffi->$fn($list, $i, FFI::addr($out[0]), FFI::addr($out[1]), FFI::addr($out[2]), FFI::addr($out[3]), FFI::addr($err));
        return Native::box($out[0], $out[1], $out[2], $out[3]);
    }

    /** @return list<float> */
    private static function floats(CData $a, int $n): array
    {
        $out = [];
        for ($k = 0; $k < $n; $k++) {
            $out[] = $a[$k];
        }
        return $out;
    }

    private function checkPage(string $path): int
    {
        $ffi = Native::ffi();
        $err = Native::err();
        $e = FFI::addr($err);
        $doc = PdfDocument::open($path);
        $raw = $ffi->pdf_document_open($path, $e);
        try {
            $words = $doc->words(0);
            $wl = $ffi->pdf_document_extract_words($raw, 0, $e);
            $this->assertSame((int) $ffi->pdf_oxide_word_count($wl), count($words));
            foreach ($words as $i => $w) {
                $box = self::bbox('pdf_oxide_word_get_bbox', $wl, $i);
                $this->assertSame(self::take($ffi->pdf_oxide_word_get_text($wl, $i, $e)), $w->text);
                $this->assertSame([$box['x'], $box['y'], $box['width'], $box['height']], [$w->x, $w->y, $w->width, $w->height]);
                $this->assertSame(self::take($ffi->pdf_oxide_word_get_font_name($wl, $i, $e)), $w->fontName);
                $this->assertSame($ffi->pdf_oxide_word_get_font_size($wl, $i, $e), $w->fontSize);
                $this->assertSame((bool) $ffi->pdf_oxide_word_is_bold($wl, $i, $e), $w->bold);
            }
            $ffi->pdf_oxide_word_list_free($wl);

            $lines = $doc->textLines(0);
            $ll = $ffi->pdf_document_extract_text_lines($raw, 0, $e);
            $this->assertSame((int) $ffi->pdf_oxide_line_count($ll), count($lines));
            foreach ($lines as $i => $l) {
                $this->assertSame([
                    'text' => self::take($ffi->pdf_oxide_line_get_text($ll, $i, $e)),
                    'bbox' => self::bbox('pdf_oxide_line_get_bbox', $ll, $i),
                    'word_count' => (int) $ffi->pdf_oxide_line_get_word_count($ll, $i, $e),
                ], $l);
            }
            $ffi->pdf_oxide_line_list_free($ll);

            $tables = $doc->tables(0);
            $tl = $ffi->pdf_document_extract_tables($raw, 0, $e);
            $this->assertSame((int) $ffi->pdf_oxide_table_count($tl), count($tables));
            foreach ($tables as $t => $table) {
                $this->assertSame((bool) $ffi->pdf_oxide_table_has_header($tl, $t, $e), $table['header']);
                foreach ($table['rows'] as $r => $row) {
                    foreach ($row as $c => $cell) {
                        $err->cdata = 0;
                        $p = $ffi->pdf_oxide_table_get_cell_text($tl, $t, $r, $c, $e);
                        if (Native::isNull($p)) {
                            // A cell past the end of a short row: the getter
                            // answers code 6, the list read an empty cell.
                            $this->assertSame(6, $err->cdata);
                            $this->assertSame('', $cell);
                            $this->absent++;
                        } else {
                            $this->assertSame(self::take($p), $cell);
                        }
                    }
                }
            }
            $ffi->pdf_oxide_table_list_free($tl);

            $chars = $doc->chars(0);
            $cl = $ffi->pdf_document_extract_chars_with_reading_order($raw, 0, 0, $e);
            $this->assertSame((int) $ffi->pdf_oxide_char_count($cl), count($chars));
            $m = $ffi->new('float[6]');
            $rgb = $ffi->new('float[3]');
            $v = $ffi->new('float');
            foreach ($chars as $i => $c) {
                $this->assertSame($ffi->pdf_oxide_char_get_char($cl, $i, $e), $c['char']);
                $this->assertSame(self::bbox('pdf_oxide_char_get_bbox', $cl, $i), $c['bbox']);
                $this->assertSame(self::take($ffi->pdf_oxide_char_get_font_name($cl, $i, $e)), $c['font_name']);
                $this->assertSame($ffi->pdf_oxide_char_get_font_size($cl, $i, $e), $c['font_size']);
                $this->assertSame($ffi->pdf_oxide_char_get_synthetic($cl, $i, $e), $c['synthetic']);
                $this->assertSame($ffi->pdf_oxide_char_get_ascent($cl, $i, $e), $c['ascent']);
                $this->assertSame($ffi->pdf_oxide_char_get_descent($cl, $i, $e), $c['descent']);
                $this->assertSame($ffi->pdf_oxide_char_get_rendered_advance($cl, $i, $e), $c['rendered_advance']);
                $this->assertSame($ffi->pdf_oxide_char_get_sequence($cl, $i, $e), $c['sequence']);
                $this->assertSame($ffi->pdf_oxide_char_get_matrix($cl, $i, $m, $e) ? self::floats($m, 6) : null, $c['matrix']);
                $this->assertSame($ffi->pdf_oxide_char_get_font_ascent($cl, $i, FFI::addr($v), $e) ? $v->cdata : null, $c['font_ascent']);
                $this->assertSame($ffi->pdf_oxide_char_get_font_descent($cl, $i, FFI::addr($v), $e) ? $v->cdata : null, $c['font_descent']);
                $ffi->pdf_oxide_char_get_color($cl, $i, $rgb, $e);
                $this->assertSame(self::floats($rgb, 3), $c['color']);
                $this->assertSame($ffi->pdf_oxide_char_get_stroke_color($cl, $i, $rgb, $e) ? self::floats($rgb, 3) : null, $c['stroke_color']);
                $this->assertSame($ffi->pdf_oxide_char_get_render_mode($cl, $i, $e), $c['render_mode']);
            }
            $ffi->pdf_oxide_char_list_free($cl);
            return count($tables);
        } finally {
            $ffi->pdf_document_free($raw);
            $doc->close();
        }
    }

    public function testListReadsAnswerWhatThePerFieldGettersAnswer(): void
    {
        $this->checkPage($this->fixture('read_surface.pdf'));
        $this->assertGreaterThan(0, $this->checkPage($this->fixture('multi_column_table.pdf')));
        // A merged cell leaves its row short of the table's columns.
        $this->checkPage($this->fixture('merged_cell_table.pdf'));
        $this->assertSame(2, $this->absent);
    }

    public function testRecordTypesHaveTheLibrarysLayout(): void
    {
        if (PHP_INT_SIZE !== 8) {
            $this->markTestSkipped('the record sizes below are a 64-bit layout');
        }
        $ffi = Native::ffi();
        $this->assertSame(16, FFI::sizeof($ffi->type('PdfOxideStr')));
        $this->assertSame(72, FFI::sizeof($ffi->type('PdfOxideWordRecord')));
        $this->assertSame(128, FFI::sizeof($ffi->type('PdfOxideCharRecord')));
        $this->assertSame(40, FFI::sizeof($ffi->type('PdfOxideLineRecord')));
        $this->assertSame(24, FFI::sizeof($ffi->type('PdfOxideTableRecord')));
    }

    public function testAnAbsentStringReadsAsNull(): void
    {
        // A table read turns it into an empty cell, in every binding.
        $this->assertNull(Native::borrowedString(Native::ffi()->new('PdfOxideStr')));
    }
}
