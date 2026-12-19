// The word, character, line and table reads (one native call per list)
// answer, field for field, what the per-field C getters answer on the same
// page. A record field the binding's struct places differently from the
// library fails here.
import 'dart:ffi';
import 'dart:io';

import 'package:ffi/ffi.dart';
import 'package:pdf_oxide/pdf_oxide.dart';
import 'package:test/test.dart';

typedef _Open = Pointer<Void> Function(Pointer<Utf8>, Pointer<Int32>);
typedef _OpenC = Pointer<Void> Function(Pointer<Utf8>, Pointer<Int32>);
typedef _Extract = Pointer<Void> Function(Pointer<Void>, int, Pointer<Int32>);
typedef _ExtractC =
    Pointer<Void> Function(Pointer<Void>, Int32, Pointer<Int32>);
typedef _Extract2 =
    Pointer<Void> Function(Pointer<Void>, int, int, Pointer<Int32>);
typedef _Extract2C =
    Pointer<Void> Function(Pointer<Void>, Int32, Int32, Pointer<Int32>);
typedef _Free = void Function(Pointer<Void>);
typedef _FreeC = Void Function(Pointer<Void>);
typedef _Count = int Function(Pointer<Void>);
typedef _CountC = Int32 Function(Pointer<Void>);
typedef _Str = Pointer<Utf8> Function(Pointer<Void>, int, Pointer<Int32>);
typedef _StrC = Pointer<Utf8> Function(Pointer<Void>, Int32, Pointer<Int32>);
typedef _F32 = double Function(Pointer<Void>, int, Pointer<Int32>);
typedef _F32C = Float Function(Pointer<Void>, Int32, Pointer<Int32>);
typedef _I64 = int Function(Pointer<Void>, int, Pointer<Int32>);
typedef _I64C = Int64 Function(Pointer<Void>, Int32, Pointer<Int32>);
typedef _U64C = Uint64 Function(Pointer<Void>, Int32, Pointer<Int32>);
typedef _U32C = Uint32 Function(Pointer<Void>, Int32, Pointer<Int32>);
typedef _I32C = Int32 Function(Pointer<Void>, Int32, Pointer<Int32>);
typedef _U8C = Uint8 Function(Pointer<Void>, Int32, Pointer<Int32>);
typedef _Bool = bool Function(Pointer<Void>, int, Pointer<Int32>);
typedef _BoolC = Bool Function(Pointer<Void>, Int32, Pointer<Int32>);
typedef _Bbox =
    void Function(
      Pointer<Void>,
      int,
      Pointer<Float>,
      Pointer<Float>,
      Pointer<Float>,
      Pointer<Float>,
      Pointer<Int32>,
    );
typedef _BboxC =
    Void Function(
      Pointer<Void>,
      Int32,
      Pointer<Float>,
      Pointer<Float>,
      Pointer<Float>,
      Pointer<Float>,
      Pointer<Int32>,
    );
typedef _Out =
    bool Function(Pointer<Void>, int, Pointer<Float>, Pointer<Int32>);
typedef _OutC =
    Bool Function(Pointer<Void>, Int32, Pointer<Float>, Pointer<Int32>);
typedef _Cell =
    Pointer<Utf8> Function(Pointer<Void>, int, int, int, Pointer<Int32>);
typedef _CellC =
    Pointer<Utf8> Function(Pointer<Void>, Int32, Int32, Int32, Pointer<Int32>);

String _fixture(String name) {
  var dir = Directory.current.absolute;
  while (true) {
    final f = File('${dir.path}/tests/fixtures/$name');
    if (f.existsSync()) return f.path;
    final parent = dir.parent;
    if (parent.path == dir.path) throw StateError('$name not found');
    dir = parent;
  }
}

void main() {
  final lib = DynamicLibrary.open(
    Platform.environment['PDF_OXIDE_LIB_PATH'] ??
        '../target/release/${Platform.isMacOS
            ? 'libpdf_oxide.dylib'
            : Platform.isWindows
            ? 'pdf_oxide.dll'
            : 'libpdf_oxide.so'}',
  );
  final code = calloc<Int32>();
  final f = calloc<Float>(6);
  tearDownAll(() {
    calloc.free(code);
    calloc.free(f);
  });
  final freeString = lib
      .lookupFunction<
        Void Function(Pointer<Utf8>),
        void Function(Pointer<Utf8>)
      >('free_string');
  String take(Pointer<Utf8> p) {
    final s = p.toDartString();
    freeString(p);
    return s;
  }

  List<double> bbox(_Bbox get, Pointer<Void> list, int i) {
    get(list, i, f, f + 1, f + 2, f + 3, code);
    return [f[0], f[1], f[2], f[3]];
  }

  var absent = 0;
  int checkPage(String path) {
    final doc = PdfDocument.open(path);
    final cPath = path.toNativeUtf8();
    final raw = lib.lookupFunction<_OpenC, _Open>('pdf_document_open')(
      cPath,
      code,
    );
    calloc.free(cPath);
    try {
      final words = doc.extractWords(0);
      final wl = lib.lookupFunction<_ExtractC, _Extract>(
        'pdf_document_extract_words',
      )(raw, 0, code);
      expect(
        words.length,
        lib.lookupFunction<_CountC, _Count>('pdf_oxide_word_count')(wl),
      );
      for (var i = 0; i < words.length; i++) {
        final w = words[i];
        expect(
          w.text,
          take(
            lib.lookupFunction<_StrC, _Str>('pdf_oxide_word_get_text')(
              wl,
              i,
              code,
            ),
          ),
        );
        expect(
          w.fontName,
          take(
            lib.lookupFunction<_StrC, _Str>('pdf_oxide_word_get_font_name')(
              wl,
              i,
              code,
            ),
          ),
        );
        expect(
          [w.bbox.x, w.bbox.y, w.bbox.width, w.bbox.height],
          bbox(
            lib.lookupFunction<_BboxC, _Bbox>('pdf_oxide_word_get_bbox'),
            wl,
            i,
          ),
        );
        expect(
          w.fontSize,
          lib.lookupFunction<_F32C, _F32>('pdf_oxide_word_get_font_size')(
            wl,
            i,
            code,
          ),
        );
        expect(
          w.bold,
          lib.lookupFunction<_BoolC, _Bool>('pdf_oxide_word_is_bold')(
            wl,
            i,
            code,
          ),
        );
        expect(
          w.sequence,
          lib.lookupFunction<_I64C, _I64>('pdf_oxide_word_get_sequence')(
            wl,
            i,
            code,
          ),
        );
        expect(
          w.rotationDegrees,
          lib.lookupFunction<_F32C, _F32>('pdf_oxide_word_get_rotation')(
            wl,
            i,
            code,
          ),
        );
      }
      lib.lookupFunction<_FreeC, _Free>('pdf_oxide_word_list_free')(wl);

      final chars = doc.extractChars(0);
      final cl = lib.lookupFunction<_Extract2C, _Extract2>(
        'pdf_document_extract_chars_with_reading_order',
      )(raw, 0, 0, code);
      expect(
        chars.length,
        lib.lookupFunction<_CountC, _Count>('pdf_oxide_char_count')(cl),
      );
      for (var i = 0; i < chars.length; i++) {
        final c = chars[i];
        expect(
          c.character,
          lib.lookupFunction<_U32C, _I64>('pdf_oxide_char_get_char')(
            cl,
            i,
            code,
          ),
        );
        expect(
          [c.bbox.x, c.bbox.y, c.bbox.width, c.bbox.height],
          bbox(
            lib.lookupFunction<_BboxC, _Bbox>('pdf_oxide_char_get_bbox'),
            cl,
            i,
          ),
        );
        expect(
          c.fontName,
          take(
            lib.lookupFunction<_StrC, _Str>('pdf_oxide_char_get_font_name')(
              cl,
              i,
              code,
            ),
          ),
        );
        expect(
          c.fontSize,
          lib.lookupFunction<_F32C, _F32>('pdf_oxide_char_get_font_size')(
            cl,
            i,
            code,
          ),
        );
        expect(
          c.synthetic,
          lib.lookupFunction<_BoolC, _Bool>('pdf_oxide_char_get_synthetic')(
            cl,
            i,
            code,
          ),
        );
        expect(
          c.ascent,
          lib.lookupFunction<_F32C, _F32>('pdf_oxide_char_get_ascent')(
            cl,
            i,
            code,
          ),
        );
        expect(
          c.descent,
          lib.lookupFunction<_F32C, _F32>('pdf_oxide_char_get_descent')(
            cl,
            i,
            code,
          ),
        );
        expect(
          c.renderedAdvance,
          lib.lookupFunction<_F32C, _F32>(
            'pdf_oxide_char_get_rendered_advance',
          )(cl, i, code),
        );
        expect(
          c.sequence,
          lib.lookupFunction<_U64C, _I64>('pdf_oxide_char_get_sequence')(
            cl,
            i,
            code,
          ),
        );
        final hasM = lib.lookupFunction<_OutC, _Out>(
          'pdf_oxide_char_get_matrix',
        )(cl, i, f, code);
        expect(c.matrix, hasM ? [for (var k = 0; k < 6; k++) f[k]] : null);
        final hasA = lib.lookupFunction<_OutC, _Out>(
          'pdf_oxide_char_get_font_ascent',
        )(cl, i, f, code);
        expect(c.fontAscent, hasA ? f[0] : null);
        final hasD = lib.lookupFunction<_OutC, _Out>(
          'pdf_oxide_char_get_font_descent',
        )(cl, i, f, code);
        expect(c.fontDescent, hasD ? f[0] : null);
        lib.lookupFunction<_OutC, _Out>('pdf_oxide_char_get_color')(
          cl,
          i,
          f,
          code,
        );
        expect(c.color, [f[0], f[1], f[2]]);
        final hasS = lib.lookupFunction<_OutC, _Out>(
          'pdf_oxide_char_get_stroke_color',
        )(cl, i, f, code);
        expect(c.strokeColor, hasS ? [f[0], f[1], f[2]] : null);
        expect(
          c.renderMode,
          lib.lookupFunction<_U8C, _I64>('pdf_oxide_char_get_render_mode')(
            cl,
            i,
            code,
          ),
        );
      }
      lib.lookupFunction<_FreeC, _Free>('pdf_oxide_char_list_free')(cl);

      final lines = doc.extractTextLines(0);
      final ll = lib.lookupFunction<_ExtractC, _Extract>(
        'pdf_document_extract_text_lines',
      )(raw, 0, code);
      expect(
        lines.length,
        lib.lookupFunction<_CountC, _Count>('pdf_oxide_line_count')(ll),
      );
      for (var i = 0; i < lines.length; i++) {
        final l = lines[i];
        expect(
          l.text,
          take(
            lib.lookupFunction<_StrC, _Str>('pdf_oxide_line_get_text')(
              ll,
              i,
              code,
            ),
          ),
        );
        expect(
          [l.bbox.x, l.bbox.y, l.bbox.width, l.bbox.height],
          bbox(
            lib.lookupFunction<_BboxC, _Bbox>('pdf_oxide_line_get_bbox'),
            ll,
            i,
          ),
        );
        expect(
          l.wordCount,
          lib.lookupFunction<_I32C, _I64>('pdf_oxide_line_get_word_count')(
            ll,
            i,
            code,
          ),
        );
      }
      lib.lookupFunction<_FreeC, _Free>('pdf_oxide_line_list_free')(ll);

      final tables = doc.extractTables(0);
      final tl = lib.lookupFunction<_ExtractC, _Extract>(
        'pdf_document_extract_tables',
      )(raw, 0, code);
      expect(
        tables.length,
        lib.lookupFunction<_CountC, _Count>('pdf_oxide_table_count')(tl),
      );
      for (var i = 0; i < tables.length; i++) {
        final t = tables[i];
        expect(
          t.hasHeader,
          lib.lookupFunction<_BoolC, _Bool>('pdf_oxide_table_has_header')(
            tl,
            i,
            code,
          ),
        );
        for (var r = 0; r < t.rowCount; r++) {
          for (var c = 0; c < t.colCount; c++) {
            code.value = 0;
            final p = lib.lookupFunction<_CellC, _Cell>(
              'pdf_oxide_table_get_cell_text',
            )(tl, i, r, c, code);
            if (p == nullptr) {
              // A cell past the end of a short row: the getter answers code
              // 6, the list read an empty cell.
              expect(code.value, 6);
              expect(t.cell(r, c), '');
              absent++;
            } else {
              expect(t.cell(r, c), take(p));
            }
          }
        }
      }
      lib.lookupFunction<_FreeC, _Free>('pdf_oxide_table_list_free')(tl);
      return tables.length;
    } finally {
      lib.lookupFunction<_FreeC, _Free>('pdf_document_free')(raw);
      doc.close();
    }
  }

  test('a page without a table reads as the getters read it', () {
    checkPage(_fixture('read_surface.pdf'));
  });

  test('a short row (a merged cell) reads empty past its last cell', () {
    absent = 0;
    checkPage(_fixture('merged_cell_table.pdf'));
    expect(absent, 2);
  });

  test('a page with a table reads as the getters read it', () {
    expect(checkPage(_fixture('multi_column_table.pdf')), greaterThan(0));
  });
}
