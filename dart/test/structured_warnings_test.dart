// Structured diagnostics as native records.
//
// The C ABI hands warnings across as a JSON array because JSON is the right
// WIRE format — it is the frozen contract, and fields can be added without
// touching a C signature. It is the wrong API format: returning the string
// would push the parsing burden onto every Dart application.
//
// The release-safety property is the unknown category. Rust's WarningCategory
// is #[non_exhaustive] and gains variants in minor releases, so `category` is a
// String and not an enum — a Dart enum would have no member to decode an unseen
// token into, which is exactly the minor-release breakage this issue prevents.
//
// These drive PdfWarning.parseList directly rather than a live document, so they
// need no native library and can feed a category that does not exist yet.

import 'dart:convert';

import 'package:pdf_oxide/pdf_oxide.dart';
import 'package:test/test.dart';

void main() {
  group('PdfWarning.parseList', () {
    // The one that matters.
    test('deserialises an unknown category verbatim', () {
      final got = PdfWarning.parseList(
        jsonEncode([
          {
            'category': 'a_category_from_a_future_release',
            'page': 3,
            'message': 'something new happened',
            'spec_section': '9.9.9',
          },
        ]),
      );

      expect(got, hasLength(1));
      expect(got[0].category, 'a_category_from_a_future_release');
      expect(got[0].page, 3);
    });

    test('returns records, not a String', () {
      final got = PdfWarning.parseList(
        jsonEncode([
          {
            'category': 'spec_violation',
            'page': 0,
            'message': 'SPEC VIOLATION: No newline after stream keyword',
            'spec_section': '7.3.8.1',
          },
        ]),
      );

      expect(got[0], isA<PdfWarning>());
      expect(got[0].category, WarningCategory.specViolation);
      expect(got[0].page, 0);
      expect(got[0].specSection, '7.3.8.1');
      expect(got[0].isDocumentScoped, isFalse);
    });

    // The wire is snake_case and the API is camelCase. Without the explicit
    // mapping this decodes to null and nothing else notices.
    test('the wire field spec_section is exposed as specSection', () {
      final got = PdfWarning.parseList(
        jsonEncode([
          {
            'category': 'font',
            'page': 1,
            'message': 'm',
            'spec_section': '9.6.6',
          },
        ]),
      );

      expect(got[0].specSection, '9.6.6');
    });

    // null and 0 are different answers.
    test('a document-scoped warning has no page', () {
      final got = PdfWarning.parseList(
        jsonEncode([
          {
            'category': 'xref_recovery',
            'page': null,
            'message': 'Xref table corrupt; reconstructing',
            'spec_section': null,
          },
        ]),
      );

      expect(got[0].page, isNull);
      expect(got[0].specSection, isNull);
      expect(got[0].isDocumentScoped, isTrue);
    });

    // A clean document is the common case; every "nothing to report" shape must
    // be an empty list, or callers learn to swallow the throw.
    test('every empty payload is no warnings, not an error', () {
      for (final raw in ['', '[]', 'null']) {
        expect(PdfWarning.parseList(raw), isEmpty, reason: 'for "$raw"');
      }
    });

    // Forward compatibility in the other direction: new FIELDS are ignored.
    test('unknown fields are ignored', () {
      final got = PdfWarning.parseList(
        jsonEncode([
          {
            'category': 'font',
            'page': 1,
            'message': 'm',
            'spec_section': null,
            'severity': 'advisory',
            'introduced_in': '0.4.0',
          },
        ]),
      );

      expect(got[0].category, WarningCategory.font);
      expect(got[0].page, 1);
    });

    // Without this, every permissive case above could be satisfied by a parse
    // that never fails and returns nothing.
    test('a malformed payload throws', () {
      expect(
        () => PdfWarning.parseList('[{"category":'),
        throwsA(isA<FormatException>()),
      );
      expect(
        () => PdfWarning.parseList('{"category":"font"}'),
        throwsA(isA<FormatException>()),
      );
    });

    test('order and per-entry pages survive', () {
      final got = PdfWarning.parseList(
        jsonEncode([
          {
            'category': 'type3_font',
            'page': 0,
            'message': 'a',
            'spec_section': null,
          },
          {
            'category': 'encryption',
            'page': 2,
            'message': 'b',
            'spec_section': null,
          },
          {
            'category': 'font',
            'page': null,
            'message': 'c',
            'spec_section': null,
          },
        ]),
      );

      expect(got.map((w) => w.message), ['a', 'b', 'c']);
      expect(got[1].page, 2);
      expect(got[2].page, isNull);
    });
  });

  group('PdfWarning', () {
    // Log output must not invent a page for a warning that has none.
    test('toString omits the page when there is none', () {
      const paged = PdfWarning(
        category: 'font',
        page: 4,
        message: 'm',
        specSection: null,
      );
      const scoped = PdfWarning(
        category: 'xref_recovery',
        page: null,
        message: 'm',
        specSection: null,
      );

      expect(paged.toString(), contains('p4'));
      expect(scoped.toString(), '[xref_recovery] m');
    });

    // Value equality, so warnings can be compared and de-duplicated.
    test('records with the same fields are equal', () {
      const a = PdfWarning(
        category: 'font',
        page: 1,
        message: 'm',
        specSection: null,
      );
      const b = PdfWarning(
        category: 'font',
        page: 1,
        message: 'm',
        specSection: null,
      );

      expect(a, equals(b));
      expect(a.hashCode, equals(b.hashCode));
    });
  });
}
