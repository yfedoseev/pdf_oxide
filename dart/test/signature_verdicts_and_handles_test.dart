// A signature verdict that cannot be reached throws PdfOxideError instead of
// returning -1 as if it were the answer, and no public API hands out or adopts
// a raw native handle.
import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:pdf_oxide/pdf_oxide.dart';
import 'package:test/test.dart';

/// A one-page PDF with one signature field whose `/Contents` is [cmsHex].
Uint8List _signedPdf(String cmsHex) {
  final objects = [
    '<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [4 0 R] /SigFlags 3 >> >>',
    '<< /Type /Pages /Kids [3 0 R] /Count 1 >>',
    '<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Annots [4 0 R] >>',
    '<< /Type /Annot /Subtype /Widget /FT /Sig /T (Sig1) /Rect [0 0 0 0] '
        '/P 3 0 R /V 5 0 R >>',
    '<< /Type /Sig /Filter /Adobe.PPKLite /SubFilter /adbe.pkcs7.detached '
        '/ByteRange [0 10 20 10] /Contents <$cmsHex> >>',
  ];
  final out = StringBuffer('%PDF-1.7\n');
  final offsets = <int>[];
  for (var i = 0; i < objects.length; i++) {
    offsets.add(out.length);
    out.write('${i + 1} 0 obj\n${objects[i]}\nendobj\n');
  }
  final xref = out.length;
  out.write('xref\n0 ${objects.length + 1}\n0000000000 65535 f \n');
  for (final o in offsets) {
    out.write('${o.toString().padLeft(10, '0')} 00000 n \n');
  }
  out.write(
    'trailer\n<< /Size ${objects.length + 1} /Root 1 0 R >>\n'
    'startxref\n$xref\n%%EOF\n',
  );
  return Uint8List.fromList(ascii.encode(out.toString()));
}

// DER helpers for a synthetic CMS SignedData.
List<int> _tlv(int tag, List<int> body) {
  final n = body.length;
  final len = n < 128 ? [n] : [0x81, n];
  return [tag, ...len, ...body];
}

List<int> _seq(List<List<int>> parts) =>
    _tlv(0x30, parts.expand((p) => p).toList());
List<int> _set(List<List<int>> parts) =>
    _tlv(0x31, parts.expand((p) => p).toList());
List<int> _oid(List<int> encoded) => _tlv(0x06, encoded);

/// A SignedData whose one signer names no certificate the blob carries, so
/// the signer check cannot be run: the verdict is unknown.
String _cmsWithoutSignerCertificate() {
  final sha256 = _seq([
    _oid([0x60, 0x86, 0x48, 0x01, 0x65, 0x03, 0x04, 0x02, 0x01]),
    [0x05, 0x00],
  ]);
  final data = _oid([0x2a, 0x86, 0x48, 0x86, 0xf7, 0x0d, 0x01, 0x07, 0x01]);
  final attrs = _tlv(0xa0, [
    ..._seq([
      _oid([0x2a, 0x86, 0x48, 0x86, 0xf7, 0x0d, 0x01, 0x09, 0x03]),
      _set([data]),
    ]),
    ..._seq([
      _oid([0x2a, 0x86, 0x48, 0x86, 0xf7, 0x0d, 0x01, 0x09, 0x04]),
      _set([_tlv(0x04, List.filled(32, 0))]),
    ]),
  ]);
  final signer = _seq([
    [0x02, 0x01, 0x01],
    _seq([
      _seq([]),
      [0x02, 0x01, 0x01],
    ]),
    sha256,
    attrs,
    _seq([
      _oid([0x2a, 0x86, 0x48, 0x86, 0xf7, 0x0d, 0x01, 0x01, 0x01]),
      [0x05, 0x00],
    ]),
    _tlv(0x04, List.filled(64, 1)),
  ]);
  final signedData = _seq([
    [0x02, 0x01, 0x01],
    _set([sha256]),
    _seq([data]),
    _set([signer]),
  ]);
  final contentInfo = _seq([
    _oid([0x2a, 0x86, 0x48, 0x86, 0xf7, 0x0d, 0x01, 0x07, 0x02]),
    _tlv(0xa0, signedData),
  ]);
  return contentInfo.map((b) => b.toRadixString(16).padLeft(2, '0')).join();
}

void main() {
  test('test_signature_verify_throws_when_no_verdict_can_be_reached', () {
    final doc = PdfDocument.openFromBytes(
      _signedPdf(_cmsWithoutSignerCertificate()),
    );
    addTearDown(doc.close);
    final sig = doc.getSignature(0);
    addTearDown(sig.close);
    expect(() => sig.verify(), throwsA(isA<PdfOxideError>()));
  });

  test('test_signature_verify_throws_when_the_signature_does_not_parse', () {
    final doc = PdfDocument.openFromBytes(_signedPdf('3082'));
    addTearDown(doc.close);
    final sig = doc.getSignature(0);
    addTearDown(sig.close);
    expect(() => sig.verify(), throwsA(isA<PdfOxideError>()));
  });

  test('test_pades_level_of_a_readable_signature_is_a_level_code', () {
    final doc = PdfDocument.openFromBytes(
      _signedPdf(_cmsWithoutSignerCertificate()),
    );
    addTearDown(doc.close);
    final sig = doc.getSignature(0);
    addTearDown(sig.close);
    expect(sig.padesLevel, greaterThanOrEqualTo(0));
  });

  test('test_opening_empty_bytes_throws', () {
    expect(
      () => PdfDocument.openFromBytes(Uint8List(0)),
      throwsA(isA<PdfOxideError>()),
    );
  });

  test('test_no_public_api_adopts_or_exposes_a_raw_native_handle', () {
    // A raw handle shared across isolates is undefined behaviour in the C ABI,
    // so the public surface neither adopts one nor hands one out.
    final source = File('lib/pdf_oxide.dart').readAsStringSync();
    expect(
      RegExp(r'\b\w+\.fromHandle\(').hasMatch(source),
      isFalse,
      reason: 'a public constructor adopts a raw handle',
    );
    expect(
      RegExp(r'Pointer<Void> get handle\b').hasMatch(source),
      isFalse,
      reason: 'a public getter exposes a raw handle',
    );
  });
}
