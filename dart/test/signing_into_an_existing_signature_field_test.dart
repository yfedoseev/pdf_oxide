// A document prepared for signing is signed into its own empty signature
// field by name; a field the document does not have throws PdfOxideError.
import 'dart:io';

import 'package:pdf_oxide/pdf_oxide.dart';
import 'package:test/test.dart';

void main() {
  final pdf = File(
    '../tests/fixtures/empty_signature_field.pdf',
  ).readAsBytesSync();

  Certificate loadCert() {
    final cert = Certificate.loadFromBytes(
      File('../tests/fixtures/test_signing.p12').readAsBytesSync(),
      'testpass',
    );
    addTearDown(cert.close);
    return cert;
  }

  test('signing into the named field round-trips', () {
    final signed = signBytesIntoField(
      pdf,
      loadCert(),
      'Approval',
      reason: 'Approved',
    );
    final doc = PdfDocument.openFromBytes(signed);
    addTearDown(doc.close);
    expect(doc.getSignatureCount(), 1);
  });

  test('a field the document does not have throws', () {
    expect(
      () => signBytesIntoField(pdf, loadCert(), 'Missing'),
      throwsA(isA<PdfOxideError>()),
    );
  });
}
