// The core reads a string up to its first NUL. One with a NUL inside throws
// ArgumentError: passed on, a password would be cut short (to nothing, when it
// starts with the NUL) and a path would name another file.
import 'dart:io';
import 'dart:typed_data';

import 'package:pdf_oxide/pdf_oxide.dart';
import 'package:test/test.dart';

void main() {
  late Pdf pdf;

  setUp(() => pdf = Pdf.fromText('private text'));
  tearDown(() => pdf.close());

  test('an encryption password', () {
    final editor = DocumentEditor.openFromBytes(pdf.toBytes());
    addTearDown(editor.close);
    expect(
      () => editor.saveEncryptedToBytes('\x00secret', 'owner'),
      throwsArgumentError,
    );
    expect(
      () => editor.saveEncryptedToBytes('user', 'ow\x00ner'),
      throwsArgumentError,
    );
  });

  test('a path, and nothing is written', () {
    final dir = Directory.systemTemp.createTempSync('nul_');
    addTearDown(() => dir.deleteSync(recursive: true));
    final path = '${dir.path}/report.pdf';
    expect(() => pdf.save('$path\x00.txt'), throwsArgumentError);
    expect(() => PdfDocument.open('$path\x00.txt'), throwsArgumentError);
    expect(File(path).existsSync(), isFalse);
  });

  test('an optional string and a string of a list', () {
    final builder = DocumentBuilder.create();
    addTearDown(builder.close);
    final page = builder.letterPage();
    addTearDown(page.close);
    expect(
      () => page.textField('name', 10, 10, 50, 20, 'a\x00b'),
      throwsArgumentError,
    );
    expect(
      () => page.comboBox('name', 10, 10, 50, 20, ['a', 'b\x00c'], 2),
      throwsArgumentError,
    );
    page.textField('name', 10, 10, 50, 20);
  });

  test('but not bytes, which have a length', () {
    final doc = PdfDocument.openFromBytes(
      Uint8List.fromList([...pdf.toBytes(), ...'\n%\x00\n'.codeUnits]),
    );
    addTearDown(doc.close);
    expect(doc.extractText(0), contains('private text'));
  });
}
