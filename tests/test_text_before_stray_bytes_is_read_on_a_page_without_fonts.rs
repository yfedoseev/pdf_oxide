//! A page that names no font is not parsed where its content shows no text.
//! That look did not take NUL for white space, which it is (ISO 32000-1:2008,
//! Table 1), and wanted white space or a delimiter after `Tj`. The parser does
//! not, so text before the stray bytes of a damaged stream was lost as well.

use pdf_oxide::PdfDocument;

/// A page with no fonts, whose content is `content`.
fn page(content: &[u8]) -> Vec<u8> {
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    let objects: [&[u8]; 4] = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << >> /Contents 4 0 R >>",
        &[
            format!("<< /Length {} >>\nstream\n", content.len()).as_bytes(),
            content,
            b"\nendstream",
        ]
        .concat(),
    ];
    for (i, object) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend(format!("{} 0 obj\n", i + 1).bytes());
        pdf.extend(*object);
        pdf.extend(b"\nendobj\n");
    }
    let xref = pdf.len();
    pdf.extend(b"xref\n0 5\n0000000000 65535 f \n");
    for offset in offsets {
        pdf.extend(format!("{offset:010} 00000 n \n").bytes());
    }
    pdf.extend(format!("trailer\n<< /Size 5 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").bytes());
    pdf
}

#[test]
fn test_text_before_stray_bytes_is_read() {
    for content in [
        &b"72 700 Td (Hello, world.) Tj\x00"[..],
        b"72 700 Td (Hello, world.) Tj\xFF\xFF\xFF",
        b"72 700 Td (Hello, world.) Tj\x01",
        b"72 700 Td [(Hello, world.)] TJ\xFF",
        b"BT 72 700 Td (Hello, world.) Tj\xFF ET",
        b"72 700 Td (Hello, world.) Tj",
    ] {
        let doc = PdfDocument::from_bytes(page(content)).unwrap();
        let shown = String::from_utf8_lossy(content);
        assert_eq!(doc.extract_text(0).unwrap(), "Hello, world.", "{shown}");
        let chars: String = doc
            .extract_chars(0)
            .unwrap()
            .iter()
            .map(|c| c.char)
            .collect();
        assert_eq!(chars, "Hello, world.", "{shown}");
        assert!(doc.has_text_layer(0).unwrap(), "{shown}");
    }
}
