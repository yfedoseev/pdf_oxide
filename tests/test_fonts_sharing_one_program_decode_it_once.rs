//! A font descriptor names its embedded program by reference (ISO
//! 32000-1:2008 §9.8, §9.9), and many font dictionaries may name one
//! descriptor: a layout program that writes a font dictionary per page, each
//! with the `/FirstChar`, `/LastChar` and `/Widths` of the codes that page
//! shows, points them all at one program stream. Reading the document
//! decodes that stream once, not once per font dictionary.
#![cfg(feature = "test-support")]

use pdf_oxide::PdfDocument;

/// A document of `pages` pages, page `p` setting its text in a font
/// dictionary of its own whose widths cover only the code it shows, every
/// one of them naming one descriptor and so one program stream.
fn document(pages: usize) -> Vec<u8> {
    // A TrueType table directory with no tables: enough to be a program.
    let program = b"\x00\x01\x00\x00\x00\x00\x00\x10\x00\x00\x00\x00";
    let mut objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        format!(
            "<< /Type /Pages /Kids [{}] /Count {pages} >>",
            (0..pages)
                .map(|p| format!("{} 0 R", 5 + 3 * p))
                .collect::<Vec<_>>()
                .join(" ")
        )
        .into_bytes(),
        b"<< /Type /FontDescriptor /FontName /Sample /Flags 32 /FontBBox [0 0 1000 1000] \
          /ItalicAngle 0 /Ascent 800 /Descent -200 /CapHeight 700 /StemV 80 /FontFile2 4 0 R >>"
            .to_vec(),
    ];
    let mut stream = format!("<< /Length {} >>\nstream\n", program.len()).into_bytes();
    stream.extend_from_slice(program);
    stream.extend_from_slice(b"\nendstream");
    objects.push(stream);
    for p in 0..pages {
        let code = 65 + p;
        let content = format!("BT /F1 12 Tf 20 100 Td <{code:02X}> Tj ET");
        let page = 5 + 3 * p;
        objects.push(
            format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents {} 0 R \
                 /Resources << /Font << /F1 {} 0 R >> >> >>",
                page + 1,
                page + 2
            )
            .into_bytes(),
        );
        objects.push(
            format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()).into_bytes(),
        );
        objects.push(
            format!(
                "<< /Type /Font /Subtype /TrueType /BaseFont /Sample /Encoding /WinAnsiEncoding \
                 /FirstChar {code} /LastChar {code} /Widths [600] /FontDescriptor 3 0 R >>"
            )
            .into_bytes(),
        );
    }
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(o);
        pdf.extend_from_slice(b"\nendobj\n");
    }
    let xref = pdf.len();
    let n = objects.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

/// Four pages, four font dictionaries, one program: the text of every page
/// is read and the program is decoded once.
#[test]
fn test_font_dictionaries_sharing_one_program_decode_it_once() {
    let doc = PdfDocument::from_bytes(document(4)).unwrap();
    for (page, letter) in ["A", "B", "C", "D"].iter().enumerate() {
        let text = doc.extract_text(page).unwrap();
        assert_eq!(text.trim(), *letter, "page {page}");
    }
    assert_eq!(doc.font_program_decode_count(), 1);
}
