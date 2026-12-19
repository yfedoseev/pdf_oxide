//! A two-byte string of odd length does not end in the single-byte code 32
//! (ISO 32000-1:2008 §9.7.6.2).
//!
//! `TextCharIter` consumed pairs under a two-byte CMap and, when one byte was
//! left over, fell through to `(byte, 1)`. An Identity-H string `<0041004220>`
//! therefore ended in the one-byte code 32, which §9.3.3 (`pdf.md:16996`)
//! makes the *only* code word spacing applies to — so `Tw` fired on a byte
//! that is not a code at all, and the extractor emitted a space for it.
//!
//! §9.7.6.2 (`pdf.md:19339`) says what the byte is: the bytes "do not match
//! any codespace range", the partially matching range is the two-byte one,
//! and "the length of the codes in the chosen codespace range determines the
//! total number of bytes to consume" — a two-byte code with its second byte
//! missing, an invalid code for which "a substitute glyph is chosen", never
//! the single-byte code 32.
//!
//! The lone byte is now consumed as an invalid two-byte code (`u16::MAX`,
//! which decodes to nothing and takes the default width), so the run reads
//! `AB` with no trailing space and `Tw` moves nothing.

use pdf_oxide::PdfDocument;

fn page(tw: &str, hex: &str) -> Vec<u8> {
    let content = format!("BT /F1 24 Tf {tw} Tw 20 100 Td <{hex}> Tj ET\n").into_bytes();
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 400 200] /Contents 4 0 R \
          /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_vec(),
        [
            format!("<< /Length {} >>\nstream\n", content.len()).into_bytes(),
            content,
            b"\nendstream".to_vec(),
        ]
        .concat(),
        b"<< /Type /Font /Subtype /Type0 /BaseFont /Helvetica /Encoding /Identity-H \
          /DescendantFonts [6 0 R] >>"
            .to_vec(),
        b"<< /Type /Font /Subtype /CIDFontType2 /BaseFont /Helvetica \
          /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> \
          /FontDescriptor 7 0 R /DW 600 >>"
            .to_vec(),
        b"<< /Type /FontDescriptor /FontName /Helvetica /Flags 32 /FontBBox [0 0 1000 1000] \
          /ItalicAngle 0 /Ascent 800 /Descent -200 /CapHeight 700 /StemV 80 >>"
            .to_vec(),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offs = Vec::new();
    for (i, b) in objects.iter().enumerate() {
        offs.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(b);
        pdf.extend_from_slice(b"\nendobj\n");
    }
    let x = pdf.len();
    let n = objects.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for o in &offs {
        pdf.extend_from_slice(format!("{o:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{x}\n%%EOF\n").as_bytes(),
    );
    pdf
}

/// The concatenated span text and the run's total width on the page.
fn run(tw: &str, hex: &str) -> (String, f32) {
    let doc = PdfDocument::from_bytes(page(tw, hex)).expect("fixture parses");
    let spans = doc.extract_spans(0).expect("spans");
    let text: String = spans.iter().map(|s| s.text.as_str()).collect();
    let left = spans.iter().map(|s| s.bbox.x).fold(f32::MAX, f32::min);
    let right = spans
        .iter()
        .map(|s| s.bbox.x + s.bbox.width)
        .fold(f32::MIN, f32::max);
    (text, right - left)
}

#[test]
fn test_the_lone_trailing_byte_is_not_a_space() {
    let (text, _) = run("0", "0041004220");
    assert_eq!(
        text.trim_end_matches('\n'),
        "AB",
        "an odd trailing byte under Identity-H is an invalid two-byte code, not code 32"
    );
}

#[test]
fn test_word_spacing_does_not_fire_on_the_lone_trailing_byte() {
    let (_, without) = run("0", "0041004220");
    let (_, with) = run("40", "0041004220");
    assert!(
        (with - without).abs() < 0.01,
        "Tw applies only to the single-byte code 32 (§9.3.3); a trailing odd byte is not one. \
         Width moved {without} -> {with}"
    );
}

#[test]
fn test_a_real_single_byte_space_still_collects_word_spacing() {
    // The premise, on a simple font: `Tw` is measurable here at all, so the
    // assertion above holds for the right reason.
    let doc = |tw: &str| {
        let content = format!("BT /F1 24 Tf {tw} Tw 20 100 Td (A B) Tj ET\n").into_bytes();
        let objects: Vec<Vec<u8>> = vec![
            b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 400 200] /Contents 4 0 R \
              /Resources << /Font << /F1 5 0 R >> >> >>"
                .to_vec(),
            [
                format!("<< /Length {} >>\nstream\n", content.len()).into_bytes(),
                content,
                b"\nendstream".to_vec(),
            ]
            .concat(),
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec(),
        ];
        let mut pdf = b"%PDF-1.7\n".to_vec();
        let mut offs = Vec::new();
        for (i, b) in objects.iter().enumerate() {
            offs.push(pdf.len());
            pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
            pdf.extend_from_slice(b);
            pdf.extend_from_slice(b"\nendobj\n");
        }
        let x = pdf.len();
        let n = objects.len() + 1;
        pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
        for o in &offs {
            pdf.extend_from_slice(format!("{o:010} 00000 n \n").as_bytes());
        }
        pdf.extend_from_slice(
            format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{x}\n%%EOF\n").as_bytes(),
        );
        let d = PdfDocument::from_bytes(pdf).expect("parses");
        let spans = d.extract_spans(0).expect("spans");
        let left = spans.iter().map(|s| s.bbox.x).fold(f32::MAX, f32::min);
        let right = spans
            .iter()
            .map(|s| s.bbox.x + s.bbox.width)
            .fold(f32::MIN, f32::max);
        right - left
    };
    assert!(doc("40") > doc("0") + 20.0, "Tw 40 widens `A B`");
}
