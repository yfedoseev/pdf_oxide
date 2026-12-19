//! A font whose `/Widths` array is an indirect object keeps its own advances
//! after another document with the same font name was read in the process.
//!
//! The cross-document font cache is keyed by a font identity hash, and the
//! hash folded a `/Widths` array only when it sat inline on the font
//! dictionary; a referenced array — the form most producers write — folded
//! nothing, and the comment called it an accepted limitation. Two documents
//! whose fonts share a non-subset `/BaseFont`, `/Subtype` and `/Encoding`,
//! carry no `/ToUnicode` and no descriptor, and differ only in the widths
//! their referenced arrays hold, therefore collided: the second document was
//! served the first's parsed font and laid its glyphs out with the wrong
//! advances. The character count is unchanged; the positions are not, and
//! downstream the words' spaces move and neighbours change places, which is
//! what the report describes — an output that depends on which document the
//! process read first.
//!
//! The advance of a glyph is the width the font dictionary gives it
//! (§9.2.4, §9.7.4 for `/Widths`), so an array the font dictionary reaches by
//! reference is as much of the font's identity as one written inline.

use pdf_oxide::PdfDocument;

/// A one-word page in a non-embedded TrueType font of a name no other
/// fixture uses, every glyph `width` thousandths of an em, the widths held
/// in an indirect object.
fn page(width: u32) -> Vec<u8> {
    let widths: Vec<String> = (32..=122).map(|_| width.to_string()).collect();
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
           /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_vec(),
        {
            let content = b"BT /F1 10 Tf 1 0 0 1 72 700 Tm (abc) Tj ET\n";
            [
                format!("<< /Length {} >>\nstream\n", content.len()).into_bytes(),
                content.to_vec(),
                b"\nendstream".to_vec(),
            ]
            .concat()
        },
        b"<< /Type /Font /Subtype /TrueType /BaseFont /WidthsIdentityProbe \
           /Encoding /WinAnsiEncoding /FirstChar 32 /LastChar 122 /Widths 6 0 R >>"
            .to_vec(),
        format!("[{}]", widths.join(" ")).into_bytes(),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(body);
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

/// The width of the word `abc` at 10 pt on the page.
fn word_width(pdf: Vec<u8>) -> f32 {
    let doc = PdfDocument::from_bytes(pdf).expect("opens");
    let spans = doc.extract_spans(0).expect("spans");
    let span = spans
        .iter()
        .find(|s| s.text.trim() == "abc")
        .unwrap_or_else(|| panic!("the word must be extracted, got {spans:?}"));
    span.bbox.width
}

#[test]
fn test_the_second_document_is_laid_out_with_its_own_widths() {
    // The primer: every glyph a full em, so `abc` is 30 pt wide.
    let primer = word_width(page(1000));
    assert!((primer - 30.0).abs() < 0.05, "the primer's own widths: {primer}");
    // The target, read after it in the same process: every glyph three
    // tenths of an em, so `abc` is 9 pt wide — from its own array, not the
    // primer's.
    let target = word_width(page(300));
    assert!(
        (target - 9.0).abs() < 0.05,
        "the target was laid out with the primer's widths: {target} pt for `abc` \
         at 10 pt whose /Widths give 300"
    );
}
