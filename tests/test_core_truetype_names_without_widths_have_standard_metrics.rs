//! A font named for a Windows core face, not embedded and without `/Widths`,
//! is measured as the standard font it shares its metrics with (ISO 32000-1
//! §9.6.2.2), and a name that is only like one is not.

mod common;
use common::raw_pdf::one_page;
use pdf_oxide::PdfDocument;

fn advances(base_font: &str) -> Vec<f32> {
    let font = format!(
        "<< /Type /Font /Subtype /TrueType /BaseFont /{base_font} /Encoding /WinAnsiEncoding >>"
    );
    let pdf = one_page(
        "/Resources << /Font << /F1 5 0 R >> >>",
        "BT /F1 10 Tf 72 700 Td (iMa7) Tj ET",
        &font,
        Vec::new(),
    );
    let doc = PdfDocument::from_bytes(pdf).expect("opens");
    let chars = doc.extract_chars(0).expect("reads");
    assert_eq!(chars.len(), 4, "{base_font}");
    chars.iter().map(|c| c.advance_width).collect()
}

#[test]
fn test_each_spelling_measures_as_its_standard_face() {
    for (name, standard) in [
        ("Arial", "Helvetica"),
        ("ArialMT", "Helvetica"),
        ("ABCDEF+ArialMT", "Helvetica"),
        ("Arial,Bold", "Helvetica-Bold"),
        ("Arial-BoldMT", "Helvetica-Bold"),
        ("Arial-ItalicMT", "Helvetica-Oblique"),
        ("Arial,BoldItalic", "Helvetica-BoldOblique"),
        ("TimesNewRoman", "Times-Roman"),
        ("TimesNewRomanPSMT", "Times-Roman"),
        ("TimesNewRoman,Bold", "Times-Bold"),
        ("TimesNewRomanPS-BoldMT", "Times-Bold"),
        ("TimesNewRomanPS-ItalicMT", "Times-Italic"),
        ("TimesNewRomanPS-BoldItalicMT", "Times-BoldItalic"),
        ("CourierNew", "Courier"),
        ("CourierNewPSMT", "Courier"),
        ("CourierNewPS-BoldMT", "Courier-Bold"),
    ] {
        assert_eq!(advances(name), advances(standard), "{name}");
    }
}

#[test]
fn test_a_name_that_only_resembles_one_is_not_given_its_metrics() {
    let standard = advances("Helvetica");
    for name in [
        "ArialNarrow",
        "Arial-Black",
        "ArialUnicodeMS",
        "Arial,Narrow",
    ] {
        assert_ne!(advances(name), standard, "{name}");
    }
}

#[test]
fn test_a_subset_without_a_space_keeps_its_narrow_word_gaps() {
    // Two strings a fifth of an em apart, in a font whose
    // widths start past the space.
    for name in ["ABCDEF+Arial,Bold", "ABCDEF+CourierNew"] {
        let widths = "600 ".repeat(58);
        let font = format!(
            "<< /Type /Font /Subtype /TrueType /BaseFont /{name} /Encoding /WinAnsiEncoding \
             /FirstChar 65 /LastChar 122 /Widths [{widths}] >>"
        );
        let pdf = one_page(
            "/Resources << /Font << /F1 5 0 R >> >>",
            "BT /F1 10 Tf 72 700 Td (green) Tj 32.2 0 Td (door) Tj ET",
            &font,
            Vec::new(),
        );
        let doc = PdfDocument::from_bytes(pdf).expect("opens");
        assert_eq!(doc.extract_text(0).unwrap().trim(), "green door", "{name}");
    }
}
