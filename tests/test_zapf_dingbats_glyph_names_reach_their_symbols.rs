//! The standard-14 ZapfDingbats font's glyph names and built-in codes reach
//! the symbols ISO 32000-1:2008 Annex D.6 gives them, in the text layer and
//! on the page.
//!
//! §9.6.2.2 lists ZapfDingbats among the fourteen fonts a conforming reader
//! shall supply, and Annex D.6 ("ZapfDingbats Set and Encoding") names each
//! of its glyphs — `a109` is ♠, `a110` ♥, `a111` ♦, `a112` ♣ — with the code
//! the built-in encoding gives it. Those names are not in the Adobe Glyph
//! List proper, so a `/Differences` array selecting suits by name decoded to
//! nothing, and the page painted nothing where the suits belong;
//! the hand-kept built-in table also stopped at octal 172 and had the
//! geometric shapes of octal 154–172 shifted by one glyph.
//!
//! The fixtures are built in code: a one-line page in `/ZapfDingbats`, once
//! through `/Differences` and once through the built-in encoding.

use pdf_oxide::PdfDocument;

/// A one-page PDF drawing `text` (already a content-stream string operand)
/// at 36 pt in the standard-14 `base_font`, with an optional `/Encoding`.
fn page(base_font: &str, encoding: &str, text: &str) -> Vec<u8> {
    let content = format!("BT /F1 36 Tf 20 40 Td {text} Tj ET\n");
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 100] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        format!("<< /Type /Font /Subtype /Type1 /BaseFont /{base_font} {encoding} >>"),
    ];
    let mut pdf: Vec<u8> = b"%PDF-1.4\n".to_vec();
    let mut offsets = Vec::new();
    for (i, obj) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{obj}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    pdf.extend_from_slice(
        format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1).as_bytes(),
    );
    for off in offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            objects.len() + 1
        )
        .as_bytes(),
    );
    pdf
}

const SUITS_BY_NAME: &str = "/Encoding << /Differences [1 /a109 /a110 /a111 /a112] >>";

#[test]
fn test_differences_names_from_annex_d6_decode_to_their_symbols() {
    let doc =
        PdfDocument::from_bytes(page("ZapfDingbats", SUITS_BY_NAME, "<01020304>")).expect("open");
    let text = doc.extract_text(0).expect("extract");
    assert_eq!(text.trim(), "♠♥♦♣", "a109 a110 a111 a112 are the four suits");
}

#[test]
fn test_built_in_codes_above_octal_172_decode_to_their_symbols() {
    // Annex D.6: ♠ a109 253, ♣ a112 250, ❤ a104 244, ❛ a97 173.
    let doc =
        PdfDocument::from_bytes(page("ZapfDingbats", "", "(\\253\\250\\244\\173)")).expect("open");
    let text = doc.extract_text(0).expect("extract");
    assert_eq!(text.trim(), "♠♣❤❛");
}

#[test]
fn test_built_in_geometric_shapes_are_the_ones_annex_d6_lists() {
    // Annex D.6, octal 154–165: ● a71, ❍ a72, ■ a73, ❏ a74, ❐ a203, ❑ a75,
    // ❒ a204, ▲ a76, ▼ a77, ◆ a78.
    let doc = PdfDocument::from_bytes(page(
        "ZapfDingbats",
        "",
        "(\\154\\155\\156\\157\\160\\161\\162\\163\\164\\165)",
    ))
    .expect("open");
    let text = doc.extract_text(0).expect("extract");
    assert_eq!(text.trim(), "●❍■❏❐❑❒▲▼◆");
}

/// A font that is not ZapfDingbats may call its glyphs `a1`, `a2`, … too: a
/// TeX picture font (Type 3) does, and reading those names through Annex
/// D.6 put a pair of scissors into a paper's shuffle-product symbol. The set
/// belongs to the one font.
#[test]
fn test_a_type3_glyph_named_a1_is_not_read_as_a_dingbat() {
    let glyph = "1000 0 d0 0 0 500 500 re f\n";
    let content = "BT /T3 36 Tf 20 40 Td (\\001) Tj ET\n";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 100] /Contents 4 0 R \
         /Resources << /Font << /T3 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type3 /FontBBox [0 0 1000 1000] \
         /FontMatrix [0.001 0 0 0.001 0 0] /CharProcs << /a1 6 0 R >> \
         /Encoding << /Type /Encoding /Differences [1 /a1] >> \
         /FirstChar 1 /LastChar 1 /Widths [1000] /Resources << >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{glyph}\nendstream", glyph.len()),
    ];
    let mut pdf: Vec<u8> = b"%PDF-1.4\n".to_vec();
    let mut offsets = Vec::new();
    for (i, obj) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{obj}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    pdf.extend_from_slice(
        format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1).as_bytes(),
    );
    for off in offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            objects.len() + 1
        )
        .as_bytes(),
    );
    let doc = PdfDocument::from_bytes(pdf).expect("open");
    let text = doc.extract_text(0).expect("extract");
    assert!(!text.contains('✁'), "a Type 3 glyph named a1 is not scissors: {text:?}");
}

#[cfg(feature = "rendering")]
mod rendering {
    use super::*;
    use pdf_oxide::rendering::{render_page, RenderOptions};

    /// Fraction of dark pixels on the rendered page.
    fn ink(pdf: Vec<u8>) -> f64 {
        let doc = PdfDocument::from_bytes(pdf).expect("open");
        let png = render_page(&doc, 0, &RenderOptions::default())
            .expect("render")
            .data;
        let img = image::load_from_memory(&png)
            .expect("PNG decodes")
            .to_luma8();
        let dark = img.pixels().filter(|p| p[0] < 128).count();
        dark as f64 / (img.width() * img.height()) as f64
    }

    #[test]
    fn test_suits_selected_by_name_are_painted() {
        let by_name = ink(page("ZapfDingbats", SUITS_BY_NAME, "<01020304>"));
        let by_code = ink(page("ZapfDingbats", "", "(\\253\\252\\251\\250)"));
        assert!(by_name > 0.01, "four 36 pt suits leave ink; got {by_name:.4}");
        assert!(
            (by_name - by_code).abs() < 0.005,
            "the same suits by name ({by_name:.4}) and by code ({by_code:.4}) paint alike"
        );
    }

    #[test]
    fn test_symbol_greek_selected_by_name_paints_as_by_code() {
        // Annex D.5: alpha beta gamma delta are Symbol's a b g d.
        let names = "/Encoding << /Differences [1 /alpha /beta /gamma /delta] >>";
        let by_name = ink(page("Symbol", names, "<01020304>"));
        let by_code = ink(page("Symbol", "", "(abgd)"));
        assert!(by_name > 0.01, "four 36 pt Greek letters leave ink; got {by_name:.4}");
        assert!(
            (by_name - by_code).abs() < 0.005,
            "the same letters by name ({by_name:.4}) and by code ({by_code:.4}) paint alike"
        );
    }

    #[test]
    fn test_symbol_greek_is_painted() {
        // Annex D.5: a b g d are α β γ δ in Symbol's built-in encoding.
        let cov = ink(page("Symbol", "", "(abgd)"));
        assert!(cov > 0.01, "four 36 pt Greek letters leave ink; got {cov:.4}");
    }
}
