//! A non-embedded font named for one of the standard 14 families falls back
//! to a face of that family whatever its descriptor's Serif bit says.
//!
//! ISO 32000-1:2008 Table 332 (`docs/spec/pdf.md`:37445) orders the evidence
//! for a substitute: the font's family first, and the generic family derived
//! from `/Flags` only "if FontFamily is not found". `Times New Roman` is the
//! TrueType name of the standard 14's Times (§9.6.2.2), a family every reader
//! knows and fontconfig aliases to metric-compatible free faces. Word writes
//! `/Flags 32` — Nonsymbolic, Serif clear — on every font it does not embed,
//! and this release began ordering the generic families by that bit alone, so
//! two-column papers set in Times came out in a sans face, 7.6 grey levels
//! darker than poppler and 0.3.78. The bit decides only when the name
//! is not a family the resolver knows, which the premise test keeps.
//!
//! The assertions compare renders on the same host, so they hold whichever
//! faces are installed: a Times with the bit clear must render exactly as a
//! Times with the bit set, and differently from an Arial with the same bit.

#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

/// One line of text in a non-embedded TrueType font with the given
/// `/BaseFont` and `/Flags`.
fn page(base_font: &str, flags: u32) -> Vec<u8> {
    let content = b"BT /F1 24 Tf 20 40 Td (Hamburgefonstiv) Tj ET\n";
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let last = 6usize;
    let mut off = vec![0usize; last + 1];
    let mut obj = |pdf: &mut Vec<u8>, id: usize, dict: &str, data: Option<&[u8]>| {
        off[id] = pdf.len();
        match data {
            None => pdf.extend_from_slice(format!("{id} 0 obj\n{dict}\nendobj\n").as_bytes()),
            Some(d) => {
                pdf.extend_from_slice(
                    format!("{id} 0 obj\n<< {dict} /Length {} >>\nstream\n", d.len()).as_bytes(),
                );
                pdf.extend_from_slice(d);
                pdf.extend_from_slice(b"\nendstream\nendobj\n");
            },
        }
    };
    obj(&mut pdf, 1, "<< /Type /Catalog /Pages 2 0 R >>", None);
    obj(&mut pdf, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>", None);
    obj(
        &mut pdf,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 100] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>",
        None,
    );
    obj(&mut pdf, 4, "", Some(content));
    obj(
        &mut pdf,
        5,
        &format!(
            "<< /Type /Font /Subtype /TrueType /BaseFont /{base_font} \
             /FirstChar 32 /LastChar 126 /Encoding /WinAnsiEncoding /FontDescriptor 6 0 R >>"
        ),
        None,
    );
    obj(
        &mut pdf,
        6,
        &format!(
            "<< /Type /FontDescriptor /FontName /{base_font} /Flags {flags} \
             /FontBBox [-100 -250 1000 900] /ItalicAngle 0 /Ascent 900 /Descent -220 \
             /CapHeight 660 /StemV 80 >>"
        ),
        None,
    );
    let xref = pdf.len();
    pdf.extend_from_slice(format!("xref\n0 {}\n0000000000 65535 f \n", last + 1).as_bytes());
    for id in 1..=last {
        pdf.extend_from_slice(format!("{:010} 00000 n \n", off[id]).as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n", last + 1)
            .as_bytes(),
    );
    pdf
}

fn render(base_font: &str, flags: u32) -> Vec<u8> {
    let doc = PdfDocument::from_bytes(page(base_font, flags)).expect("fixture parses");
    render_page(&doc, 0, &RenderOptions::default())
        .expect("renders")
        .data
}

/// Nonsymbolic with the Serif bit clear: Word's descriptor for everything.
const NONSYMBOLIC: u32 = 32;
/// Nonsymbolic with the Serif bit (Table 123 position 2) set.
const NONSYMBOLIC_SERIF: u32 = 32 | 2;

#[test]
fn test_premise_the_serif_bit_alone_changes_the_face_of_an_unknown_name() {
    // The rule this test refines: on a name the resolver does not know, the
    // Serif bit still decides.
    let sans = render("Xyzzy", NONSYMBOLIC);
    let serif = render("Xyzzy", NONSYMBOLIC_SERIF);
    assert!(sans != serif, "the Serif bit picks the generic family for an unknown name");
}

#[test]
fn test_times_new_roman_with_the_serif_bit_clear_renders_as_times_with_it_set() {
    let flag_clear = render("Times#20New#20Roman", NONSYMBOLIC);
    let flag_set = render("Times#20New#20Roman", NONSYMBOLIC_SERIF);
    assert!(
        flag_clear == flag_set,
        "the name Times New Roman is serif whatever the bit says"
    );
}

#[test]
fn test_times_new_roman_with_the_serif_bit_clear_does_not_render_as_arial() {
    let times = render("Times#20New#20Roman", NONSYMBOLIC);
    let arial = render("Arial", NONSYMBOLIC);
    assert!(times != arial, "Times and Arial with the same flags are different faces");
}

#[test]
fn test_arial_with_the_serif_bit_set_renders_as_arial_with_it_clear() {
    // The name outranks the bit in the other direction too.
    let flag_set = render("Arial", NONSYMBOLIC_SERIF);
    let flag_clear = render("Arial", NONSYMBOLIC);
    assert!(flag_set == flag_clear, "Arial is the Helvetica family whatever the bit says");
}
