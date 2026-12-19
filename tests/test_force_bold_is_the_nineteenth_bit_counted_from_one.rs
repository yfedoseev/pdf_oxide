//! ISO 32000-1:2008 Table 123 — the ForceBold font-descriptor flag is bit
//! position **19**, and bit positions in that table are **1-based**.
//!
//! So ForceBold is `1 << 18` = `0x40000`, not `1 << 19` = `0x80000`. The
//! specification settles it arithmetically without needing the table read at
//! all: the EXAMPLE at `docs/spec/pdf.md:19533` describes a descriptor "whose
//! Flags entry has the Serif, Nonsymbolic, and ForceBold flags (bits 2, 6, and
//! 19) set" and writes it as
//!
//! ```text
//! /Flags 262178 % Bits 2, 6, and 19
//! ```
//!
//! and `(1<<1) + (1<<5) + (1<<18) == 262178`. A reader testing `1 << 19` reads
//! that example as *not* bold.
//!
//! The off-by-one is the 1-based convention, which is why the constant here is
//! spelled `1 << 18` with the table's bit position in the comment rather than as
//! a bare hex literal — the literal is what made the two indistinguishable.
//!
//! Two directions matter, so both are asserted. A font that sets ForceBold must
//! report bold, and a font that sets only the *neighbouring* bit 20 must not:
//! testing one direction alone passes on a reader that reports every font bold.

use pdf_oxide::layout::FontWeight;
use pdf_oxide::PdfDocument;

/// A page drawing one run in a Type1 font whose descriptor carries `flags` and
/// **no other bold signal** — the base font is `Helvetica`, not
/// `Helvetica-Bold`, and `/FontWeight` and `/StemV` are absent. So the flag is
/// the only thing that can make this run bold, and a reader that ignores it has
/// nothing else to fall back on.
fn page_with_descriptor_flags(flags: i32) -> Vec<u8> {
    let content = b"BT /F1 12 Tf 72 700 Td (Weight) Tj ET\n".to_vec();
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
           /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_vec(),
        [
            format!("<< /Length {} >>\nstream\n", content.len()).into_bytes(),
            content,
            b"\nendstream".to_vec(),
        ]
        .concat(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica \
           /Encoding /WinAnsiEncoding /FontDescriptor 6 0 R >>"
            .to_vec(),
        format!(
            "<< /Type /FontDescriptor /FontName /Helvetica /Flags {flags} \
             /ItalicAngle 0 /Ascent 718 /Descent -207 /CapHeight 718 \
             /FontBBox [-166 -225 1000 931] >>"
        )
        .into_bytes(),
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

/// The weight the extractor reports for the page's only run.
fn reported_weight(flags: i32) -> FontWeight {
    let pdf = page_with_descriptor_flags(flags);
    let doc = PdfDocument::from_bytes(pdf).expect("fixture should parse");
    let spans = doc.extract_spans(0).expect("page 0 should extract");
    let span = spans
        .iter()
        .find(|s| s.text.contains("Weight"))
        .unwrap_or_else(|| panic!("the run is missing; the fixture drew nothing: {spans:?}"));
    span.font_weight
}

/// The spec's own example value: Serif | Nonsymbolic | ForceBold.
const SPEC_EXAMPLE_FLAGS: i32 = 262178;
/// ForceBold alone — Table 123 bit position 19, i.e. `1 << 18`.
const FORCE_BOLD: i32 = 1 << 18;
/// Bit position 20, the neighbour the defect tested instead. Table 123 defines
/// no flag at this position, so it must not make anything bold.
const BIT_POSITION_20: i32 = 1 << 19;
/// Serif | Nonsymbolic, the spec example with ForceBold cleared.
const SERIF_NONSYMBOLIC: i32 = (1 << 1) | (1 << 5);

#[test]
fn test_spec_example_flags_decompose_as_the_spec_says() {
    // Pure arithmetic, no PDF: this is the fact the whole test rests on, and it
    // fails loudly if anyone "fixes" the constants to match the code.
    assert_eq!(
        SERIF_NONSYMBOLIC | FORCE_BOLD,
        SPEC_EXAMPLE_FLAGS,
        "docs/spec/pdf.md:19533 writes bits 2, 6 and 19 as /Flags 262178, \
         so ForceBold is 1 << 18"
    );
}

#[test]
fn test_font_setting_force_bold_reports_bold() {
    assert_eq!(
        reported_weight(FORCE_BOLD),
        FontWeight::Bold,
        "Table 123 bit position 19 is ForceBold, so 1 << 18 must report bold"
    );
}

#[test]
fn test_spec_example_descriptor_reports_bold() {
    // The same assertion through the spec's own literal, so the test does not
    // depend on this file's arithmetic being right.
    assert_eq!(
        reported_weight(SPEC_EXAMPLE_FLAGS),
        FontWeight::Bold,
        "/Flags 262178 is the specification's own ForceBold example"
    );
}

#[test]
fn test_font_setting_only_bit_position_20_is_not_bold() {
    // The counter-case. Without it, a reader that reports every font bold
    // passes the two assertions above.
    assert_ne!(
        reported_weight(BIT_POSITION_20),
        FontWeight::Bold,
        "Table 123 defines no flag at bit position 20; 1 << 19 must not be read \
         as ForceBold"
    );
}

#[test]
fn test_font_setting_neither_bit_is_not_bold() {
    // Serif and Nonsymbolic say nothing about weight.
    assert_ne!(
        reported_weight(SERIF_NONSYMBOLIC),
        FontWeight::Bold,
        "Serif|Nonsymbolic carries no weight signal"
    );
}
