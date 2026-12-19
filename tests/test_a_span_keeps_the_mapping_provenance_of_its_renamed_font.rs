//! A span reports how its text was mapped to Unicode (`provenance`) whatever
//! its font's base name: the resource name a page selects a font by and the
//! font's `/BaseFont` are different names for one font (ISO 32000-1:2008
//! §7.8.3, §9.6.2), and the mapping (§9.10.2, a `/ToUnicode` CMap here) is
//! the font's.
//!
//! The control is the same page with a font whose `/BaseFont` is its
//! resource name.

mod common;

use pdf_oxide::model::MappingProvenance;
use pdf_oxide::PdfDocument;

const TO_UNICODE: &str = "/CIDInit /ProcSet findresource begin 12 dict begin begincmap \
/CMapName /Sample-UCS def /CMapType 2 def \
1 begincodespacerange <00> <FF> endcodespacerange \
3 beginbfchar <41> <0041> <42> <0042> <43> <0043> endbfchar \
endcmap CMapName currentdict /CMap defineresource pop end end";

/// The provenance of the span reading "ABC", drawn with /F1 whose
/// `/BaseFont` is `base`.
fn provenance_with_base_font(base: &str) -> Option<MappingProvenance> {
    let pdf = common::build_pdf_from_objects(&[
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
              /Resources << /Font << /F1 5 0 R >> >> >>"
                .to_vec(),
        ),
        (4, 0, common::stream_body("", b"BT /F1 12 Tf 72 700 Td (ABC) Tj ET")),
        (
            5,
            0,
            format!("<< /Type /Font /Subtype /Type1 /BaseFont /{base} /ToUnicode 6 0 R >>")
                .into_bytes(),
        ),
        (6, 0, common::stream_body("", TO_UNICODE.as_bytes())),
    ]);
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let spans = doc.extract_spans(0).unwrap();
    let span = spans
        .iter()
        .find(|s| s.text.contains("ABC"))
        .expect("the ABC run");
    span.provenance
}

#[test]
fn test_a_subset_font_s_span_reports_its_to_unicode_provenance() {
    assert_eq!(
        provenance_with_base_font("F1"),
        Some(MappingProvenance::ToUnicode),
        "control: a font named as its resource"
    );
    assert_eq!(
        provenance_with_base_font("ABCDEF+Body"),
        Some(MappingProvenance::ToUnicode),
        "a font whose base name is not its resource name"
    );
}
