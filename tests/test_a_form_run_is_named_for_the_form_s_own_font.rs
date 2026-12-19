//! A run a form XObject draws with a font of its own resources is named for
//! that font, and reports that font's mapping, not the page's font of the
//! same resource name (ISO 32000-1:2008 §8.10.1: the form's `/Resources`
//! apply while it runs; §7.8.3).

mod common;

use pdf_oxide::model::MappingProvenance;
use pdf_oxide::PdfDocument;

const TO_UNICODE: &str = "/CIDInit /ProcSet findresource begin 12 dict begin begincmap \
/CMapName /Sample-UCS def /CMapType 2 def \
1 begincodespacerange <00> <FF> endcodespacerange \
4 beginbfchar <61> <0061> <62> <0062> <63> <0063> <64> <0064> endbfchar \
endcmap CMapName currentdict /CMap defineresource pop end end";

#[test]
fn test_a_run_in_a_form_is_named_for_the_form_s_f1_and_the_page_run_for_the_page_s() {
    let pdf = common::build_pdf_from_objects(&[
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
              /Resources << /Font << /F1 5 0 R >> /XObject << /Fm 6 0 R >> >> >>"
                .to_vec(),
        ),
        (4, 0, common::stream_body("", b"q /Fm Do Q BT /F1 12 Tf 72 600 Td (cd) Tj ET")),
        (
            5,
            0,
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /ToUnicode 8 0 R >>".to_vec(),
        ),
        (
            6,
            0,
            common::stream_body(
                "/Type /XObject /Subtype /Form /BBox [0 0 612 792] \
                 /Resources << /Font << /F1 7 0 R >> >>",
                b"BT /F1 12 Tf 72 700 Td (ab) Tj ET",
            ),
        ),
        (
            7,
            0,
            b"<< /Type /Font /Subtype /Type1 /BaseFont /QWERTY+Serif /ToUnicode 8 0 R >>".to_vec(),
        ),
        (8, 0, common::stream_body("", TO_UNICODE.as_bytes())),
    ]);
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let spans = doc.extract_spans(0).unwrap();
    let find = |t: &str| {
        spans
            .iter()
            .find(|s| s.text.contains(t))
            .unwrap_or_else(|| panic!("{t}: {spans:?}"))
    };
    let in_form = find("ab");
    let on_page = find("cd");
    assert_eq!(on_page.font_name, "Helvetica", "control: the page's own run");
    assert_eq!(in_form.font_name, "QWERTY+Serif", "the run the form drew with its own /F1");
    assert_eq!(in_form.provenance, Some(MappingProvenance::ToUnicode));
}
