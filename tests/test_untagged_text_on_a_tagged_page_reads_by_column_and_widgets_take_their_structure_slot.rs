//! On a tagged page, the content the structure tree does not claim is read
//! in page content order, column by column (ISO 32000-1:2008 §14.8.2.3.1),
//! and a form field's value is read where the `Form` element referring to
//! its widget stands (§14.7.4.3 object references, §14.8.4.5).

mod tagged_pdf_support;

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;
use tagged_pdf_support::{build, Doc};

/// A tagged heading over two columns of eight lines each that no structure
/// element claims.
fn heading_over_two_unmarked_columns() -> Vec<u8> {
    let mut content = String::from(
        "BT /F1 16 Tf /H1 <</MCID 0>> BDC 1 0 0 1 72 740 Tm (Two columns of notes) Tj EMC ET\n",
    );
    content.push_str("BT /F1 10 Tf\n");
    for k in 0..8 {
        let y = 700 - 14 * k;
        content.push_str(&format!("1 0 0 1 72 {y} Tm (Left note line {k} ends here) Tj\n"));
        content.push_str(&format!("1 0 0 1 320 {y} Tm (Right note line {k} ends here) Tj\n"));
    }
    content.push_str("ET\n");
    build(&Doc {
        content: &content,
        root: "/K [8 0 R]",
        objects: vec![
            (8, "<< /Type /StructElem /S /Document /P 7 0 R /K [9 0 R] >>".into()),
            (9, "<< /Type /StructElem /S /H1 /P 8 0 R /Pg 3 0 R /K 0 >>".into()),
        ],
        ..Doc::default()
    })
}

fn assert_column_by_column(surface: &str, out: &str) {
    let at = |s: &str| {
        out.find(s)
            .unwrap_or_else(|| panic!("{surface}: {s:?} missing: {out}"))
    };
    let last_left = at("Left note line 7");
    let first_right = at("Right note line 0");
    assert!(
        at("Two columns of notes") < at("Left note line 0") && last_left < first_right,
        "{surface}: each column must read whole, the left first; got:\n{out}"
    );
}

#[test]
fn test_unmarked_columns_under_a_tagged_heading_read_column_by_column() {
    let doc = PdfDocument::from_bytes(heading_over_two_unmarked_columns()).unwrap();
    assert_column_by_column("text", &doc.extract_text(0).unwrap());
    let md = doc.to_markdown(0, &ConversionOptions::default()).unwrap();
    assert_column_by_column("markdown", &md);
}

/// A paragraph, a form field and another paragraph, top to bottom, the tree
/// `P`, `Form` (referring to the widget), `P`.
fn paragraph_field_paragraph() -> Vec<u8> {
    build(&Doc {
        content: "BT /F1 12 Tf\n\
            /P <</MCID 0>> BDC 1 0 0 1 72 740 Tm (The first paragraph comes before the field.) Tj EMC\n\
            /P <</MCID 1>> BDC 1 0 0 1 72 660 Tm (The second paragraph comes after it.) Tj EMC\n\
            ET\n",
        page_extra: "/Annots [12 0 R]",
        root: "/K [8 0 R]",
        objects: vec![
            (
                8,
                "<< /Type /StructElem /S /Document /P 7 0 R /K [9 0 R 10 0 R 11 0 R] >>".into(),
            ),
            (9, "<< /Type /StructElem /S /P /P 8 0 R /Pg 3 0 R /K 0 >>".into()),
            (
                10,
                "<< /Type /StructElem /S /Form /P 8 0 R /Pg 3 0 R \
                 /K [<< /Type /OBJR /Pg 3 0 R /Obj 12 0 R >>] >>"
                    .into(),
            ),
            (11, "<< /Type /StructElem /S /P /P 8 0 R /Pg 3 0 R /K 1 >>".into()),
            (
                12,
                "<< /Type /Annot /Subtype /Widget /FT /Tx /T (entry) /V (Entered value) \
                 /Rect [72 694 300 712] /P 3 0 R /StructParent 1 /F 4 >>"
                    .into(),
            ),
        ],
        ..Doc::default()
    })
}

#[test]
fn test_a_field_value_is_read_at_its_form_element() {
    let doc = PdfDocument::from_bytes(paragraph_field_paragraph()).unwrap();
    let opts = ConversionOptions::default();
    for (surface, out) in [
        ("text", doc.extract_text(0).unwrap()),
        ("markdown", doc.to_markdown(0, &opts).unwrap()),
        ("html", doc.to_html(0, &opts).unwrap()),
    ] {
        let at = |s: &str| {
            out.find(s)
                .unwrap_or_else(|| panic!("{surface}: {s:?} missing: {out}"))
        };
        assert!(
            at("first paragraph") < at("Entered value") && at("Entered value") < at("second paragraph"),
            "{surface}: the field value belongs between the paragraphs, where its Form element stands:\n{out}"
        );
    }
}
