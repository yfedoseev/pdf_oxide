//! The stand-in id an owned annotation travels under cannot be the id of real
//! marked content, and never leaves the converters.

mod tagged_pdf_support;

use pdf_oxide::PdfDocument;
use tagged_pdf_support::{build, Doc};

/// A content run whose marked-content id is 2^31 + 12 and a tree reference to
/// the same number, next to a field that is object 12.
fn colliding_page() -> Vec<u8> {
    build(&Doc {
        content: "BT /F1 12 Tf\n\
            /P <</MCID 0>> BDC 1 0 0 1 72 740 Tm (Name:) Tj EMC\n\
            /P <</MCID 1>> BDC 1 0 0 1 72 700 Tm (Date:) Tj EMC\n\
            /P <</MCID 2147483660>> BDC 1 0 0 1 72 600 Tm (Collide) Tj EMC\n\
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
                 /K [<< /Type /OBJR /Pg 3 0 R /Obj 12 0 R >> 2147483660] >>"
                    .into(),
            ),
            (11, "<< /Type /StructElem /S /P /P 8 0 R /Pg 3 0 R /K 1 >>".into()),
            (
                12,
                "<< /Type /Annot /Subtype /Widget /FT /Tx /T (n) /V (Jordan) \
                 /Rect [200 480 320 496] /P 3 0 R /StructParent 1 /F 4 >>"
                    .into(),
            ),
        ],
        ..Doc::default()
    })
}

#[test]
fn a_content_id_in_the_upper_half_does_not_share_the_fields_place() {
    let doc = PdfDocument::from_bytes(colliding_page()).unwrap();
    let text = doc.extract_text(0).unwrap();
    let name = text.find("Name:").unwrap();
    let value = text.find("Jordan").unwrap();
    let date = text.find("Date:").unwrap();
    let collide = text.find("Collide").expect("the run is still extracted");
    assert!(name < value && value < date, "field between its labels: {text:?}");
    assert!(
        collide > date,
        "an out-of-range id is not marked content the tree names: {text:?}"
    );
}

#[test]
fn no_public_span_carries_an_id_in_the_upper_half() {
    let doc = PdfDocument::from_bytes(colliding_page()).unwrap();
    for span in doc.extract_spans(0).unwrap() {
        assert!(span.mcid.is_none_or(|m| m < 0x8000_0000), "{span:?}");
    }
}

#[test]
fn a_tree_reference_in_the_upper_half_is_not_read() {
    let doc = PdfDocument::from_bytes(colliding_page()).unwrap();
    let tree = doc.structure_tree().unwrap().unwrap();
    fn ids(e: &pdf_oxide::structure::StructElem, out: &mut Vec<u32>) {
        for c in &e.children {
            match c {
                pdf_oxide::structure::StructChild::MarkedContentRef { mcid, .. } => out.push(*mcid),
                pdf_oxide::structure::StructChild::StructElem(k) => ids(k, out),
                _ => {},
            }
        }
    }
    let mut all = Vec::new();
    for r in &tree.root_elements {
        ids(r, &mut all);
    }
    all.sort_unstable();
    assert_eq!(all, vec![0, 1]);
}
