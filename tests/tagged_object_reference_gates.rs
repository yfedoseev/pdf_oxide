//! An object reference is not marked content: a page whose content names no
//! marked-content id keeps its geometric reading even when a form field on it
//! is placed by the structure tree.

mod tagged_pdf_support;

use pdf_oxide::PdfDocument;
use tagged_pdf_support::{build, Doc};

/// Two columns of unmarked text (no marked content ids at all) on a tagged
/// page whose only tagged content is one form field.
fn unmarked_columns_page(with_widget: bool) -> Vec<u8> {
    let mut content = String::from("BT /F1 12 Tf\n");
    for i in 0..8 {
        let y = 740 - i * 20;
        content.push_str(&format!(
            "1 0 0 1 72 {y} Tm (Left side sentence {} goes on a bit.) Tj\n",
            i + 1
        ));
        content.push_str(&format!(
            "1 0 0 1 380 {y} Tm (Right side sentence {} goes on a bit.) Tj\n",
            i + 1
        ));
    }
    content.push_str("ET\n");
    let (annots, kids, extra) = if with_widget {
        (
            "/Annots [12 0 R]",
            "/K [<< /Type /OBJR /Pg 3 0 R /Obj 12 0 R >>]",
            vec![(
                12,
                "<< /Type /Annot /Subtype /Widget /FT /Tx /T (n) /V (Jordan) \
                 /Rect [72 400 200 416] /P 3 0 R /StructParent 1 /F 4 >>"
                    .to_string(),
            )],
        )
    } else {
        ("", "", Vec::new())
    };
    let mut objects = vec![
        (8, "<< /Type /StructElem /S /Document /P 7 0 R /K [9 0 R] >>".to_string()),
        (9, format!("<< /Type /StructElem /S /Form /P 8 0 R /Pg 3 0 R {kids} >>")),
    ];
    objects.extend(extra);
    build(&Doc {
        content: &content,
        page_extra: annots,
        root: "/K [8 0 R]",
        objects,
        ..Doc::default()
    })
}

#[test]
fn an_owned_widget_does_not_turn_unmarked_columns_into_rows() {
    let plain = PdfDocument::from_bytes(unmarked_columns_page(false)).unwrap();
    let with = PdfDocument::from_bytes(unmarked_columns_page(true)).unwrap();
    let a = plain.extract_text(0).unwrap();
    let b = with.extract_text(0).unwrap();
    let left_last = |t: &str| t.find("Left side sentence 8").unwrap();
    let right_first = |t: &str| t.find("Right side sentence 1").unwrap();
    assert!(left_last(&a) < right_first(&a), "baseline reads by column: {a:?}");
    assert!(left_last(&b) < right_first(&b), "reads by column with the widget: {b:?}");
    assert!(b.contains("Jordan"), "{b:?}");
}
