//! A structure element whose content is a whole object takes its place in the
//! structure order and contributes what the object holds (ISO 32000-1:2008
//! §14.7.4.3): a `Figure` whose content is a form XObject with text.

mod tagged_pdf_support;

use pdf_oxide::PdfDocument;
use tagged_pdf_support::{build, Doc};

/// "Before" and "After" paragraphs, with a `Figure` between them in the
/// structure order whose content is a form XObject drawing `form` (a content
/// stream) at the foot of the page. `extra` adds objects numbered from 13.
fn figure_page(form: &str, extra: Vec<(usize, String)>) -> Vec<u8> {
    let mut objects = vec![
        (
            8,
            "<< /Type /StructElem /S /Document /P 7 0 R /K [9 0 R 10 0 R 11 0 R] >>".to_string(),
        ),
        (9, "<< /Type /StructElem /S /P /P 8 0 R /Pg 3 0 R /K 0 >>".to_string()),
        (
            10,
            "<< /Type /StructElem /S /Figure /P 8 0 R /Pg 3 0 R \
             /K [<< /Type /OBJR /Pg 3 0 R /Obj 12 0 R >>] >>"
                .to_string(),
        ),
        (11, "<< /Type /StructElem /S /P /P 8 0 R /Pg 3 0 R /K 1 >>".to_string()),
        (
            12,
            format!(
                "<< /Type /XObject /Subtype /Form /BBox [0 0 612 792] /StructParent 1 \
                 /Resources << /Font << /F1 5 0 R >> /XObject << /Inner 13 0 R >> >> \
                 /Length {} >>\nstream\n{form}\nendstream",
                form.len()
            ),
        ),
    ];
    objects.extend(extra);
    build(&Doc {
        content: "BT /F1 12 Tf\n\
            /P <</MCID 0>> BDC 1 0 0 1 72 740 Tm (Before) Tj EMC\n\
            /P <</MCID 1>> BDC 1 0 0 1 72 700 Tm (After) Tj EMC\n\
            ET\n/Fig1 Do\n",
        root: "/K [8 0 R]",
        page_extra: "",
        objects,
        ..Doc::default()
    })
}

/// The page with the form named in its resources.
fn with_form_resource(bytes: Vec<u8>) -> Vec<u8> {
    String::from_utf8_lossy(&bytes)
        .replace(
            "/Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R",
            "/Resources << /Font << /F1 5 0 R >> /XObject << /Fig1 12 0 R >> >> /Contents 4 0 R",
        )
        .into_bytes()
}

fn assert_between(bytes: Vec<u8>, middle: &str) {
    let doc = PdfDocument::from_bytes(with_form_resource(bytes)).unwrap();
    let text = doc.extract_text(0).unwrap();
    let (a, b, c) = (text.find("Before"), text.find(middle), text.find("After"));
    assert!(
        a.is_some() && b.is_some() && c.is_some() && a < b && b < c,
        "the figure's text {middle:?} is not between the paragraphs: {text:?}"
    );
}

#[test]
fn test_a_figure_that_is_a_form_xobject_gives_its_text_in_structure_order() {
    assert_between(
        figure_page("BT /F1 12 Tf 1 0 0 1 72 100 Tm (Chart title) Tj ET", vec![]),
        "Chart title",
    );
}

#[test]
fn test_a_form_with_marked_content_of_its_own_keeps_all_its_text_in_place() {
    // An unnumbered sequence and a numbered one inside the form, text after
    // each of them.
    let form = "BT /F1 12 Tf /Span BMC 1 0 0 1 72 100 Tm (Chart) Tj EMC \
                /P <</MCID 0>> BDC 1 0 0 1 72 88 Tm (Legend) Tj EMC \
                1 0 0 1 72 76 Tm (Source) Tj ET";
    let bytes = figure_page(form, vec![]);
    for word in ["Chart", "Legend", "Source"] {
        assert_between(bytes.clone(), word);
    }
}

#[test]
fn test_a_form_drawing_another_form_keeps_the_inner_text_in_place() {
    let bytes = figure_page(
        "BT /F1 12 Tf 1 0 0 1 72 100 Tm (Outer) Tj ET /Inner Do",
        vec![(
            13,
            "<< /Type /XObject /Subtype /Form /BBox [0 0 612 792] \
             /Resources << /Font << /F1 5 0 R >> >> /Length 43 >>\nstream\n\
             BT /F1 12 Tf 1 0 0 1 72 60 Tm (Inner) Tj ET\nendstream"
                .to_string(),
        )],
    );
    assert_between(bytes.clone(), "Outer");
    assert_between(bytes, "Inner");
}
