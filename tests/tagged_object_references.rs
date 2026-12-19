//! A structure element whose content is a whole object (an object reference
//! to a form field or a link) takes its place in the structure order.

mod tagged_pdf_support;

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;
use tagged_pdf_support::{build, Doc};

/// "Name:" at the top and "Date:" below it, then a form field whose value is
/// read between them by the structure tree although it sits lowest on the page.
fn form_with_field_between_labels() -> Vec<u8> {
    build(&Doc {
        content: "BT /F1 12 Tf\n\
            /P <</MCID 0>> BDC 1 0 0 1 72 740 Tm (Name:) Tj EMC\n\
            /P <</MCID 1>> BDC 1 0 0 1 72 700 Tm (Date:) Tj EMC\n\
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
                "<< /Type /Annot /Subtype /Widget /FT /Tx /T (name) /V (Jordan) \
                 /Rect [200 480 320 496] /P 3 0 R /StructParent 1 /F 4 >>"
                    .into(),
            ),
        ],
        ..Doc::default()
    })
}

#[test]
fn form_field_value_is_read_where_the_structure_tree_places_it() {
    let doc = PdfDocument::from_bytes(form_with_field_between_labels()).unwrap();
    let text = doc.extract_text(0).unwrap();
    let name = text.find("Name:").expect("Name:");
    let value = text.find("Jordan").expect("field value present");
    let date = text.find("Date:").expect("Date:");
    assert!(name < value && value < date, "value between the labels: {text:?}");
}

#[test]
fn form_field_value_keeps_its_structure_place_in_markdown() {
    let doc = PdfDocument::from_bytes(form_with_field_between_labels()).unwrap();
    let md = doc.to_markdown(0, &ConversionOptions::default()).unwrap();
    let name = md.find("Name:").expect("Name:");
    let value = md.find("Jordan").expect("field value present");
    let date = md.find("Date:").expect("Date:");
    assert!(name < value && value < date, "value between the labels: {md:?}");
}

#[test]
fn form_field_value_keeps_its_structure_place_in_html() {
    let doc = PdfDocument::from_bytes(form_with_field_between_labels()).unwrap();
    let html = doc.to_html(0, &ConversionOptions::default()).unwrap();
    let name = html.find("Name:").expect("Name:");
    let value = html.find("Jordan").expect("field value present");
    let date = html.find("Date:").expect("Date:");
    assert!(name < value && value < date, "value between the labels: {html:?}");
}

#[test]
fn form_field_without_an_object_reference_is_still_listed_after_the_page() {
    // The same page, but the form element holds no reference to the widget:
    // the value is not placed by the tree and follows the tagged text.
    let pdf = Doc {
        content: "BT /F1 12 Tf\n\
            /P <</MCID 0>> BDC 1 0 0 1 72 740 Tm (Name:) Tj EMC\n\
            /P <</MCID 1>> BDC 1 0 0 1 72 700 Tm (Date:) Tj EMC\n\
            ET\n",
        page_extra: "/Annots [12 0 R]",
        root: "/K [8 0 R]",
        objects: vec![
            (8, "<< /Type /StructElem /S /Document /P 7 0 R /K [9 0 R 11 0 R] >>".into()),
            (9, "<< /Type /StructElem /S /P /P 8 0 R /Pg 3 0 R /K 0 >>".into()),
            (11, "<< /Type /StructElem /S /P /P 8 0 R /Pg 3 0 R /K 1 >>".into()),
            (
                12,
                "<< /Type /Annot /Subtype /Widget /FT /Tx /T (name) /V (Jordan) \
                 /Rect [200 480 320 496] /P 3 0 R /F 4 >>"
                    .into(),
            ),
        ],
        ..Doc::default()
    };
    let doc = PdfDocument::from_bytes(build(&pdf)).unwrap();
    let text = doc.extract_text(0).unwrap();
    let value = text.find("Jordan").expect("field value present");
    let date = text.find("Date:").expect("Date:");
    assert!(date < value, "unplaced value follows the tagged text: {text:?}");
}

#[test]
fn link_element_with_an_annotation_reference_gives_its_target_to_markdown() {
    let pdf = build(&Doc {
        content: "BT /F1 12 Tf\n\
            /P <</MCID 0>> BDC 1 0 0 1 72 740 Tm (See the) Tj EMC\n\
            /Link <</MCID 1>> BDC 1 0 0 1 72 720 Tm (project page) Tj EMC\n\
            ET\n",
        page_extra: "/Annots [12 0 R]",
        root: "/K [8 0 R]",
        objects: vec![
            (8, "<< /Type /StructElem /S /Document /P 7 0 R /K [9 0 R 10 0 R] >>".into()),
            (9, "<< /Type /StructElem /S /P /P 8 0 R /Pg 3 0 R /K 0 >>".into()),
            (
                10,
                "<< /Type /StructElem /S /Link /P 8 0 R /Pg 3 0 R \
                 /K [1 << /Type /OBJR /Pg 3 0 R /Obj 12 0 R >>] >>"
                    .into(),
            ),
            (
                12,
                "<< /Type /Annot /Subtype /Link /Rect [72 718 160 732] /P 3 0 R \
                 /StructParent 1 /A << /S /URI /URI (https://example.test/page) >> >>"
                    .into(),
            ),
        ],
        ..Doc::default()
    });
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let md = doc.to_markdown(0, &ConversionOptions::default()).unwrap();
    assert!(
        md.contains("[project page](https://example.test/page)"),
        "the link text carries the annotation target: {md:?}"
    );
}

#[test]
fn an_object_reference_without_a_page_takes_its_elements() {
    // The OBJR names no /Pg; the form element's own /Pg places the field.
    let pdf = build(&Doc {
        content: "BT /F1 12 Tf\n\
            /P <</MCID 0>> BDC 1 0 0 1 72 740 Tm (Name:) Tj EMC\n\
            /P <</MCID 1>> BDC 1 0 0 1 72 700 Tm (Date:) Tj EMC\n\
            ET\n",
        page_extra: "/Annots [12 0 R]",
        root: "/K [8 0 R]",
        objects: vec![
            (8, "<< /Type /StructElem /S /Document /P 7 0 R /K [9 0 R 10 0 R 11 0 R] >>".into()),
            (9, "<< /Type /StructElem /S /P /P 8 0 R /Pg 3 0 R /K 0 >>".into()),
            (
                10,
                "<< /Type /StructElem /S /Form /P 8 0 R /Pg 3 0 R /K [<< /Type /OBJR /Obj 12 0 R >>] >>"
                    .into(),
            ),
            (11, "<< /Type /StructElem /S /P /P 8 0 R /Pg 3 0 R /K 1 >>".into()),
            (
                12,
                "<< /Type /Annot /Subtype /Widget /FT /Tx /T (n) /V (Jordan) \
                 /Rect [200 480 320 496] /P 3 0 R /F 4 >>"
                    .into(),
            ),
        ],
        ..Doc::default()
    });
    let text = PdfDocument::from_bytes(pdf)
        .unwrap()
        .extract_text(0)
        .unwrap();
    let (n, v, d) = (
        text.find("Name:").unwrap(),
        text.find("Jordan").unwrap(),
        text.find("Date:").unwrap(),
    );
    assert!(n < v && v < d, "{text:?}");
}
