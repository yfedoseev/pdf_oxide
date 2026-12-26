//! `has_text_layer` is asked whether a page needs OCR: a text object that
//! shows nothing is no text layer (ISO 32000-1:2008 §9.4.1, §9.4.3).

use pdf_oxide::document::PdfDocument;

mod common;
use common::raw_pdf::{one_page, one_page_bodies, raw_pdf, stream_body, HELVETICA};

const FONT: &str = "/Resources << /Font << /F1 5 0 R >> >>";

fn has_text_layer(pdf: Vec<u8>) -> bool {
    let doc = PdfDocument::from_bytes(pdf).expect("open");
    doc.has_text_layer(0).expect("has_text_layer")
}

fn page_has_text_layer(content: &str) -> bool {
    has_text_layer(one_page(FONT, content, HELVETICA, vec![]))
}

#[test]
fn test_a_page_that_shows_nothing_has_no_text_layer() {
    for content in [
        "",
        "0 0 10 10 re f",
        "BT ET",
        "BT /F1 12 Tf 100 700 Td () Tj ET",
        "BT /F1 12 Tf 100 700 Td [() -500 ()] TJ ET",
        "BT /F1 12 Tf 100 700 Td (   ) Tj ET",
        "0 0 10 10 re f % (a comment\n",
        "q 0 0 10 10 re f Q \0\n",
        // Text that extraction leaves out: under a clip, and off the page.
        "0 0 10 10 re W n BT /F1 12 Tf 100 700 Td (ab) Tj ET",
        "BT /F1 12 Tf 100 1700 Td (ab) Tj ET",
    ] {
        assert!(!page_has_text_layer(content), "{content}");
    }
}

#[test]
fn test_a_page_that_shows_text_has_a_text_layer() {
    for content in [
        "BT /F1 12 Tf 100 700 Td (ab) Tj ET",
        // The invisible text that OCR puts over a scan.
        "BT /F1 12 Tf 3 Tr 100 700 Td (ab) Tj ET",
    ] {
        assert!(page_has_text_layer(content), "{content}");
    }
}

#[test]
fn test_the_text_of_a_form_is_text_of_the_page() {
    let page = |form: &str| {
        let form = stream_body(
            "/Type /XObject /Subtype /Form /BBox [0 0 612 792] /Resources << /Font << /F1 5 0 R >> >>",
            form.as_bytes(),
        );
        let page_entries = "/Resources << /XObject << /Fm 6 0 R >> >>";
        raw_pdf(&one_page_bodies(page_entries, "/Fm Do", HELVETICA, vec![form]), 0)
    };
    assert!(has_text_layer(page("BT /F1 12 Tf 100 700 Td (ab) Tj ET")));
    assert!(!has_text_layer(page("BT ET")));
}

#[test]
fn test_text_in_a_hidden_layer_is_no_text_layer() {
    let page = |state: &str| {
        let resources = "/Resources << /Font << /F1 5 0 R >> /Properties << /L 6 0 R >> >>";
        let content = "/OC /L BDC BT /F1 12 Tf 100 700 Td (ab) Tj ET EMC";
        let layer = b"<< /Type /OCG /Name (Layer) >>".to_vec();
        let mut bodies = one_page_bodies(resources, content, HELVETICA, vec![layer]);
        bodies[0] = format!(
            "<< /Type /Catalog /Pages 2 0 R /OCProperties << /OCGs [6 0 R] /D << /{state} [6 0 R] >> >> >>"
        )
        .into_bytes();
        raw_pdf(&bodies, 0)
    };
    assert!(has_text_layer(page("ON")));
    assert!(!has_text_layer(page("OFF")));
}

/// Where nothing was found but part of the page was not read, the caller is told
/// to go on and extract.
#[test]
fn test_a_page_that_is_not_read_whole_may_have_a_text_layer() {
    let damaged =
        |entries: &str| stream_body(&format!("{entries} /Filter /FlateDecode"), b"damaged");
    let form = damaged("/Type /XObject /Subtype /Form /BBox [0 0 612 792]");
    let resources = "/Resources << /Font << /F1 5 0 R >> /XObject << /Fm 6 0 R >> >>";
    let with_form = one_page_bodies(resources, "/Fm Do", HELVETICA, vec![form]);

    let mut with_contents = one_page_bodies(FONT, "", HELVETICA, vec![damaged("")]);
    let page = String::from_utf8(with_contents[2].clone()).expect("the page's dictionary");
    let page = page.replace("/Contents 4 0 R", "/Contents [4 0 R 6 0 R]");
    with_contents[2] = page.into_bytes();

    for bodies in [with_form, with_contents] {
        let doc = PdfDocument::from_bytes(raw_pdf(&bodies, 0)).expect("open");
        // Asked twice: what was kept of the first reading does not change it.
        assert!(doc.has_text_layer(0).expect("first"));
        assert!(doc.has_text_layer(0).expect("second"));
    }
}

/// Of a long page only the places that may show text are read, from the line of
/// the marked content they stand in.
#[test]
fn test_a_long_page_that_shows_nothing_has_no_text_layer() {
    for properties in [
        "/Type /Pagination\n/BBox [0 0 1 1]",
        "/Alt (A chart\nof sales)",
    ] {
        let content = "0 0 10 10 re f\n".repeat(20_000)
            + &format!("/Artifact <<{properties}>> BDC BT ET EMC");
        assert!(!page_has_text_layer(&content), "{properties}");
    }
}

/// Bytes of the page that are no instruction may have been the text it shows.
#[test]
fn test_a_page_with_instructions_that_cannot_be_read_may_have_a_text_layer() {
    for content in [
        "BT /F1 12 Tf 100 700 Td (never closed Tj ET",
        "BT /F1 12 Tf 100 700 Td <6162) Tj ET",
        "BT ET (never closed Tj",
        "BT ET BI /W 1 /H 1 /BPC 8 ID x BT /F1 12 Tf (ab) Tj ET",
        "BT ET ) (ab) Tj",
        "0 0 10 10 re f ( BT /F1 12 Tf 100 700 Td (ab) Tj ET",
        "0 0 10 10 re f < BT /F1 12 Tf 100 700 Td (ab) Tj ET",
        "0 0 10 10 re f [ BT /F1 12 Tf 100 700 Td (ab) Tj ET",
    ] {
        assert!(page_has_text_layer(content), "{content}");
    }
}

/// A damaged image is no text, whether it was decoded before or not.
#[test]
fn test_a_damaged_image_is_no_text_layer() {
    let image = stream_body(
        "/Type /XObject /Subtype /Image /Width 2 /Height 2 /BitsPerComponent 8 \
         /ColorSpace /DeviceGray /Filter /ASCIIHexDecode",
        b"00FF!",
    );
    let resources = "/Resources << /Font << /F1 5 0 R >> /XObject << /Im 6 0 R >> >>";
    let content = "BT ET /Im Do /Im Do";
    let bodies = one_page_bodies(resources, content, HELVETICA, vec![image]);
    let doc = PdfDocument::from_bytes(raw_pdf(&bodies, 0)).expect("open");
    assert!(!doc.has_text_layer(0).expect("before"));
    // Whether the image can be shown is not asked here.
    let _ = doc.extract_images(0);
    assert!(!doc.has_text_layer(0).expect("after"));
}

/// The digits of `instructions` as an `ASCIIHexDecode` stream that breaks off.
fn cut_stream(entries: &str, instructions: &str) -> Vec<u8> {
    let digits: String = instructions.bytes().map(|b| format!("{b:02X}")).collect();
    stream_body(&format!("{entries} /Filter /ASCIIHexDecode"), format!("{digits}!").as_bytes())
}

/// What a filter gives before the damage of a stream is read, and the rest may
/// have been text.
#[test]
fn test_a_page_with_a_stream_that_breaks_off_may_have_a_text_layer() {
    let mut with_contents = one_page_bodies(FONT, "", HELVETICA, vec![]);
    with_contents[3] = cut_stream("", "0 0 10 10 re f ");

    let resources = "/Resources << /Font << /F1 5 0 R >> /XObject << /Fm 6 0 R >> >>";
    let form = |instructions: &str| {
        // With a font of its own, the form is one whose text is kept for its next use.
        let entries = "/Type /XObject /Subtype /Form /BBox [0 0 612 792] \
                       /Resources << /Font << /F1 5 0 R >> >>";
        let form = cut_stream(entries, instructions);
        one_page_bodies(resources, "/Fm Do", HELVETICA, vec![form])
    };

    for bodies in [with_contents, form("0 0 10 10 re f "), form("BT ET ")] {
        let doc = PdfDocument::from_bytes(raw_pdf(&bodies, 0)).expect("open");
        // The stream is decoded once: what was kept of it must tell as well.
        for _ in 0..4 {
            assert!(doc.has_text_layer(0).expect("has_text_layer"));
            assert_eq!(doc.extract_text(0).expect("text"), "");
        }
    }
}

/// The damage of a form is told through the form that draws it.
#[test]
fn test_a_form_that_breaks_off_inside_another_may_have_a_text_layer() {
    let form = "/Type /XObject /Subtype /Form /BBox [0 0 612 792]";
    let outer = format!("{form} /Resources << /Font << /F1 5 0 R >> /XObject << /In 7 0 R >> >>");
    let inner = format!("{form} /Resources << /Font << /F1 5 0 R >> >>");
    let forms = vec![stream_body(&outer, b"/In Do"), cut_stream(&inner, "BT ET ")];
    let page_entries = "/Resources << /XObject << /Fm 6 0 R >> >>";
    let bodies = one_page_bodies(page_entries, "/Fm Do", HELVETICA, forms);
    let doc = PdfDocument::from_bytes(raw_pdf(&bodies, 0)).expect("open");
    for _ in 0..5 {
        assert!(doc.has_text_layer(0).expect("has_text_layer"));
    }
}

/// Two pages draw one form, and the first has drawn the damaged form inside it
/// before: the answer is the same for both, in either order.
#[test]
fn test_a_form_whose_damage_was_met_before_may_have_a_text_layer() {
    let form = "/Type /XObject /Subtype /Form /BBox [0 0 612 792]";
    let outer = format!("{form} /Resources << /Font << /F1 5 0 R >> /XObject << /In 7 0 R >> >>");
    let page_entries = "/Resources << /XObject << /Fm 6 0 R /In 7 0 R >> >>";
    let more = vec![
        stream_body(&outer, b"/In Do"),
        cut_stream(form, "0 0 10 10 re f "),
        format!("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] {page_entries} /Contents 9 0 R >>")
            .into_bytes(),
        stream_body("", b"/Fm Do"),
    ];
    let mut bodies = one_page_bodies(page_entries, "/In Do /Fm Do", HELVETICA, more);
    bodies[1] = b"<< /Type /Pages /Kids [3 0 R 8 0 R] /Count 2 >>".to_vec();
    for order in [[0, 0, 0, 1], [1, 1, 1, 0]] {
        let doc = PdfDocument::from_bytes(raw_pdf(&bodies, 0)).expect("open");
        for page in order {
            assert!(doc.has_text_layer(page).expect("has_text_layer"), "page {page} in {order:?}");
        }
    }
}

/// A form that does not parse is content that is not read.
#[test]
fn test_a_form_that_does_not_load_may_have_a_text_layer() {
    let page_entries = "/Resources << /XObject << /Fm 6 0 R >> >>";
    let form = b"<< /Type /XObject /Subtype /Form /BBox [0 0 612 792] ]".to_vec();
    let bodies = one_page_bodies(page_entries, "/Fm Do", HELVETICA, vec![form]);
    let doc = PdfDocument::from_bytes(raw_pdf(&bodies, 0)).expect("open");
    for _ in 0..3 {
        assert!(doc.has_text_layer(0).expect("has_text_layer"));
        assert_eq!(doc.extract_text(0).expect("text"), "");
    }
}

/// Text is shown in a font (§9.3.1), so a scan with none has no text in the
/// part that was not read either.
#[test]
fn test_a_page_without_fonts_has_no_text_layer_however_damaged() {
    for damage in [
        cut_stream("", "0 0 10 10 re f "),
        stream_body("/Filter /FlateDecode", b"damaged"),
    ] {
        let mut bodies = one_page_bodies("/Resources << >>", "", HELVETICA, vec![]);
        bodies[3] = damage;
        assert!(!has_text_layer(raw_pdf(&bodies, 0)));
    }
}

/// Content that was read whole leaves nothing to look for, even where a warning
/// says that some of it is left out of the text: the content of a `Private`
/// element is not exported (§14.8.4.2, Table 333).
#[test]
fn test_a_page_whose_text_is_private_has_no_text_layer() {
    let page = |kind: &str| {
        let content = "/P << /MCID 0 >> BDC BT /F1 12 Tf 100 700 Td (ab) Tj ET EMC";
        let entries = format!("{FONT} /StructParents 0");
        let tree = vec![
            b"<< /Type /StructTreeRoot /K [7 0 R] /ParentTree 8 0 R >>".to_vec(),
            format!("<< /Type /StructElem /S /{kind} /P 6 0 R /Pg 3 0 R /K [0] >>").into_bytes(),
            b"<< /Nums [0 [7 0 R]] >>".to_vec(),
        ];
        let mut bodies = one_page_bodies(&entries, content, HELVETICA, tree);
        bodies[0] =
            b"<< /Type /Catalog /Pages 2 0 R /MarkInfo << /Marked true >> /StructTreeRoot 6 0 R >>"
                .to_vec();
        raw_pdf(&bodies, 0)
    };
    assert!(has_text_layer(page("P")));
    assert!(!has_text_layer(page("Private")));
}

/// An annotation is drawn over the page (§12.5), and is no part of its content.
#[test]
fn test_the_text_of_an_annotation_is_not_text_of_the_page() {
    let note = "<< /Type /Annot /Subtype /Text /Rect [10 10 30 30] /Contents (note) >>";
    let page = format!("{FONT} /Annots [{note}]");
    assert!(!has_text_layer(one_page(&page, "BT ET", HELVETICA, vec![])));
}
