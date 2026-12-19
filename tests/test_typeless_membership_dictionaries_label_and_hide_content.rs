//! A membership dictionary with no `/Type` (recognised by `/OCGs` or `/VE`, which a
//! group never carries) must be treated alike by every consumer of optional
//! content: the layer label of an extracted path, the text extractor and the
//! renderer. A group that has no `/Name` is still switched off by the default
//! configuration's `/OFF` array, by identity.
//!
//! Which tests fail on the code before the typeless fix is stated per test:
//! "guard" means the assertion also holds there.

mod common;

use common::build_pdf_from_objects;
use pdf_oxide::PdfDocument;

/// Objects: 6 = the properties dictionary under test, 7 = group `Layer`
/// (named), 8 = a group without a label. `config` is the `/D` dictionary.
fn pdf(content: &str, props: &str, config: &str) -> Vec<u8> {
    let objects: Vec<(u32, u16, Vec<u8>)> = vec![
        (
            1,
            0,
            format!(
                "<< /Type /Catalog /Pages 2 0 R /OCProperties << /OCGs [7 0 R 8 0 R] /D {config} >> >>"
            )
            .into_bytes(),
        ),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents 4 0 R \
              /Resources << /Font << /F1 5 0 R >> /Properties << /MC0 6 0 R >> >> >>"
                .to_vec(),
        ),
        (
            4,
            0,
            format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()).into_bytes(),
        ),
        (
            5,
            0,
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
                .to_vec(),
        ),
        (6, 0, props.as_bytes().to_vec()),
        (7, 0, b"<< /Type /OCG /Name (Layer) >>".to_vec()),
        (8, 0, b"<< /Type /OCG >>".to_vec()),
    ];
    build_pdf_from_objects(&objects)
}

const TEXT_IN_LAYER: &str =
    "BT /F1 14 Tf 20 100 Td (Before) Tj ET /OC /MC0 BDC BT /F1 14 Tf 20 60 Td (Inside) Tj ET EMC \
     BT /F1 14 Tf 20 20 Td (After) Tj ET";

fn words(pdf: Vec<u8>) -> String {
    let doc = PdfDocument::from_bytes(pdf).expect("fixture parses");
    doc.extract_text(0)
        .expect("text")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

// ---------------------------------------------------------------- layer label

const STROKE_IN_LAYER: &str = "/OC /MC0 BDC 10 10 m 90 10 l S EMC 10 50 m 90 50 l S";

fn layers(props: &str) -> (Option<String>, Option<String>) {
    let doc =
        PdfDocument::from_bytes(pdf(STROKE_IN_LAYER, props, "<< /BaseState /ON >>")).expect("open");
    let paths = doc.extract_paths(0).expect("paths");
    assert_eq!(paths.len(), 2, "two strokes");
    (paths[0].layer.clone(), paths[1].layer.clone())
}

/// Red before: the label path asked for `/Type /OCMD` and found no group.
#[test]
fn test_a_typeless_membership_dictionary_labels_a_path_with_its_group() {
    let (inside, outside) = layers("<< /OCGs [7 0 R] /P /AnyOn >>");
    assert_eq!(inside.as_deref(), Some("Layer"));
    assert_eq!(outside, None);
}

/// Red before: same reason, with `/OCGs` a single group and no policy.
#[test]
fn test_a_typeless_membership_dictionary_over_one_group_labels_a_path() {
    let (inside, _) = layers("<< /OCGs 7 0 R >>");
    assert_eq!(inside.as_deref(), Some("Layer"));
}

/// Guard: a typed membership dictionary was labelled before.
#[test]
fn test_a_typed_membership_dictionary_labels_a_path_with_its_group() {
    let (inside, _) = layers("<< /Type /OCMD /OCGs [7 0 R] >>");
    assert_eq!(inside.as_deref(), Some("Layer"));
}

/// Guard: a group labels by its own name.
#[test]
fn test_a_group_labels_a_path_with_its_name() {
    let (inside, _) = layers("<< /Type /OCG /Name (Own) >>");
    assert_eq!(inside.as_deref(), Some("Own"));
}

/// Guard: a membership dictionary with an expression only has no group to name;
/// the path is left unlabelled instead of getting a wrong label.
#[test]
fn test_a_typeless_expression_only_membership_dictionary_leaves_a_path_unlabelled() {
    let (inside, _) = layers("<< /VE [/Not 7 0 R] >>");
    assert_eq!(inside, None);
}

// ------------------------------------------------------------- text visibility

/// Guard: text in a visible group is extracted.
#[test]
fn test_text_in_a_visible_group_is_extracted() {
    let out = words(pdf(TEXT_IN_LAYER, "<< /Type /OCG /Name (Layer) >>", "<< /BaseState /ON >>"));
    assert_eq!(out, "Before Inside After");
}

/// Guard: text in a group the configuration turns off is dropped.
#[test]
fn test_text_in_a_labelled_group_that_is_off_is_not_extracted() {
    let out = words(pdf(TEXT_IN_LAYER, "<< /Type /OCG /Name (Layer) >>", "<< /OFF [6 0 R] >>"));
    assert_eq!(out, "Before After");
}

/// A group with no label is on or off by identity, not by its name (it has none).
/// Red before the group-by-identity fix.
#[test]
fn test_text_in_an_unlabelled_group_that_is_off_is_not_extracted() {
    let out = words(pdf(TEXT_IN_LAYER, "<< /Type /OCG >>", "<< /OFF [6 0 R] >>"));
    assert_eq!(out, "Before After");
}

#[test]
fn test_text_in_an_unlabelled_group_that_is_on_is_extracted() {
    let out = words(pdf(TEXT_IN_LAYER, "<< /Type /OCG >>", "<< /BaseState /ON >>"));
    assert_eq!(out, "Before Inside After");
}

/// A typeless membership dictionary over a group that is off: `/AnyOn` hides it.
/// Red before the typeless fix (it was read as a group and shown).
#[test]
fn test_text_under_a_typeless_membership_dictionary_follows_its_groups() {
    let props = "<< /OCGs [7 0 R] /P /AnyOn >>";
    // Group 7 is off in the configuration: hidden.
    let out = words(pdf(TEXT_IN_LAYER, props, "<< /OFF [7 0 R] >>"));
    assert_eq!(out, "Before After");
    // Group 7 is on: shown.
    let out = words(pdf(TEXT_IN_LAYER, props, "<< /BaseState /ON >>"));
    assert_eq!(out, "Before Inside After");
}

/// Red before: a typeless dictionary with `/VE` was a group named by nothing.
#[test]
fn test_text_under_a_typeless_expression_follows_it() {
    let props = "<< /VE [/Not 7 0 R] >>";
    let out = words(pdf(TEXT_IN_LAYER, props, "<< /BaseState /ON >>"));
    assert_eq!(out, "Before After", "group on, Not hides");
    let out = words(pdf(TEXT_IN_LAYER, props, "<< /OFF [7 0 R] >>"));
    assert_eq!(out, "Before Inside After", "group off, Not shows");
}

/// A typeless membership dictionary whose groups have no label at all.
#[test]
fn test_a_typeless_membership_dictionary_over_unlabelled_groups_follows_them() {
    let props = "<< /OCGs [8 0 R] /P /AllOn >>";
    let out = words(pdf(TEXT_IN_LAYER, props, "<< /OFF [8 0 R] >>"));
    assert_eq!(out, "Before After");
    let out = words(pdf(TEXT_IN_LAYER, props, "<< /BaseState /ON >>"));
    assert_eq!(out, "Before Inside After");
}

// ------------------------------------------------------------- render visibility

#[cfg(feature = "rendering")]
mod render {
    use super::*;
    use pdf_oxide::rendering::{render_page, RenderOptions};

    const RED: &str = "/OC /MC0 BDC 1 0 0 rg 0 0 200 200 re f EMC";

    fn centre_is_red(pdf: Vec<u8>) -> bool {
        let doc = PdfDocument::from_bytes(pdf).expect("fixture parses");
        let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).expect("renders");
        let i = (((img.height / 2) * img.width + img.width / 2) * 4) as usize;
        img.data[i] == 255 && img.data[i + 1] == 0 && img.data[i + 2] == 0
    }

    #[test]
    fn test_an_unlabelled_group_that_is_off_is_not_rendered() {
        assert!(!centre_is_red(pdf(RED, "<< /Type /OCG >>", "<< /OFF [6 0 R] >>")));
        assert!(centre_is_red(pdf(RED, "<< /Type /OCG >>", "<< /BaseState /ON >>")));
    }

    #[test]
    fn test_a_typeless_membership_dictionary_is_rendered_by_its_groups() {
        let props = "<< /OCGs [7 0 R] /P /AnyOn >>";
        assert!(!centre_is_red(pdf(RED, props, "<< /OFF [7 0 R] >>")));
        assert!(centre_is_red(pdf(RED, props, "<< /BaseState /ON >>")));
    }

    #[test]
    fn test_a_typeless_expression_is_rendered_by_its_value() {
        let props = "<< /VE [/Not 7 0 R] >>";
        assert!(!centre_is_red(pdf(RED, props, "<< /BaseState /ON >>")));
        assert!(centre_is_red(pdf(RED, props, "<< /OFF [7 0 R] >>")));
    }
}
