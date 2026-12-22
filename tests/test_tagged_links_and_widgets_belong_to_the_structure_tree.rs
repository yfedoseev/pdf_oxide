//! A tagged document's links and form widgets are in its structure tree.
//!
//! ISO 32000-1:2008 §14.7.4.4: an annotation is held by an object reference
//! (`OBJR`) in a structure element, and its `/StructParent` is the key of the
//! parent-tree entry that leads back to that element. ISO 14289-1 §7.18.4 and
//! §7.18.5 make a widget's element a `Form` and a link's a `Link`. The tagged
//! writer emitted only marked-content ids, so a link or a widget had no
//! element and no key, and the PDF/UA check did not look.

mod common;

use pdf_oxide::compliance::{PdfUaLevel, PdfUaValidator, UaErrorCode};
use pdf_oxide::object::{Object, ObjectRef};
use pdf_oxide::writer::DocumentBuilder;
use pdf_oxide::PdfDocument;

fn tagged_document() -> Vec<u8> {
    let mut builder = DocumentBuilder::new().tagged_pdf_ua1().language("en");
    builder
        .letter_page()
        .at(72.0, 720.0)
        .text("Visit the site")
        .link_url("https://example.com")
        .text_field("name", 72.0, 600.0, 150.0, 20.0, None)
        .done();
    builder.build().expect("build")
}

/// The value a number tree's `/Nums` array holds for `key`.
fn parent_tree_entry(doc: &PdfDocument, key: i64) -> Option<Object> {
    let catalog = doc.catalog().ok()?;
    let root = doc
        .resolve_object(catalog.as_dict()?.get("StructTreeRoot")?)
        .ok()?;
    let tree = doc
        .resolve_object(root.as_dict()?.get("ParentTree")?)
        .ok()?;
    let nums = tree.as_dict()?.get("Nums")?.as_array()?.clone();
    nums.chunks(2)
        .find(|pair| pair[0].as_integer() == Some(key))
        .map(|pair| pair[1].clone())
}

fn annotation(
    doc: &PdfDocument,
    subtype: &str,
) -> (ObjectRef, std::collections::HashMap<String, Object>) {
    let page = doc.get_page(0).expect("page");
    let annots = page
        .as_dict()
        .and_then(|p| p.get("Annots"))
        .and_then(|a| doc.resolve_object(a).ok())
        .and_then(|a| a.as_array().cloned())
        .expect("/Annots");
    annots
        .iter()
        .find_map(|entry| {
            let r = entry.as_reference()?;
            let object = doc.load_object(r).ok()?;
            let dict = object.as_dict()?;
            (dict.get("Subtype").and_then(Object::as_name) == Some(subtype))
                .then(|| (r, dict.clone()))
        })
        .unwrap_or_else(|| panic!("no {subtype} annotation"))
}

fn assert_held_by(doc: &PdfDocument, subtype: &str, role: &str) {
    let (annot_ref, dict) = annotation(doc, subtype);
    let key = dict
        .get("StructParent")
        .and_then(Object::as_integer)
        .unwrap_or_else(|| panic!("the {subtype} has no /StructParent"));
    let entry = parent_tree_entry(doc, key).expect("the parent tree maps the key");
    let element = doc
        .load_object(entry.as_reference().expect("an element reference"))
        .expect("element");
    let element = element.as_dict().expect("element dict");
    assert_eq!(element.get("S").and_then(Object::as_name), Some(role));
    let held = element
        .get("K")
        .and_then(|k| doc.resolve_object(k).ok())
        .expect("/K");
    let held = held.as_dict().expect("an OBJR dictionary");
    assert_eq!(held.get("Type").and_then(Object::as_name), Some("OBJR"));
    assert_eq!(held.get("Obj").and_then(Object::as_reference), Some(annot_ref));
}

#[test]
fn test_a_link_is_held_by_a_link_element_and_a_widget_by_a_form_element() {
    let doc = PdfDocument::from_bytes(tagged_document()).expect("parse");
    assert_held_by(&doc, "Link", "Link");
    assert_held_by(&doc, "Widget", "Form");
}

#[test]
fn test_annotation_keys_do_not_collide_with_the_page_key() {
    let doc = PdfDocument::from_bytes(tagged_document()).expect("parse");
    let page = doc.get_page(0).expect("page");
    let page_key = page
        .as_dict()
        .and_then(|p| p.get("StructParents"))
        .and_then(Object::as_integer)
        .expect("/StructParents");
    let link_key = annotation(&doc, "Link")
        .1
        .get("StructParent")
        .and_then(Object::as_integer)
        .expect("link key");
    let widget_key = annotation(&doc, "Widget")
        .1
        .get("StructParent")
        .and_then(Object::as_integer)
        .expect("widget key");
    assert_ne!(page_key, link_key);
    assert_ne!(page_key, widget_key);
    assert_ne!(link_key, widget_key);
}

#[test]
fn test_the_accessibility_check_passes_the_tagged_link_and_widget() {
    let doc = PdfDocument::from_bytes(tagged_document()).expect("parse");
    let result = PdfUaValidator::new()
        .validate(&doc, PdfUaLevel::Ua1)
        .expect("validate");
    let flagged: Vec<_> = result
        .errors
        .iter()
        .filter(|e| {
            matches!(e.code, UaErrorCode::AnnotationNotTagged | UaErrorCode::WidgetMissingRole)
        })
        .collect();
    assert!(flagged.is_empty(), "{flagged:?}");
}

/// A tagged file with an empty parent tree and the given annotation.
fn untagged_annotation(annot: &str) -> Vec<u8> {
    annotation_with_tree(annot, "<< /Nums [] >>")
}

/// A tagged file whose parent tree is object 6, as given.
fn annotation_with_tree(annot: &str, tree: &str) -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R /MarkInfo << /Marked true >> /Lang (en) \
         /StructTreeRoot 5 0 R >>"
            .to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Annots [4 0 R] >>".to_string(),
        format!("<< /Type /Annot {annot} /Rect [10 10 100 30] /Contents (described) >>"),
        "<< /Type /StructTreeRoot /ParentTree 6 0 R >>".to_string(),
        tree.to_string(),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    pdf.extend_from_slice(
        format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1).as_bytes(),
    );
    for off in offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            objects.len() + 1
        )
        .as_bytes(),
    );
    pdf
}

fn codes_of(annot: &str) -> Vec<UaErrorCode> {
    let doc = PdfDocument::from_bytes(untagged_annotation(annot)).expect("parse");
    PdfUaValidator::new()
        .validate(&doc, PdfUaLevel::Ua1)
        .expect("validate")
        .errors
        .iter()
        .map(|e| e.code)
        .collect()
}

#[test]
fn test_a_link_that_is_not_in_the_structure_tree_is_flagged() {
    let codes = codes_of("/Subtype /Link /A << /S /URI /URI (https://example.com) >>");
    assert!(codes.contains(&UaErrorCode::AnnotationNotTagged), "{codes:?}");
}

#[test]
fn test_a_widget_that_is_not_in_the_structure_tree_is_flagged() {
    let codes = codes_of("/Subtype /Widget /FT /Tx /T (name) /TU (Name)");
    assert!(codes.contains(&UaErrorCode::WidgetMissingRole), "{codes:?}");
}

#[test]
fn test_a_parent_tree_that_lists_itself_as_a_kid_is_walked_in_bounded_time() {
    let pdf = annotation_with_tree(
        "/Subtype /Link /StructParent 3 /A << /S /URI /URI (https://example.com) >>",
        "<< /Kids [6 0 R 6 0 R] >>",
    );
    let doc = PdfDocument::from_bytes(pdf).expect("parse");
    let started = common::cost::thread_cpu();
    let codes: Vec<UaErrorCode> = PdfUaValidator::new()
        .validate(&doc, PdfUaLevel::Ua1)
        .expect("validate")
        .errors
        .iter()
        .map(|e| e.code)
        .collect();
    assert!(
        common::cost::thread_cpu().saturating_sub(started).as_secs() < 20,
        "took {:?}",
        common::cost::thread_cpu().saturating_sub(started)
    );
    assert!(codes.contains(&UaErrorCode::AnnotationNotTagged), "{codes:?}");
}
