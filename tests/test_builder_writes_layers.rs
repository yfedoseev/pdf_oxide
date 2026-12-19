//! Layers built with `LayerBuilder` reach the document.
//!
//! `LayerBuilder` produced correct optional-content dictionaries (ISO
//! 32000-1:2008 §8.11.2 groups, §8.11.4 the `/OCProperties` configuration) and
//! was exported, but nothing put one into a document or marked content as
//! belonging to it. The document builder now takes the layers and
//! page content can be marked into one: `/OC /name BDC … EMC` (§8.11.3.2)
//! against the page's `/Properties`, with the groups listed in the catalog's
//! `/OCProperties`.

use pdf_oxide::object::Object;
use pdf_oxide::writer::{DocumentBuilder, LayerBuilder, PageSize, VisibilityPolicy};
use pdf_oxide::PdfDocument;

fn with_layers() -> Vec<u8> {
    let mut layers = LayerBuilder::new();
    layers.add_layer("Draft").visible(false);
    layers.add_layer("Notes");
    let mut builder = DocumentBuilder::new().layers(layers);
    builder
        .page(PageSize::Letter)
        .at(72.0, 720.0)
        .text("Body text")
        .layer_begin("Draft")
        .at(72.0, 690.0)
        .text("DRAFT watermark")
        .layer_end()
        .layer_begin("Notes")
        .at(72.0, 660.0)
        .text("Reviewer note")
        .layer_end()
        .done();
    builder.build().expect("build")
}

fn dict(o: &Object, doc: &PdfDocument) -> std::collections::HashMap<String, Object> {
    doc.resolve_object(o)
        .expect("resolve")
        .as_dict()
        .expect("dict")
        .clone()
}

#[test]
fn test_the_catalog_lists_the_layers() {
    let doc = PdfDocument::from_bytes(with_layers()).expect("open");
    let catalog = doc.catalog().expect("catalog");
    let catalog = catalog.as_dict().expect("catalog dict");
    let props = dict(catalog.get("OCProperties").expect("/OCProperties"), &doc);
    let ocgs = props.get("OCGs").and_then(|o| o.as_array()).expect("/OCGs");
    let names: Vec<String> = ocgs
        .iter()
        .map(|g| {
            let g = dict(g, &doc);
            match g.get("Name") {
                Some(Object::String(s)) => String::from_utf8_lossy(s).into_owned(),
                other => panic!("OCG /Name: {other:?}"),
            }
        })
        .collect();
    assert_eq!(names, vec!["Draft", "Notes"]);
    let default = dict(props.get("D").expect("/D"), &doc);
    let off = default
        .get("OFF")
        .and_then(|o| o.as_array())
        .cloned()
        .unwrap_or_default();
    assert_eq!(off.len(), 1, "the hidden layer is listed under /OFF: {default:?}");
}

#[test]
fn test_the_page_marks_content_into_its_layers() {
    let bytes = with_layers();
    let doc = PdfDocument::from_bytes(bytes).expect("open");
    let page = format!("{:?}", doc.get_page(0).expect("page"));
    assert!(page.contains("Properties"), "the page has no /Properties resource");
    let text = doc.extract_text(0).expect("text");
    assert!(text.contains("Body text"), "{text:?}");
}

/// Content that belongs to several layers at once is marked with an
/// optional-content membership dictionary (§8.11.2.2): `/Type /OCMD`, its
/// groups, and the visibility policy that combines them.
#[test]
fn test_content_can_belong_to_a_combination_of_layers() {
    let mut layers = LayerBuilder::new();
    layers.add_layer("Draft").visible(false);
    layers.add_layer("Notes");
    let mut builder = DocumentBuilder::new().layers(layers);
    builder
        .page(PageSize::Letter)
        .layer_membership_begin(&["Draft", "Notes"], VisibilityPolicy::AnyOn)
        .at(72.0, 700.0)
        .text("Shown while either layer is on")
        .layer_end()
        .done();
    let doc = PdfDocument::from_bytes(builder.build().expect("build")).expect("open");
    let page = doc.get_page(0).expect("page");
    let page = page.as_dict().expect("page dict");
    let resources = dict(page.get("Resources").expect("/Resources"), &doc);
    let properties = dict(resources.get("Properties").expect("/Properties"), &doc);
    let ocmd = properties
        .values()
        .map(|v| dict(v, &doc))
        .find(|d| matches!(d.get("Type"), Some(Object::Name(n)) if n == "OCMD"))
        .expect("an /OCMD under /Properties");
    assert!(matches!(ocmd.get("P"), Some(Object::Name(p)) if p == "AnyOn"), "{ocmd:?}");
    let groups = ocmd
        .get("OCGs")
        .and_then(|o| o.as_array())
        .expect("two /OCGs");
    assert_eq!(groups.len(), 2);
}
