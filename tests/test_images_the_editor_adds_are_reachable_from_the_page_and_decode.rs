//! An image the editor puts on a page is something a reader can paint: the
//! page's resources name it, and its samples decode to what was given.
//!
//! ISO 32000-1:2008 §7.8.3 (a name used by `Do` is looked up in the page's
//! `/XObject` resources) and §7.4.1 (a stream's `/Filter` names how its data
//! is encoded). The page here has inline resources, as the writer produces.

use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::elements::{
    ColorSpace, ContentElement, ImageContent, ImageFormat, StructureElement,
};
use pdf_oxide::geometry::Rect;
use pdf_oxide::object::{Object, ObjectRef};
use pdf_oxide::writer::PdfWriter;
use pdf_oxide::PdfDocument;

const SAMPLES: [u8; 4] = [10, 20, 30, 40];

fn saved() -> Vec<u8> {
    let mut plain = PdfWriter::new();
    plain
        .add_page(200.0, 200.0)
        .add_text("x", 100.0, 100.0, "Helvetica", 12.0);
    let mut editor = DocumentEditor::from_bytes(plain.finish().expect("finish")).expect("open");
    let mut image = ImageContent::new(
        Rect::new(10.0, 10.0, 40.0, 40.0),
        ImageFormat::Raw,
        SAMPLES.to_vec(),
        2,
        2,
    );
    image.color_space = ColorSpace::Gray;
    editor
        .set_page_content(
            0,
            StructureElement {
                structure_type: "Document".to_string(),
                bbox: Rect::new(0.0, 0.0, 200.0, 200.0),
                children: vec![ContentElement::Image(image)],
                reading_order: None,
                alt_text: None,
                language: None,
            },
        )
        .expect("set content");
    editor.save_to_bytes().expect("save")
}

fn dict_of(doc: &PdfDocument, object: &Object) -> std::collections::HashMap<String, Object> {
    match object {
        Object::Reference(r) => doc
            .load_object(*r)
            .expect("load")
            .as_dict()
            .unwrap()
            .clone(),
        other => other.as_dict().expect("a dictionary").clone(),
    }
}

#[test]
fn test_an_added_image_is_named_by_the_pages_resources_and_its_samples_decode() {
    let doc = PdfDocument::from_bytes(saved()).expect("reload");
    let root = dict_of(&doc, &doc.trailer().as_dict().unwrap()["Root"]);
    let pages = dict_of(&doc, &root["Pages"]);
    let Object::Array(kids) = &pages["Kids"] else {
        panic!("/Kids")
    };
    let page = dict_of(&doc, &kids[0]);
    let resources = dict_of(&doc, &page["Resources"]);
    let xobjects = dict_of(
        &doc,
        resources
            .get("XObject")
            .expect("the page's resources name the image"),
    );
    assert_eq!(xobjects.len(), 1);
    let Object::Reference(image_ref): &Object = xobjects.values().next().unwrap() else {
        panic!("an indirect image")
    };
    let image = doc.load_object(*image_ref as ObjectRef).expect("image");
    let data = image
        .decode_stream_data()
        .expect("the stream decodes as its dictionary says");
    assert_eq!(data, SAMPLES);
}
