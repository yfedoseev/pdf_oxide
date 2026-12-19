//! A layer's name and the document information the editor writes are text
//! strings.
//!
//! Table 98 types an optional content group's `/Name` as a text string, and
//! Table 317 the document information entries: PDFDocEncoding or UTF-16BE
//! with a byte-order mark (§7.9.2.2). The layer builder and the editor wrote
//! the name's UTF-8 bytes, which a conforming reader decodes as
//! PDFDocEncoding: `Übersicht` reads as `Ã\u{9c}bersicht`. (This library's own
//! reader recognises the UTF-8 and hides it, so the bytes are what is tested.)

use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::object::{encode_pdf_text_string, Object};
use pdf_oxide::optional_content::decode_pdf_text_string;
use pdf_oxide::writer::{DocumentBuilder, LayerBuilder, PageSize};
use pdf_oxide::PdfDocument;

#[test]
fn test_a_non_ascii_layer_name_reads_back() {
    let mut layers = LayerBuilder::new();
    layers.add_layer("Übersicht");
    let mut builder = DocumentBuilder::new().layers(layers);
    builder
        .page(PageSize::Letter)
        .layer_begin("Übersicht")
        .at(72.0, 700.0)
        .text("Body")
        .layer_end()
        .done();
    let doc = PdfDocument::from_bytes(builder.build().unwrap()).unwrap();
    let catalog = doc.catalog().unwrap();
    let props = doc
        .resolve_object(catalog.as_dict().unwrap().get("OCProperties").unwrap())
        .unwrap();
    let ocgs = props
        .as_dict()
        .unwrap()
        .get("OCGs")
        .unwrap()
        .as_array()
        .unwrap()
        .clone();
    let ocg = doc.resolve_object(&ocgs[0]).unwrap();
    let Some(Object::String(name)) = ocg.as_dict().unwrap().get("Name").cloned() else {
        panic!("no /Name");
    };
    assert_eq!(name, encode_pdf_text_string("Übersicht"), "not a text string");
    assert_eq!(decode_pdf_text_string(&name), "Übersicht");
}

#[test]
fn test_a_non_ascii_title_set_in_the_editor_reads_back() {
    let mut editor = DocumentEditor::open("tests/fixtures/simple.pdf").unwrap();
    editor.set_title("Übersicht über 5€");
    let doc = PdfDocument::from_bytes(editor.save_to_bytes().unwrap()).unwrap();
    let info = doc
        .trailer()
        .as_dict()
        .unwrap()
        .get("Info")
        .unwrap()
        .clone();
    let info = doc.resolve_object(&info).unwrap();
    let Some(Object::String(title)) = info.as_dict().unwrap().get("Title").cloned() else {
        panic!("no /Title");
    };
    assert_eq!(title, encode_pdf_text_string("Übersicht über 5€"), "not a text string");
}
