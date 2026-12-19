//! Entries the reader exposes that the builders now write, each read back
//! through the reader: an outline item's structure element, a file associated
//! with an object, and the appearance of a 3D or RichMedia annotation.

mod common;

use common::build_pdf_from_objects;
use pdf_oxide::associated_files::AfOwner;
use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::geometry::Rect;
use pdf_oxide::object::{Object, ObjectRef};
use pdf_oxide::writer::{
    AFRelationship, EmbeddedFile, OutlineBuilder, OutlineItem, PdfWriter, RichMediaAnnotation,
    ThreeDAnnotation, ThreeDFormat, ThreeDStream,
};
use pdf_oxide::PdfDocument;

const PNG_1X1: [u8; 67] = [
    0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44, 0x52,
    0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x00, 0x00, 0x00, 0x00, 0x3a, 0x7e, 0x9b,
    0x55, 0x00, 0x00, 0x00, 0x0a, 0x49, 0x44, 0x41, 0x54, 0x78, 0x9c, 0x63, 0x68, 0x00, 0x00, 0x00,
    0x82, 0x00, 0x81, 0x77, 0xcd, 0x72, 0xb6, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4e, 0x44, 0xae,
    0x42, 0x60, 0x82,
];

/// A tagged page with one structure element (object 8) and a form XObject
/// (object 9) the page paints.
fn tagged_pdf() -> Vec<u8> {
    build_pdf_from_objects(&[
        (
            1,
            0,
            b"<< /Type /Catalog /Pages 2 0 R /StructTreeRoot 7 0 R /MarkInfo << /Marked true >> >>"
                .to_vec(),
        ),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
              /Resources << /XObject << /Fm1 9 0 R >> >> /StructParents 0 >>"
                .to_vec(),
        ),
        (4, 0, b"<< /Length 7 >>\nstream\n/Fm1 Do\nendstream".to_vec()),
        (7, 0, b"<< /Type /StructTreeRoot /K [8 0 R] >>".to_vec()),
        (8, 0, b"<< /Type /StructElem /S /H1 /P 7 0 R /Pg 3 0 R /K 0 >>".to_vec()),
        (
            9,
            0,
            b"<< /Type /XObject /Subtype /Form /BBox [0 0 10 10] /Length 0 >>\nstream\n\nendstream"
                .to_vec(),
        ),
    ])
}

#[test]
fn test_an_outline_item_names_its_structure_element() {
    let mut editor = DocumentEditor::from_bytes(tagged_pdf()).expect("open");
    let mut outline = OutlineBuilder::new();
    outline.add_item(OutlineItem::new("Chapter", 0).with_structure_element(ObjectRef::new(8, 0)));
    outline.item("Plain", 0);
    editor.set_outline(outline);
    let saved = editor.save_to_bytes().expect("save");

    let doc = PdfDocument::from_bytes(saved).expect("reopen");
    let items = doc.get_outline().expect("outline").expect("there is one");
    assert_eq!(items.len(), 2);
    let element = items[0].structure_element.expect("/SE is read back");
    // The reference names the heading element, wherever the save numbered it.
    let object = doc.load_object(element).expect("the element resolves");
    let dict = object.as_dict().expect("a dictionary");
    assert_eq!(dict.get("S").and_then(Object::as_name), Some("H1"));
    assert!(items[1].structure_element.is_none());
}

#[test]
fn test_an_outline_item_naming_something_else_than_a_structure_element_fails_the_save() {
    let mut editor = DocumentEditor::from_bytes(tagged_pdf()).expect("open");
    let mut outline = OutlineBuilder::new();
    // Object 3 is the page.
    outline.add_item(OutlineItem::new("Bad", 0).with_structure_element(ObjectRef::new(3, 0)));
    editor.set_outline(outline);
    let err = editor
        .save_to_bytes()
        .expect_err("a page is not a structure element");
    assert!(err.to_string().contains("structure element"), "{err}");
}

#[test]
fn test_a_new_document_refuses_an_outline_item_that_names_a_structure_element() {
    let mut writer = PdfWriter::new();
    writer.add_page(612.0, 792.0);
    let mut outline = OutlineBuilder::new();
    outline.add_item(OutlineItem::new("X", 0).with_structure_element(ObjectRef::new(99, 0)));
    writer.set_outline(outline);
    let err = writer.finish().expect_err("no structure element to name");
    assert!(err.to_string().contains("set_outline"), "{err}");
}

#[test]
fn test_a_file_associated_with_an_object_is_listed_in_that_objects_af() {
    let mut editor = DocumentEditor::from_bytes(tagged_pdf()).expect("open");
    let file = EmbeddedFile::new("figure.csv", b"a,b\n1,2\n".to_vec())
        .with_af_relationship(AFRelationship::Data);
    editor
        .associate_file_with_object(ObjectRef::new(9, 0), file)
        .expect("a form XObject can carry /AF");
    let second = EmbeddedFile::new("alt.txt", b"alt".to_vec())
        .with_af_relationship(AFRelationship::Alternative);
    editor
        .associate_file_with_object(ObjectRef::new(9, 0), second)
        .expect("a second file");
    let saved = editor.save_to_bytes().expect("save");

    let doc = PdfDocument::from_bytes(saved).expect("reopen");
    let files = doc
        .associated_files(AfOwner::Object(ObjectRef::new(9, 0)))
        .expect("read back");
    assert_eq!(files.len(), 2);
    assert_eq!(files[0].name, "figure.csv");
    assert_eq!(files[0].relationship, "Data");
    assert_eq!(files[0].data, b"a,b\n1,2\n");
    assert_eq!(files[1].name, "alt.txt");
    assert!(doc.associated_files(AfOwner::Document).unwrap().is_empty());
    assert!(doc.associated_files(AfOwner::Page(0)).unwrap().is_empty());
}

#[test]
fn test_a_file_cannot_be_associated_with_a_page_object_or_a_missing_object() {
    let mut editor = DocumentEditor::from_bytes(tagged_pdf()).expect("open");
    let file = || EmbeddedFile::new("x.txt", b"x".to_vec());
    assert!(editor
        .associate_file_with_object(ObjectRef::new(3, 0), file())
        .is_err());
    assert!(editor
        .associate_file_with_object(ObjectRef::new(500, 0), file())
        .is_err());
}

/// The bytes of annotation `index` of page 0's normal appearance, and the
/// appearance's dictionary.
fn appearance(
    doc: &PdfDocument,
    index: usize,
) -> (std::collections::HashMap<String, Object>, Vec<u8>) {
    let page = doc.get_page(0).expect("page");
    let annots = doc
        .resolve_object(
            page.as_dict()
                .and_then(|d| d.get("Annots"))
                .expect("/Annots"),
        )
        .expect("annots");
    let annot = doc
        .resolve_object(&annots.as_array().expect("array")[index])
        .expect("annotation");
    let ap = doc
        .resolve_object(
            annot
                .as_dict()
                .and_then(|d| d.get("AP"))
                .expect("the annotation has /AP"),
        )
        .expect("ap");
    let n = ap
        .as_dict()
        .and_then(|d| d.get("N"))
        .expect("/AP /N")
        .clone();
    let form = doc.resolve_object(&n).expect("form");
    let dict = match &form {
        Object::Stream { dict, .. } => dict.clone(),
        other => panic!("/N is not a stream: {other:?}"),
    };
    (dict, form.decode_stream_data().expect("decodes"))
}

fn media_pdf(poster: bool) -> Vec<u8> {
    let mut writer = PdfWriter::new();
    {
        let mut page = writer.add_page(612.0, 792.0);
        let mut three_d = ThreeDAnnotation::new(
            Rect::new(72.0, 600.0, 200.0, 100.0),
            ThreeDStream::new(vec![5u8; 8], ThreeDFormat::U3D),
        );
        let mut rich = RichMediaAnnotation::video(
            Rect::new(72.0, 400.0, 200.0, 100.0),
            "clip.mp4",
            vec![7u8; 8],
        );
        if poster {
            three_d = three_d.with_poster(PNG_1X1.to_vec()).expect("a PNG");
            rich = rich.with_poster(PNG_1X1.to_vec()).expect("a PNG");
        }
        page.add_annotation(three_d);
        page.add_annotation(rich);
    }
    writer.finish().expect("the writer finishes")
}

#[test]
fn test_3d_and_richmedia_annotations_without_a_poster_get_an_empty_bordered_appearance() {
    let doc = PdfDocument::from_bytes(media_pdf(false)).expect("open");
    for index in 0..2 {
        let (dict, content) = appearance(&doc, index);
        assert_eq!(dict.get("Subtype").and_then(Object::as_name), Some("Form"));
        let bbox = dict.get("BBox").and_then(Object::as_array).expect("BBox");
        assert_eq!(bbox.len(), 4);
        let text = String::from_utf8_lossy(&content);
        assert!(text.contains(" re") && text.contains(" S"), "a border is stroked: {text}");
        assert!(!text.contains("Do"), "and no picture is drawn: {text}");
    }
}

#[test]
fn test_3d_and_richmedia_annotations_with_a_poster_show_it_as_their_appearance() {
    let doc = PdfDocument::from_bytes(media_pdf(true)).expect("open");
    for index in 0..2 {
        let (dict, content) = appearance(&doc, index);
        let text = String::from_utf8_lossy(&content);
        assert!(text.contains("/Poster Do"), "the poster is painted: {text}");
        let resources = doc
            .resolve_object(dict.get("Resources").expect("Resources"))
            .expect("resources");
        let xobjects = resources
            .as_dict()
            .and_then(|r| r.get("XObject"))
            .and_then(Object::as_dict)
            .expect("XObject");
        let image = doc
            .resolve_object(xobjects.get("Poster").expect("Poster"))
            .expect("image");
        let image_dict = match &image {
            Object::Stream { dict, .. } => dict,
            other => panic!("{other:?}"),
        };
        assert_eq!(image_dict.get("Subtype").and_then(Object::as_name), Some("Image"));
    }
}

#[test]
fn test_a_poster_that_is_not_an_image_is_refused() {
    let three_d = ThreeDAnnotation::new(
        Rect::new(0.0, 0.0, 10.0, 10.0),
        ThreeDStream::new(vec![1u8], ThreeDFormat::U3D),
    );
    assert!(three_d.with_poster(b"not an image".to_vec()).is_err());
    let rich = RichMediaAnnotation::video(Rect::new(0.0, 0.0, 10.0, 10.0), "a.mp4", vec![1u8]);
    assert!(rich.with_poster(b"not an image".to_vec()).is_err());
}
