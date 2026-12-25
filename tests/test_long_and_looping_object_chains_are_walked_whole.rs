//! A chain of references is as long as the file makes it (§7.3.10), and may
//! lead back to its start. What follows one finishes on a thread with a small
//! stack, and reads what lies at the chain's end.

mod common;

use common::build_pdf_from_objects;
use pdf_oxide::compliance::{validate_pdf_x, PdfXLevel, XErrorCode};
use pdf_oxide::editor::{DocumentEditor, SaveOptions};
use pdf_oxide::object::Object;
use pdf_oxide::PdfDocument;

/// Run `work` on a thread with a stack of 512 KiB.
fn on_a_small_stack<T: Send + 'static>(work: impl FnOnce() -> T + Send + 'static) -> T {
    std::thread::Builder::new()
        .stack_size(512 * 1024)
        .spawn(work)
        .expect("a thread")
        .join()
        .expect("the work finishes")
}

const CATALOG: &str = "<< /Type /Catalog /Pages 2 0 R >>";
const PAGES: &str = "<< /Type /Pages /Kids [3 0 R] /Count 1 >>";

/// A file of `objects`, numbered from 1.
fn file(objects: Vec<String>) -> Vec<u8> {
    let numbered = (1..).zip(objects);
    let objects: Vec<_> = numbered
        .map(|(id, body)| (id, 0, body.into_bytes()))
        .collect();
    build_pdf_from_objects(&objects)
}

#[test]
fn test_a_page_with_a_long_chain_of_references_is_merged_whole() {
    const LINKS: usize = 50_000;
    let mut objects = vec![
        CATALOG.to_string(),
        PAGES.to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /PieceInfo 4 0 R >>".to_string(),
    ];
    for link in 0..LINKS {
        objects.push(format!("<< /Next {} 0 R >>", 5 + link));
    }
    objects.push("<< /Last true >>".to_string());
    let source = file(objects);
    let target = common::one_page("");

    let links = on_a_small_stack(move || {
        let mut editor = DocumentEditor::from_bytes(target).unwrap();
        assert_eq!(editor.merge_from_bytes(&source).unwrap(), 1);
        let merged = PdfDocument::from_bytes(editor.save_to_bytes().unwrap()).unwrap();
        let page = merged.get_page(1).unwrap();
        let mut next = page.as_dict().unwrap()["PieceInfo"].clone();
        let mut links = 0;
        loop {
            let object = merged.resolve_object(&next).unwrap();
            let link = object.as_dict().expect("a link of the chain");
            if link.contains_key("Last") {
                return links;
            }
            next = link["Next"].clone();
            links += 1;
        }
    });
    assert_eq!(links, LINKS);
}

#[test]
fn test_a_field_that_is_its_own_kid_does_not_stop_a_page_from_being_flattened() {
    let source = file(vec![
        "<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [4 0 R 5 0 R] >> >>".into(),
        PAGES.into(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] >>".into(),
        "<< /T (loop) /FT /Tx /Kids [4 0 R] >>".into(),
        "<< /T (kept) /FT /Tx /Type /Annot /Subtype /Widget /Rect [0 0 9 9] >>".into(),
    ]);
    let fields = on_a_small_stack(move || {
        let mut editor = DocumentEditor::from_bytes(source).unwrap();
        editor.flatten_forms_on_page(0).unwrap();
        let saved = PdfDocument::from_bytes(editor.save_to_bytes().unwrap()).unwrap();
        let catalog = saved.catalog().unwrap();
        let form = saved
            .resolve_object(&catalog.as_dict().unwrap()["AcroForm"])
            .unwrap();
        let fields = saved
            .resolve_object(&form.as_dict().unwrap()["Fields"])
            .unwrap();
        fields.as_array().unwrap().len()
    });
    assert_eq!(fields, 1, "only the field whose page is not known stays");
}

/// A PDF/X candidate of one page with `resources`, and `more` objects from 5.
fn press_page(resources: &str, more: Vec<String>) -> Vec<u8> {
    let mut objects = vec![
        CATALOG.to_string(),
        PAGES.to_string(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /TrimBox [0 0 200 200] \
             /Contents 4 0 R /Resources << {resources} >> >>"
        ),
        "<< /Length 0 >>\nstream\n\nendstream".to_string(),
    ];
    objects.extend(more);
    file(objects)
}

#[test]
fn test_transparency_at_the_end_of_a_long_chain_of_forms_is_found() {
    const FORMS: usize = 5_000;
    let form = |extra: String| {
        format!(
            "<< /Type /XObject /Subtype /Form /BBox [0 0 9 9] {extra} /Length 0 >>\n\
             stream\n\nendstream"
        )
    };
    let mut forms: Vec<String> = (0..FORMS)
        .map(|n| form(format!("/Resources << /XObject << /F {} 0 R >> >>", 6 + n)))
        .collect();
    forms.push(form("/Group << /S /Transparency >>".into()));
    let source = press_page("/XObject << /F 5 0 R >>", forms);

    let found = on_a_small_stack(move || {
        let doc = PdfDocument::from_bytes(source).unwrap();
        let result = validate_pdf_x(&doc, PdfXLevel::X1a2001).unwrap();
        result
            .errors
            .iter()
            .filter(|e| e.code == XErrorCode::TransparencyNotAllowed)
            .count()
    });
    assert_eq!(found, 1);
}

#[test]
fn test_a_colour_space_that_names_itself_does_not_stop_a_validation() {
    let source = press_page("/ColorSpace << /C 5 0 R >>", vec!["5 0 R".into()]);
    on_a_small_stack(move || {
        let doc = PdfDocument::from_bytes(source).unwrap();
        validate_pdf_x(&doc, PdfXLevel::X1a2001).map(drop).unwrap();
    });
}

fn linearized(source: Vec<u8>) -> pdf_oxide::Result<Vec<u8>> {
    let options = SaveOptions {
        linearize: true,
        ..SaveOptions::default()
    };
    DocumentEditor::from_bytes(source)?.save_to_bytes_with_options(options)
}

#[test]
fn test_a_catalog_inside_its_own_page_tree_is_refused_by_a_linearized_save() {
    for catalog in [
        "<< /Type /Catalog /Pages 1 0 R >>",
        "<< /Type /Catalog /Pages 1 0 R /Kids [1 0 R 3 0 R] /Count 1 >>",
    ] {
        let source = file(vec![
            catalog.into(),
            PAGES.into(),
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] >>".into(),
        ]);
        assert!(linearized(source).is_err(), "{catalog}");
    }
}

#[test]
fn test_new_objects_get_numbers_when_the_trailer_size_is_at_its_limit() {
    let mut source = file(vec![
        CATALOG.into(),
        PAGES.into(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] >>".into(),
    ]);
    // Behind the table, whose offsets stay as they are.
    let size = source.windows(7).position(|w| w == b"/Size 4").unwrap();
    source.splice(size..size + 7, *b"/Size 4294967295");
    let mut editor = DocumentEditor::from_bytes(source).unwrap();
    editor.merge_from_bytes(&common::one_page("")).unwrap();
    let saved = PdfDocument::from_bytes(editor.save_to_bytes().unwrap()).unwrap();
    assert_eq!(saved.page_count().unwrap(), 2);
    assert!(matches!(saved.get_page(1).unwrap(), Object::Dictionary(_)));
}
