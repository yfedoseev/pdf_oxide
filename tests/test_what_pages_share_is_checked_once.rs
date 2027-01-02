//! Pages may share one dictionary of resources, or one list of it, and action owners one
//! list of actions. The checks and the removal of scripts go through what is shared once.

mod common;

use common::raw_pdf::{raw_pdf, stream_body, HELVETICA};
use pdf_oxide::compliance::{validate_pdf_a, validate_pdf_x, PdfALevel, PdfXLevel};
use pdf_oxide::document::PdfDocument;
use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::object::Object;
use pdf_oxide::redaction::RedactionOptions;

/// `pages` pages that name their resources as `named` says for each: one dictionary, or
/// dictionaries that name one list of fonts, or a list each.
fn pages_with(pages: usize, named: fn(usize) -> String) -> PdfDocument {
    let first = 6;
    let kids: String = (0..pages).map(|n| format!("{} 0 R ", first + n)).collect();
    let mut bodies = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        format!("<< /Type /Pages /Kids [{kids}] /Count {pages} >>").into_bytes(),
        HELVETICA.as_bytes().to_vec(),
        b"<< /F1 3 0 R >>".to_vec(),
        b"<< /Font 4 0 R >>".to_vec(),
    ];
    bodies.extend((0..pages).map(|n| {
        let resources = named(n);
        format!("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Resources {resources} >>")
            .into_bytes()
    }));
    PdfDocument::from_bytes(raw_pdf(&bodies, 0)).expect("opens")
}

/// What the checks find about fonts.
fn font_findings(doc: &PdfDocument) -> [Vec<String>; 2] {
    let about_fonts = |messages: Vec<String>| {
        let of_fonts = messages.into_iter().filter(|m| m.contains("Helvetica"));
        of_fonts.collect::<Vec<_>>()
    };
    let archive = validate_pdf_a(doc, PdfALevel::A2b).expect("checks").errors;
    let press = validate_pdf_x(doc, PdfXLevel::X1a2001)
        .expect("checks")
        .errors;
    [
        about_fonts(archive.into_iter().map(|e| e.message).collect()),
        about_fonts(press.into_iter().map(|e| e.message).collect()),
    ]
}

/// The fault of a shared font is found, and found once, however the pages share it.
#[test]
fn test_a_font_list_that_pages_share_is_checked_once() {
    let alone = font_findings(&pages_with(1, |_| "5 0 R".to_string()));
    assert_eq!(alone.each_ref().map(Vec::len), [1, 2], "{alone:?}");
    assert_eq!(font_findings(&pages_with(40, |_| "5 0 R".to_string())), alone);
    assert_eq!(font_findings(&pages_with(40, |_| "<< /Font 4 0 R >>".to_string())), alone);
}

/// One object may be the list of two categories: each is checked for its own, as where the
/// page names two lists.
#[test]
fn test_a_list_of_two_categories_is_checked_for_each() {
    let findings = |patterns: &str| {
        let pdf = raw_pdf(
            &[
                b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
                b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
                format!(
                    "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] \
                     /Resources << /Shading 4 0 R /Pattern {patterns} >> >>"
                )
                .into_bytes(),
                b"<< /S 6 0 R /P 7 0 R >>".to_vec(),
                b"<< /S 6 0 R /P 7 0 R >>".to_vec(),
                b"<< /ShadingType 2 /ColorSpace /DeviceRGB /Coords [0 0 9 9] /Function 8 0 R >>"
                    .to_vec(),
                b"<< /PatternType 2 /Shading << /ShadingType 2 /ColorSpace /DeviceRGB \
                  /Coords [0 0 9 9] /Function 8 0 R >> >>"
                    .to_vec(),
                b"<< /FunctionType 2 /Domain [0 1] /N 1 /C0 [0 0 0] /C1 [1 1 1] >>".to_vec(),
            ],
            0,
        );
        let doc = PdfDocument::from_bytes(pdf).expect("opens");
        let found = validate_pdf_x(&doc, PdfXLevel::X1a2001).expect("checks");
        let archive = validate_pdf_a(&doc, PdfALevel::A2b).expect("checks").errors;
        let press = found.errors.into_iter().map(|e| e.message);
        let archive = archive.into_iter().map(|e| e.message);
        press.chain(archive).collect::<Vec<String>>()
    };
    let apart = findings("5 0 R");
    assert_eq!(
        apart,
        [
            "OutputIntents array is required for PDF/X",
            "Info dictionary not found; it identifies a PDF/X-1a or PDF/X-3 file",
            "Either TrimBox or ArtBox is required for PDF/X",
            "RGB colour (shading S, page 1) not allowed in PDF/X-1a",
            "RGB colour (shading P, page 1) not allowed in PDF/X-1a",
            "Document is missing XMP metadata stream",
            "page 1 uses a device colour space (shading S) without /OutputIntents",
        ]
    );
    assert_eq!(findings("4 0 R"), apart);
}

/// Two form fields with one list of actions, an object of its own, lose the script in it,
/// and keep what else it lists.
#[test]
fn test_a_shared_list_of_actions_loses_its_script_once() {
    let pdf = |actions: &str| {
        raw_pdf(
            &[
                b"<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [4 0 R 5 0 R] >> >>".to_vec(),
                b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
                b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] >>".to_vec(),
                b"<< /FT /Tx /T (one) /AA 6 0 R >>".to_vec(),
                b"<< /FT /Tx /T (two) /AA 6 0 R >>".to_vec(),
                actions.as_bytes().to_vec(),
            ],
            0,
        )
    };
    // The actions of each field once scripts are removed from the file.
    let left = |actions: &str| {
        let mut editor = DocumentEditor::from_bytes(pdf(actions)).expect("opens");
        let report = editor.sanitize_document(RedactionOptions::default());
        let removed = report.expect("removes").annotations_removed;
        let saved = PdfDocument::from_bytes(editor.save_to_bytes().expect("saves"));
        let saved = saved.expect("opens");
        let entry = |of: &Object, key: &str| {
            let entry = of.as_dict()?.get(key)?;
            Some(saved.resolve_object(entry).expect("resolves"))
        };
        let form = entry(&saved.catalog().expect("reads"), "AcroForm").expect("a form");
        let fields = entry(&form, "Fields").expect("fields");
        let lists = fields.as_array().expect("an array").iter().map(|field| {
            let field = saved.resolve_object(field).expect("resolves");
            let list = entry(&field, "AA")?;
            let mut names: Vec<String> = list.as_dict()?.keys().cloned().collect();
            names.sort();
            Some(names)
        });
        (removed, lists.collect::<Vec<_>>())
    };
    let script = "<< /S /JavaScript /JS (beep) >>";
    let link = "<< /S /URI /URI (http://e.com) >>";
    let kept = Some(vec!["K".to_string()]);
    assert_eq!(left(&format!("<< /K {link} /V {script} >>")), (1, vec![kept.clone(), kept]));
    assert_eq!(left(&format!("<< /K {script} /V {script} >>")), (2, vec![None, None]));
}

/// A form that leaves states open, painted again and again, leaves none to what follows.
#[test]
fn test_a_form_with_open_states_leaves_the_page_as_it_was() {
    let form = stream_body(
        "/Type /XObject /Subtype /Form /BBox [0 0 200 200]",
        format!("{} 9 w 0 0 m 5 5 l S", "q ".repeat(50)).as_bytes(),
    );
    let content = format!("2 w {} 10 10 m 90 90 l S", "1 0 0 1 2 0 cm /F Do ".repeat(30));
    let pdf = raw_pdf(
        &[
            b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents 4 0 R \
              /Resources << /XObject << /F 5 0 R >> >> >>"
                .to_vec(),
            stream_body("", content.as_bytes()),
            form,
        ],
        0,
    );
    let doc = PdfDocument::from_bytes(pdf).expect("opens");
    let paths = doc.extract_paths(0).expect("reads");
    let widths: Vec<f32> = paths.iter().map(|path| path.stroke_width).collect();
    assert_eq!(widths, [vec![9.0; 30], vec![2.0]].concat());
}
