//! A resource dictionary or font that cannot be read is reported, not hidden.
//!
//! ISO 32000-1 §7.8.3 lets a form XObject with no `/Resources` entry use the
//! resources of the page that draws it; §7.3.10 makes a reference to an
//! undefined object the null object and §7.3.7 makes a null entry the same as
//! an absent one, so a dangling `/Resources` reference inherits silently. A
//! `/Resources` entry that is present but is no dictionary, and a font that
//! cannot be built (which leaves its text with no widths or encoding), are
//! recovered from, reported with a structured warning naming the page and the
//! resource, and refused in strict mode.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::parser_config::ParserOptions;
use pdf_oxide::PdfDocument;

/// Assemble a PDF from object bodies; object `n + 1` is `bodies[n]`. A body
/// that starts with `stream:` is a stream object whose content follows.
fn build_pdf(bodies: &[String]) -> Vec<u8> {
    let mut buf: Vec<u8> = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in bodies.iter().enumerate() {
        offsets.push(buf.len());
        buf.extend_from_slice(format!("{} 0 obj\n{}\nendobj\n", i + 1, body).as_bytes());
    }
    let xref = buf.len();
    buf.extend_from_slice(
        format!("xref\n0 {}\n0000000000 65535 f \n", bodies.len() + 1).as_bytes(),
    );
    for off in &offsets {
        buf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    buf.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            bodies.len() + 1
        )
        .as_bytes(),
    );
    buf
}

fn stream(dict_extra: &str, content: &str) -> String {
    format!("<< {dict_extra} /Length {} >>\nstream\n{content}\nendstream", content.len())
}

const HELVETICA: &str = "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>";

/// A page drawing `/Fm1`, a form whose `/Resources` entry is `form_resources`
/// (`None` omits it). The form shows text and then draws `/Fm2`, a form the
/// page's own resources define; the font `/F1` is the page's.
fn page_with_form(form_resources: Option<&str>) -> Vec<u8> {
    let res = form_resources
        .map(|r| format!("/Resources {r}"))
        .unwrap_or_default();
    build_pdf(&[
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 200] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> /XObject << /Fm1 6 0 R /Fm2 7 0 R >> >> >>"
            .to_string(),
        stream("", "BT /F1 12 Tf 20 150 Td (Page text) Tj ET /Fm1 Do"),
        HELVETICA.to_string(),
        stream(
            &format!("/Type /XObject /Subtype /Form /BBox [0 0 300 200] {res}"),
            "BT /F1 12 Tf 20 100 Td (Form text) Tj ET /Fm2 Do",
        ),
        stream(
            "/Type /XObject /Subtype /Form /BBox [0 0 300 200]",
            "BT /F1 12 Tf 20 50 Td (Nested text) Tj ET",
        ),
        // Object 8: a defined object that is no dictionary.
        "42".to_string(),
    ])
}

/// A page using two fonts, `/F1` sound and `/F2` an object that is not a
/// font dictionary at all.
fn page_with_unreadable_font() -> Vec<u8> {
    build_pdf(&[
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 200] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> >>"
            .to_string(),
        stream(
            "",
            "BT /F1 12 Tf 20 150 Td (Sound text) Tj /F2 12 Tf 0 -20 Td (Other text) Tj ET",
        ),
        HELVETICA.to_string(),
        "[ 1 2 3 ]".to_string(),
    ])
}

/// The document opened through `open_with_config` with the given options.
fn open_with(bytes: &[u8], options: ParserOptions) -> PdfDocument {
    let dir = tempfile::tempdir().expect("temp dir");
    let path = dir.path().join("fixture.pdf");
    std::fs::write(&path, bytes).expect("write fixture");
    PdfDocument::open_with_config(&path, options).expect("open")
}

fn warnings_of(doc: &PdfDocument, category: &str) -> Vec<pdf_oxide::extractors::warnings::Warning> {
    doc.structured_warnings()
        .into_iter()
        .filter(|w| w.category.as_str() == category)
        .collect()
}

/// §7.3.10: a reference to an undefined object is the null object, and §7.3.7
/// makes a null entry the same as an absent one, so the form inherits the
/// enclosing resources as it would with no entry: nothing to report, in strict
/// mode too.
#[test]
fn test_form_with_dangling_resources_reference_inherits_silently() {
    let doc = PdfDocument::from_bytes(page_with_form(Some("99 0 R"))).expect("parse");
    let text = doc.extract_text(0).expect("extract");
    assert!(text.contains("Form text") && text.contains("Nested text"), "{text:?}");
    assert!(warnings_of(&doc, "resources_unresolved").is_empty());

    let bytes = page_with_form(Some("99 0 R"));
    let strict = open_with(&bytes, ParserOptions::strict());
    let strict_text = strict
        .extract_text(0)
        .expect("a null /Resources is not an unreadable resource");
    assert_eq!(strict_text, text);
    assert!(warnings_of(&strict, "resources_unresolved").is_empty());
}

#[test]
fn test_form_with_non_dictionary_resources_uses_enclosing_resources_and_warns() {
    // Direct, and through a reference to a defined object.
    for resources in ["42", "8 0 R"] {
        let doc = PdfDocument::from_bytes(page_with_form(Some(resources))).expect("parse");
        let text = doc.extract_text(0).expect("default mode recovers");
        assert!(text.contains("Nested text"), "{resources}: {text:?}");

        let warned = warnings_of(&doc, "resources_unresolved");
        assert_eq!(warned.len(), 1, "{resources}: {:?}", doc.structured_warnings());
        assert_eq!(warned[0].page, Some(0));
        assert!(warned[0].message.contains("Fm1"), "{}", warned[0].message);
        assert_eq!(warned[0].spec_section, Some("7.8.3"));
    }
}

#[test]
fn test_strict_mode_rejects_form_with_non_dictionary_resources() {
    for resources in ["42", "8 0 R"] {
        let bytes = page_with_form(Some(resources));
        let doc = open_with(&bytes, ParserOptions::strict());
        let opts = ConversionOptions::default();
        let errors = [
            doc.extract_text(0).err(),
            doc.extract_spans(0).err(),
            doc.to_markdown(0, &opts).err(),
            doc.to_html(0, &opts).err(),
        ];
        for e in errors {
            let text = e
                .expect("strict mode must refuse a /Resources that is no dictionary")
                .to_string();
            assert!(text.contains("Fm1"), "the error names the form: {text}");
            assert!(text.contains("page 0"), "the error names the page: {text}");
        }
    }
}

#[test]
fn test_lenient_options_extract_like_the_default() {
    let bytes = page_with_form(Some("42"));
    let doc = open_with(&bytes, ParserOptions::default());
    let text = doc.extract_text(0).expect("lenient mode recovers");
    assert!(text.contains("Nested text"), "{text:?}");
}

#[test]
fn test_form_without_resources_entry_inherits_silently() {
    let doc = PdfDocument::from_bytes(page_with_form(None)).expect("parse");
    let text = doc.extract_text(0).expect("extract");
    assert!(text.contains("Form text") && text.contains("Nested text"), "{text:?}");
    assert!(warnings_of(&doc, "resources_unresolved").is_empty());
    assert!(warnings_of(&doc, "font_load_failed").is_empty());

    let bytes = page_with_form(None);
    let strict = open_with(&bytes, ParserOptions::strict());
    let strict_text = strict
        .extract_text(0)
        .expect("inheritance is not an error in strict mode");
    assert_eq!(strict_text, text);
}

#[test]
fn test_unreadable_font_is_reported_and_other_fonts_still_work() {
    let doc = PdfDocument::from_bytes(page_with_unreadable_font()).expect("parse");
    let text = doc.extract_text(0).expect("default mode recovers");
    assert!(text.contains("Sound text"), "{text:?}");

    let warned = warnings_of(&doc, "font_load_failed");
    assert_eq!(warned.len(), 1, "{:?}", doc.structured_warnings());
    assert_eq!(warned[0].page, Some(0));
    assert!(warned[0].message.contains("F2"), "{}", warned[0].message);
    assert!(warned[0].message.contains("not a dictionary"), "{}", warned[0].message);
    assert_eq!(
        warned[0].spec_section,
        Some("7.8.3"),
        "the object is no dictionary, so the kind of font is unknown"
    );

    // Extracting the page again says it no more than once.
    let _ = doc.extract_text(0).expect("again");
    let _ = doc
        .to_markdown(0, &ConversionOptions::default())
        .expect("markdown");
    assert_eq!(warnings_of(&doc, "font_load_failed").len(), 1);
}

#[test]
fn test_strict_mode_rejects_page_with_unreadable_font() {
    let bytes = page_with_unreadable_font();
    let doc = open_with(&bytes, ParserOptions::strict());
    let opts = ConversionOptions::default();
    let errors = [
        doc.extract_text(0).err(),
        doc.extract_spans(0).err(),
        doc.to_markdown(0, &opts).err(),
        doc.to_html(0, &opts).err(),
    ];
    for e in errors {
        let msg = e
            .expect("strict mode must refuse the unreadable font")
            .to_string();
        assert!(msg.contains("F2") && msg.contains("page 0"), "{msg}");
    }
}

#[test]
fn test_healthy_document_raises_no_resource_or_font_load_warnings() {
    let doc = PdfDocument::from_bytes(page_with_form(Some(
        "<< /Font << /F1 5 0 R >> /XObject << /Fm2 7 0 R >> >>",
    )))
    .expect("parse");
    let text = doc.extract_text(0).expect("extract");
    assert!(text.contains("Form text") && text.contains("Nested text"), "{text:?}");
    let _ = doc
        .to_markdown(0, &ConversionOptions::default())
        .expect("markdown");
    assert!(warnings_of(&doc, "resources_unresolved").is_empty());
    assert!(warnings_of(&doc, "font_load_failed").is_empty());

    let bytes = page_with_form(Some("<< /Font << /F1 5 0 R >> /XObject << /Fm2 7 0 R >> >>"));
    let strict = open_with(&bytes, ParserOptions::strict());
    assert_eq!(
        strict
            .extract_text(0)
            .expect("strict on a healthy document"),
        text
    );
}

#[test]
fn test_parser_options_set_on_an_opened_document_make_it_strict() {
    let doc = PdfDocument::from_bytes(page_with_form(Some("42")))
        .expect("parse")
        .with_parser_options(ParserOptions::strict());
    assert!(doc.parser_options().strict);
    assert!(doc.extract_text(0).is_err());
}

/// Switching an open document to strict mode applies to every page result,
/// including ones read before the switch: characters extracted leniently
/// are not served afterwards as if they had been read strictly.
#[test]
fn test_switching_to_strict_refuses_characters_read_before_the_switch() {
    let mut doc = PdfDocument::from_bytes(page_with_unreadable_font()).expect("open");
    assert!(doc.extract_chars(0).is_ok(), "lenient mode extracts the page");
    let mut options = doc.parser_options();
    options.strict = true;
    doc.set_parser_options(options);
    assert!(
        doc.extract_chars(0).is_err(),
        "strict mode must refuse the unreadable font, not return the lenient result"
    );
}
