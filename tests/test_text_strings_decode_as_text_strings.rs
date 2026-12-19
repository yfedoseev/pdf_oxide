//! Text strings read by their encoding, wherever they are.
//!
//! A text string is UTF-16BE behind a byte-order mark, or PDFDocEncoding
//! (ISO 32000-1:2008 §7.9.2.2). An annotation's `/Contents`, `/T` and
//! `/Subj`, a field's `/T` and `/V`, an embedded file's `/UF` and an article
//! thread's `/Title` are all text strings, and each was read with
//! `from_utf8_lossy`, so the UTF-16BE Acrobat writes for anything outside
//! ASCII came back as replacement characters and NULs.

use pdf_oxide::PdfDocument;

/// `s` as a UTF-16BE text string with its byte-order mark, in hex.
fn utf16(s: &str) -> String {
    let mut hex = String::from("<FEFF");
    for unit in s.encode_utf16() {
        hex.push_str(&format!("{unit:04X}"));
    }
    hex.push('>');
    hex
}

fn pdf(catalog_extra: &str, page_extra: &str, extra: &[String]) -> Vec<u8> {
    let mut objects = vec![
        format!("<< /Type /Catalog /Pages 2 0 R {catalog_extra} >>"),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        format!("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] {page_extra} >>"),
    ];
    objects.extend_from_slice(extra);
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = out.len();
    let n = objects.len() + 1;
    out.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    out
}

#[test]
fn test_annotation_text_strings_decode() {
    let bytes = pdf(
        "",
        "/Annots [4 0 R 5 0 R]",
        &[
            format!(
                "<< /Type /Annot /Subtype /Text /Rect [0 0 10 10] /Contents {} /T {} /Subj {} >>",
                utf16("Résumé ✓"),
                utf16("Zoë"),
                utf16("Überblick")
            ),
            format!(
                "<< /Type /Annot /Subtype /Widget /FT /Tx /Rect [0 20 10 30] /T {} /V {} >>",
                utf16("Straße"),
                utf16("Łódź")
            ),
        ],
    );
    let doc = PdfDocument::from_bytes(bytes).unwrap();
    let annots = doc.get_annotations(0).unwrap();
    let note = annots
        .iter()
        .find(|a| a.contents.is_some())
        .expect("the note");
    assert_eq!(note.contents.as_deref(), Some("Résumé ✓"));
    assert_eq!(note.author.as_deref(), Some("Zoë"));
    assert_eq!(note.subject.as_deref(), Some("Überblick"));
    let field = annots
        .iter()
        .find(|a| a.field_name.is_some())
        .expect("the widget");
    assert_eq!(field.field_name.as_deref(), Some("Straße"));
    assert_eq!(field.field_value.as_deref(), Some("Łódź"));
}

#[test]
fn test_embedded_file_name_decodes() {
    let bytes = pdf(
        "/Names << /EmbeddedFiles << /Names [(a) 4 0 R] >> >>",
        "",
        &[
            format!(
                "<< /Type /Filespec /F (a.txt) /UF {} /EF << /F 5 0 R >> >>",
                utf16("Übersicht.txt")
            ),
            "<< /Type /EmbeddedFile /Length 2 >>\nstream\nhi\nendstream".to_string(),
        ],
    );
    let doc = PdfDocument::from_bytes(bytes).unwrap();
    let files = doc.extract_embedded_files().unwrap();
    assert_eq!(files.first().map(|(name, _)| name.as_str()), Some("Übersicht.txt"));
}

#[test]
fn test_article_thread_title_decodes() {
    let bytes = pdf(
        "/Threads [4 0 R]",
        "/B [5 0 R]",
        &[
            format!("<< /Type /Thread /F 5 0 R /I << /Title {} >> >>", utf16("Größe")),
            "<< /Type /Bead /T 4 0 R /N 5 0 R /V 5 0 R /P 3 0 R /R [0 0 100 100] >>".to_string(),
        ],
    );
    let doc = PdfDocument::from_bytes(bytes).unwrap();
    let threads = pdf_oxide::structure::article_threads::parse_article_threads(&doc);
    assert_eq!(threads.first().and_then(|t| t.title.as_deref()), Some("Größe"));
}
