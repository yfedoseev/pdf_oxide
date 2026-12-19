//! Words joined by a slash are prose, not a web address: a line that ends in
//! a syllable break inside the last of them closes like any other wrap, in the
//! text, the Markdown and the HTML. A wrap inside a real address or a path
//! keeps its hyphen.

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

const CONTENT: &[u8] = b"BT /F1 10 Tf 72 720 Td 12 TL \
(The sample goes through a paired input/out-) Tj T* \
(put cycle before the second reading is taken.) Tj T* \
(Each unit has a handheld/desk-) Tj T* \
(top link to the base station on the bench.) Tj T* \
(The notes are kept at https://www.example.org/bench-) Tj T* \
(notes for anyone who wants them in full.) Tj T* \
(The settings live in the file src/main_loop/con-) Tj T* \
(fig of the project, next to the rest.) Tj ET";

fn page() -> Vec<u8> {
    let mut buf = Vec::new();
    let mut off = vec![0usize; 6];
    buf.extend_from_slice(b"%PDF-1.4\n");
    obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
         /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>",
    );
    stream(&mut buf, &mut off, 4, CONTENT);
    obj(
        &mut buf,
        &mut off,
        5,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
    );
    write_xref(&mut buf, &off);
    buf
}

#[test]
fn test_a_wrap_in_words_joined_by_a_slash_closes() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let options = ConversionOptions::default();
    let outputs = [
        ("text", doc.extract_text(0).expect("text")),
        ("markdown", doc.to_markdown(0, &options).expect("markdown")),
        ("html", doc.to_html(0, &options).expect("html")),
    ];
    for (surface, out) in outputs {
        assert!(
            out.contains("input/output"),
            "{surface}: a syllable break after a slash closes: {out}"
        );
        assert!(
            out.contains("handheld/desktop"),
            "{surface}: a syllable break after a slash closes: {out}"
        );
        assert!(!out.contains("out-put"), "{surface}: {out}");
        assert!(!out.contains("benchnotes"), "{surface}: the address keeps its hyphen: {out}");
        assert!(!out.contains("main_loop/config"), "{surface}: a path keeps its hyphen: {out}");
    }
}
