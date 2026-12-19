//! A catalog's `/URI /Base` (ISO 32000-1:2008 §12.6.4.7, Table 207) resolves
//! relative URIs, and only those: a link to one of the document's own pages —
//! a table-of-contents entry with a GoTo destination — goes to that page's
//! anchor, not to the base's web site.
//!
//! The fixture is two pages under `/URI << /Base (http://example.org/books/) >>`.
//! Page 1 has a contents line linked by a GoTo action to page 2 and a line
//! linked by a URI action to the relative `notes.html`.

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

fn document() -> Vec<u8> {
    let mut buf = Vec::new();
    let mut off = vec![0usize; 10];
    buf.extend_from_slice(b"%PDF-1.4\n");
    obj(
        &mut buf,
        &mut off,
        1,
        "<< /Type /Catalog /Pages 2 0 R /URI << /Base (http://example.org/books/) >> >>",
    );
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R 6 0 R] /Count 2 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
         /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R /Annots [8 0 R 9 0 R] >>",
    );
    stream(
        &mut buf,
        &mut off,
        4,
        b"BT /F1 12 Tf 72 700 Td (Chapter two begins here) Tj ET\n\
          BT /F1 12 Tf 72 670 Td (Read the reading notes) Tj ET\n",
    );
    obj(
        &mut buf,
        &mut off,
        5,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
    );
    obj(
        &mut buf,
        &mut off,
        6,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
         /Resources << /Font << /F1 5 0 R >> >> /Contents 7 0 R >>",
    );
    stream(&mut buf, &mut off, 7, b"BT /F1 12 Tf 72 700 Td (Chapter two) Tj ET\n");
    obj(
        &mut buf,
        &mut off,
        8,
        "<< /Type /Annot /Subtype /Link /Rect [70 695 230 715] /Border [0 0 0] \
         /A << /S /GoTo /D [6 0 R /XYZ 0 792 0] >> >>",
    );
    obj(
        &mut buf,
        &mut off,
        9,
        "<< /Type /Annot /Subtype /Link /Rect [70 665 230 685] /Border [0 0 0] \
         /A << /S /URI /URI (notes.html) >> >>",
    );
    write_xref(&mut buf, &off);
    buf
}

#[test]
fn test_a_uri_base_leaves_links_to_the_documents_pages_alone() {
    let doc = PdfDocument::from_bytes(document()).expect("open");
    let opts = ConversionOptions::default();
    for (name, out) in [
        ("markdown", doc.to_markdown(0, &opts).expect("markdown")),
        ("html", doc.to_html(0, &opts).expect("html")),
    ] {
        assert!(
            !out.contains("example.org/books/#page"),
            "{name}: the page link is not sent to the base's site: {out:?}"
        );
        assert!(
            out.contains("http://example.org/books/notes.html"),
            "{name}: the relative URI resolves against the base: {out:?}"
        );
    }
}
