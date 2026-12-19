//! A check box whose normal appearance is one stream, not a set of on and
//! off states (ISO 32000-1:2008 §12.5.5, §12.7.4.2.3), shows no state: the
//! caption its appearance draws is its text in Markdown and HTML, not an
//! empty box. A box with on and off states, left off, still reads `[ ]`.

mod common;

use common::{obj, stream, stream_body, write_xref};
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    let mut buf = Vec::new();
    let mut off = vec![0usize; 11];
    buf.extend_from_slice(b"%PDF-1.4\n");
    obj(
        &mut buf,
        &mut off,
        1,
        "<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [6 0 R 8 0 R] >> >>",
    );
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
         /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R /Annots [6 0 R 8 0 R] >>",
    );
    stream(
        &mut buf,
        &mut off,
        4,
        b"BT /F1 12 Tf 72 720 Td (A form with two buttons.) Tj ET\n",
    );
    obj(
        &mut buf,
        &mut off,
        5,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
    );
    // A check box whose one appearance draws a caption.
    obj(
        &mut buf,
        &mut off,
        6,
        "<< /Type /Annot /Subtype /Widget /FT /Btn /T (caption) /Rect [72 600 272 620] \
         /P 3 0 R /AP << /N 7 0 R >> >>",
    );
    let caption = stream_body(
        "/Type /XObject /Subtype /Form /BBox [0 0 200 20] /Resources << /Font << /F1 5 0 R >> >>",
        b"BT /F1 10 Tf 4 6 Td (Drawn caption) Tj ET",
    );
    obj(&mut buf, &mut off, 7, &String::from_utf8(caption).expect("ascii"));
    // A check box with on and off states, off.
    obj(
        &mut buf,
        &mut off,
        8,
        "<< /Type /Annot /Subtype /Widget /FT /Btn /T (agree) /Rect [72 560 84 572] \
         /P 3 0 R /AS /Off /AP << /N << /Yes 9 0 R /Off 10 0 R >> >> >>",
    );
    let yes = stream_body("/Type /XObject /Subtype /Form /BBox [0 0 12 12]", b"0 0 m 12 12 l S");
    obj(&mut buf, &mut off, 9, &String::from_utf8(yes).expect("ascii"));
    let no = stream_body("/Type /XObject /Subtype /Form /BBox [0 0 12 12]", b"");
    obj(&mut buf, &mut off, 10, &String::from_utf8(no).expect("ascii"));
    write_xref(&mut buf, &off);
    buf
}

#[test]
fn test_a_check_box_drawing_its_own_text_reads_as_that_text() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let md = doc
        .to_markdown(0, &ConversionOptions::default())
        .expect("markdown");
    assert!(md.contains("Drawn caption"), "the drawn caption is the box's text: {md}");
    assert_eq!(md.matches("[ ]").count(), 1, "only the stateful box reads [ ]: {md}");
    let html = doc.to_html(0, &ConversionOptions::default()).expect("html");
    assert!(html.contains("Drawn caption"), "html shows the drawn caption: {html}");
}
