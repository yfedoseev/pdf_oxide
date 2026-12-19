//! A push button's appearance draws its caption as three runs in two fonts,
//! one after another in one text object with no positioning between them, so
//! each run starts where the one before it ends. Nothing marks a space there
//! (ISO 32000-1:2008 §9.4.4), so the caption reads as one word on every
//! surface. A run a word space away keeps its space.

mod common;

use common::{obj, stream, stream_body, write_xref};
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

fn page(caption: &str) -> Vec<u8> {
    let mut buf = Vec::new();
    let mut off = vec![0usize; 10];
    buf.extend_from_slice(b"%PDF-1.4\n");
    obj(
        &mut buf,
        &mut off,
        1,
        "<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [6 0 R] >> >>",
    );
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
         /Resources << /Font << /F1 8 0 R >> >> /Contents 4 0 R /Annots [6 0 R] >>",
    );
    stream(
        &mut buf,
        &mut off,
        4,
        b"BT /F1 12 Tf 72 720 Td (Press the button below to add the fields.) Tj ET\n",
    );
    obj(&mut buf, &mut off, 5, "<< >>");
    obj(
        &mut buf,
        &mut off,
        6,
        "<< /Type /Annot /Subtype /Widget /FT /Btn /Ff 65536 /T (sum) \
         /Rect [72 600 272 630] /P 3 0 R /AP << /N 7 0 R >> >>",
    );
    let appearance = stream_body(
        "/Type /XObject /Subtype /Form /BBox [0 0 200 30] \
         /Resources << /Font << /F1 8 0 R /F2 9 0 R >> >>",
        caption.as_bytes(),
    );
    obj(&mut buf, &mut off, 7, &String::from_utf8(appearance).expect("ascii"));
    obj(
        &mut buf,
        &mut off,
        8,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
    );
    obj(
        &mut buf,
        &mut off,
        9,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Times-Roman /Encoding /WinAnsiEncoding >>",
    );
    write_xref(&mut buf, &off);
    buf
}

fn surfaces(pdf: Vec<u8>) -> Vec<(&'static str, String)> {
    let doc = PdfDocument::from_bytes(pdf).expect("open");
    let opts = ConversionOptions::default();
    vec![
        ("text", doc.extract_text(0).expect("text")),
        ("markdown", doc.to_markdown(0, &opts).expect("markdown")),
        ("html", doc.to_html(0, &opts).expect("html")),
    ]
}

#[test]
fn test_a_widgets_runs_drawn_edge_to_edge_read_as_one_word() {
    let pdf = page("BT 10 10 Td /F1 9 Tf (Sum) Tj /F2 9 Tf (Of) Tj /F1 9 Tf (Fields) Tj ET");
    for (name, out) in surfaces(pdf) {
        assert!(out.contains("SumOfFields"), "{name}: the caption is one word: {out:?}");
    }
}

#[test]
fn test_a_widgets_runs_a_word_space_apart_keep_the_space() {
    let pdf = page("BT 10 10 Td /F1 9 Tf (Sum) Tj 22 0 Td /F2 9 Tf (Of) Tj ET");
    for (name, out) in surfaces(pdf) {
        assert!(out.contains("Sum Of"), "{name}: the runs a word apart keep a space: {out:?}");
    }
}
