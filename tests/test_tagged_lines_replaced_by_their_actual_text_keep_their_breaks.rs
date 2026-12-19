//! A tagged paragraph set in small type at under 1.2 em of leading, each line
//! a `Span` whose `/ActualText` gives that line's text (ISO 32000-1:2008
//! §14.9.4), with no space at the line's end. The replacements were joined
//! by a test that saw the lines as one (their baselines closer than the
//! same-line reach) and glued each line's last word to the next line's first
//! (`termsapply`). A line that wraps back to the margin is a new line, as the
//! glyphs it replaces read.

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::PdfDocument;

const LINES: [&str; 3] = [
    "The service is offered as it is, and no promise is made beyond the terms",
    "apply to every user of the service in the same way, whatever the plan",
    "they chose when they signed up for it.",
];

fn page() -> Vec<u8> {
    let mut content = String::new();
    for (k, line) in LINES.iter().enumerate() {
        let y = 700.0 - 8.75 * k as f32;
        content.push_str(&format!(
            "/Span <</MCID {k}>> BDC BT /F1 7.66 Tf 67.44 {y:.2} Td ({line}) Tj ET EMC\n"
        ));
    }
    let mut buf = Vec::new();
    let mut off = vec![0usize; 12];
    buf.extend_from_slice(b"%PDF-1.7\n");
    obj(
        &mut buf,
        &mut off,
        1,
        "<< /Type /Catalog /Pages 2 0 R /MarkInfo << /Marked true >> /StructTreeRoot 6 0 R >>",
    );
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> /StructParents 0 >>",
    );
    stream(&mut buf, &mut off, 4, content.as_bytes());
    obj(
        &mut buf,
        &mut off,
        5,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
    );
    obj(&mut buf, &mut off, 6, "<< /Type /StructTreeRoot /K [7 0 R] >>");
    obj(
        &mut buf,
        &mut off,
        7,
        "<< /Type /StructElem /S /P /P 6 0 R /K [8 0 R 9 0 R 10 0 R] >>",
    );
    for (k, line) in LINES.iter().enumerate() {
        obj(
            &mut buf,
            &mut off,
            8 + k,
            &format!(
                "<< /Type /StructElem /S /Span /P 7 0 R /Pg 3 0 R /ActualText ({line}) /K {k} >>"
            ),
        );
    }
    write_xref(&mut buf, &off);
    buf
}

#[test]
fn test_tagged_lines_replaced_by_their_actual_text_keep_their_breaks() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let opts = Default::default();
    for (surface, out) in [
        ("text", doc.extract_text(0).expect("text")),
        ("markdown", doc.to_markdown(0, &opts).expect("markdown")),
        ("html", doc.to_html(0, &opts).expect("html")),
    ] {
        assert!(!out.contains("termsapply"), "{surface}: {out:?}");
        assert!(!out.contains("planthey"), "{surface}: {out:?}");
        assert!(out.contains("the terms"), "{surface}: {out:?}");
    }
}
