//! In Tagged PDF an incidental word division at a line's end is a soft
//! hyphen (ISO 32000-1:2008 §14.8.2.2.3). A tagged paragraph whose lines end
//! in one was read with the word in two halves on two lines (`produc` /
//! `ers`) in plain text, while Markdown and HTML closed it. The wrap closes
//! on every surface. A marker at the end of a line that does not wrap (the
//! next line stands a paragraph apart) is kept, with no space after it at the
//! line's end.

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::PdfDocument;

const CONTENT: &[u8] = b"/P <</MCID 0>> BDC BT /F1 10 Tf 12 TL 90 700 Td \
(The rule rests on the idea that it is for the produc\\255) Tj \
-18 -12 Td (ers and the importers to keep the records in good) Tj T* \
(order, and to show them to the inspec\\255) Tj T* \
(tors whenever they are asked to do so.) Tj ET \
BT /F1 10 Tf 72 640 Td (A note set apart below closes on a marker, kept as pre\\255) Tj ET \
BT /F1 10 Tf 72 610 Td (sented here with no wrap, as its own paragraph.) Tj ET EMC";

fn page() -> Vec<u8> {
    let mut buf = Vec::new();
    let mut off = vec![0usize; 8];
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
    stream(&mut buf, &mut off, 4, CONTENT);
    obj(
        &mut buf,
        &mut off,
        5,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Times-Roman /Encoding /WinAnsiEncoding >>",
    );
    obj(&mut buf, &mut off, 6, "<< /Type /StructTreeRoot /K [7 0 R] >>");
    obj(&mut buf, &mut off, 7, "<< /Type /StructElem /S /P /P 6 0 R /Pg 3 0 R /K 0 >>");
    write_xref(&mut buf, &off);
    buf
}

#[test]
fn test_a_soft_hyphen_ending_a_tagged_line_joins_the_word() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let opts = Default::default();
    let outputs = [
        ("text", doc.extract_text(0).expect("text")),
        ("markdown", doc.to_markdown(0, &opts).expect("markdown")),
        ("html", doc.to_html(0, &opts).expect("html")),
    ];
    for (surface, out) in outputs {
        assert!(out.contains("producers"), "{surface}: {out:?}");
        assert!(out.contains("inspectors"), "{surface}: {out:?}");
        assert!(!out.contains("produc\u{00AD}"), "{surface}: {out:?}");
        assert!(!out.contains("inspec\u{00AD}"), "{surface}: {out:?}");
        // A marker that ends a line with no wrap after it is kept, and no
        // space is left after it at the line's end.
        assert!(!out.contains("\u{00AD} \n"), "{surface}: {out:?}");
    }
}
