//! Within a bead of an article thread the words of a line read along the
//! line, though their baselines differ by a fraction of a point and a raised
//! digit stands above its line. The bead orders the page; the ordinary
//! reading order orders its text.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

fn threaded_page() -> Vec<u8> {
    // The thread reads the right column first, then the left. The left
    // column's first line is three runs on baselines 699.9, 700.1 and 700.0;
    // its second line has a raised digit.
    let content = b"BT /F1 11 Tf 1 0 0 1 340 700 Tm (rightcolumn) Tj ET\n\
        BT /F1 11 Tf 1 0 0 1 60 699.9 Tm (first) Tj ET\n\
        BT /F1 11 Tf 1 0 0 1 100 700.1 Tm (second) Tj ET\n\
        BT /F1 11 Tf 1 0 0 1 150 700.0 Tm (third) Tj ET\n\
        BT /F1 11 Tf 1 0 0 1 60 680 Tm (Area) Tj ET\n\
        BT /F1 11 Tf 1 0 0 1 95 680 Tm (x) Tj ET\n\
        BT /F1 7 Tf 1 0 0 1 108 684 Tm (2) Tj ET\n\
        BT /F1 11 Tf 1 0 0 1 120 680 Tm (plus) Tj ET\n";
    let mut buf: Vec<u8> = Vec::new();
    let mut off = [0usize; 9];
    let mut obj = |buf: &mut Vec<u8>, id: usize, body: &str| {
        off[id] = buf.len();
        buf.extend_from_slice(format!("{id} 0 obj\n{body}\nendobj\n").as_bytes());
    };
    buf.extend_from_slice(b"%PDF-1.7\n%\xE2\xE3\xCF\xD3\n");
    obj(&mut buf, 1, "<< /Type /Catalog /Pages 2 0 R /Threads [6 0 R] >>");
    obj(&mut buf, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
         /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R /B [7 0 R 8 0 R] >>",
    );
    let text = std::str::from_utf8(content).unwrap();
    obj(
        &mut buf,
        4,
        &format!("<< /Length {} >>\nstream\n{text}\nendstream", content.len()),
    );
    obj(&mut buf, 5, "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>");
    obj(&mut buf, 6, "<< /Type /Thread /F 7 0 R >>");
    obj(
        &mut buf,
        7,
        "<< /Type /Bead /T 6 0 R /N 8 0 R /V 8 0 R /P 3 0 R /R [320 60 560 740] >>",
    );
    obj(
        &mut buf,
        8,
        "<< /Type /Bead /T 6 0 R /N 7 0 R /V 7 0 R /P 3 0 R /R [40 60 300 740] >>",
    );
    let xref = buf.len();
    buf.extend_from_slice(b"xref\n0 9\n0000000000 65535 f \n");
    for id in 1..=8 {
        buf.extend_from_slice(format!("{:010} 00000 n \n", off[id]).as_bytes());
    }
    buf.extend_from_slice(b"trailer\n<< /Size 9 /Root 1 0 R >>\nstartxref\n");
    buf.extend_from_slice(format!("{xref}\n%%EOF\n").as_bytes());
    buf
}

#[test]
fn test_words_in_a_bead_read_along_their_line() {
    let doc = PdfDocument::from_bytes(threaded_page()).unwrap();
    let opts = ConversionOptions::default();
    for (what, out) in [
        ("extract_text", doc.extract_text(0).unwrap()),
        ("markdown", doc.to_markdown(0, &opts).unwrap()),
        ("html", doc.to_html(0, &opts).unwrap()),
    ] {
        let mut from = 0;
        for needle in [
            "rightcolumn",
            "first",
            "second",
            "third",
            "Area",
            "x",
            "2",
            "plus",
        ] {
            match out[from..].find(needle) {
                Some(i) => from += i + needle.len(),
                None => panic!("{what}: {needle:?} is missing or out of order: {out:?}"),
            }
        }
    }
}
