//! An incremental update of a hybrid-reference file (ISO 32000-1 §7.5.8.4) moves
//! the two page objects into an object stream. Its classic table lists them as
//! hidden objects — `0000000000 65535 f` — at the start of a subsection, and its
//! `/XRefStm` stream holds them. The pages are read from the stream; the
//! subsection keeps its own numbers, so the catalog and page tree stay in use.

use pdf_oxide::document::PdfDocument;

fn hybrid_update() -> Vec<u8> {
    let mut pdf = b"%PDF-1.5\n".to_vec();
    let mut off = [0usize; 7];
    let objs = [
        (1, "<< /Type /Catalog /Pages 2 0 R >>"),
        (2, "<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 >>"),
        (3, "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] >>"),
        (4, "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] >>"),
    ];
    for (n, body) in objs {
        off[n] = pdf.len();
        pdf.extend(format!("{n} 0 obj\n{body}\nendobj\n").bytes());
    }
    let xref1 = pdf.len();
    pdf.extend(b"xref\n0 5\n0000000000 65535 f \n");
    for n in 1..=4 {
        pdf.extend(format!("{:010} 00000 n \n", off[n]).bytes());
    }
    pdf.extend(format!("trailer\n<< /Size 5 /Root 1 0 R >>\nstartxref\n{xref1}\n%%EOF\n").bytes());

    // The update: pages 3 and 4 again, now inside object stream 5.
    let page = "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 300] >>";
    let head = format!("3 0 4 {} ", page.len() + 1);
    let data = format!("{head}{page} {page}");
    off[5] = pdf.len();
    pdf.extend(
        format!(
            "5 0 obj\n<< /Type /ObjStm /N 2 /First {} /Length {} >>\nstream\n{data}\nendstream\nendobj\n",
            head.len(),
            data.len()
        )
        .bytes(),
    );
    off[6] = pdf.len();
    let mut rows = Vec::new();
    for (t, a, b) in [
        (2u8, 5u16, 0u8),
        (2, 5, 1),
        (1, off[5] as u16, 0),
        (1, off[6] as u16, 0),
    ] {
        rows.push(t);
        rows.extend(a.to_be_bytes());
        rows.push(b);
    }
    pdf.extend(
        format!(
            "6 0 obj\n<< /Type /XRef /W [1 2 1] /Index [3 4] /Size 7 /Length {} >>\nstream\n",
            rows.len()
        )
        .bytes(),
    );
    pdf.extend(&rows);
    pdf.extend(b"\nendstream\nendobj\n");
    let xref2 = pdf.len();
    pdf.extend(
        format!(
            "xref\n0 1\n0000000000 65535 f \n3 4\n0000000000 65535 f \n0000000000 65535 f \n\
             {:010} 00000 n \n{:010} 00000 n \n\
             trailer\n<< /Size 7 /Root 1 0 R /Prev {xref1} /XRefStm {} >>\nstartxref\n{xref2}\n%%EOF\n",
            off[5], off[6], off[6]
        )
        .bytes(),
    );
    pdf
}

#[test]
fn test_a_hybrid_updates_hidden_pages_are_read_from_its_stream() {
    let doc = PdfDocument::from_bytes(hybrid_update()).expect("open");
    assert_eq!(doc.page_count().expect("page count"), 2);
    // The pages are the update's, read from the object stream.
    let mb = doc.get_page_media_box(1).expect("media box");
    assert_eq!((mb.2, mb.3), (300.0, 300.0));
}
