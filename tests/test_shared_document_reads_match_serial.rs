//! Pages read by many threads sharing one document match a serial read.
//!
//! A `PdfDocument` is shared across threads — its object, font, XObject and
//! page caches are filled by whichever thread gets there first. Races in
//! those caches were found while debugging shared-document divergence, and
//! only scratch programs checked for them; the committed parallel tests give
//! each worker its own document. Here eight threads share one document and
//! every page's text and character count must equal a serial read, over
//! several rounds.

use pdf_oxide::PdfDocument;
use std::sync::atomic::{AtomicUsize, Ordering};

const PAGES: usize = 24;

/// Pages that share one font and one form XObject (a header drawn on
/// every page) and each carry their own body line.
fn document() -> Vec<u8> {
    let header = "BT /F1 10 Tf 0 0 Td (SHARED HEADER) Tj ET";
    let kids: String = (0..PAGES).map(|i| format!("{} 0 R ", 5 + 2 * i)).collect();
    let mut objects = vec![
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        format!("<< /Type /Pages /Kids [{kids}] /Count {PAGES} >>"),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_string(),
        format!(
            "<< /Type /XObject /Subtype /Form /BBox [0 0 300 20] \
             /Resources << /Font << /F1 3 0 R >> >> /Length {} >>\nstream\n{header}\nendstream",
            header.len() + 1
        ),
    ];
    for i in 0..PAGES {
        let content = format!(
            "q 1 0 0 1 72 760 cm /H Do Q BT /F1 12 Tf 72 700 Td (Page {i} body text number {}) Tj ET",
            i * 7
        );
        objects.push(format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {} 0 R \
             /Resources << /Font << /F1 3 0 R >> /XObject << /H 4 0 R >> >> >>",
            6 + 2 * i
        ));
        objects.push(format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len() + 1));
    }
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    let n = objects.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

fn read(doc: &PdfDocument, page: usize) -> (String, usize) {
    let text = doc.extract_text(page).expect("text");
    let chars = doc.extract_chars(page).expect("chars").len();
    (text, chars)
}

#[test]
fn test_threads_sharing_a_document_read_what_one_thread_reads() {
    let bytes = document();
    let serial = PdfDocument::from_bytes(bytes.clone()).expect("open");
    let want: Vec<(String, usize)> = (0..PAGES).map(|i| read(&serial, i)).collect();
    assert!(want[3].0.contains("SHARED HEADER") && want[3].0.contains("Page 3 body"));

    for round in 0..3 {
        let doc = PdfDocument::from_bytes(bytes.clone()).expect("open");
        let next = AtomicUsize::new(0);
        let got: Vec<(usize, (String, usize))> = std::thread::scope(|scope| {
            let workers: Vec<_> = (0..8)
                .map(|_| {
                    scope.spawn(|| {
                        let mut out = Vec::new();
                        loop {
                            let i = next.fetch_add(1, Ordering::Relaxed);
                            if i >= PAGES {
                                break;
                            }
                            out.push((i, read(&doc, i)));
                        }
                        out
                    })
                })
                .collect();
            workers
                .into_iter()
                .flat_map(|w| w.join().expect("worker"))
                .collect()
        });
        assert_eq!(got.len(), PAGES);
        for (i, page) in got {
            assert_eq!(page, want[i], "round {round}, page {i}");
        }
    }
}
