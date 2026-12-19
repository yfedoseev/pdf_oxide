//! `PdfDocument` is `Send + Sync`: pages read from one shared document on
//! several threads must come back exactly as a single-threaded read returns
//! them.
//!
//! An uncompressed object was read in two lock scopes on the document's shared
//! cursor — header, then body — and the body read resumed wherever the cursor
//! was. A form-XObject subtype peek on another thread moves that cursor without
//! taking the load lock, so a peek landing between the two scopes had the
//! object's body read from the XObject's bytes: the page came back with nothing,
//! a fragment, or another page's text, and no error.

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::PdfDocument;
use std::sync::atomic::{AtomicUsize, Ordering};

const PAGES: usize = 200;
const THREADS: usize = 8;
const ROUNDS: usize = 12;

/// Each page shows several lines of its own text and draws its own form
/// XObject, so every page both loads an uncompressed content stream and asks
/// whether an unseen XObject is a form.
fn document() -> Vec<u8> {
    let per_page = 3;
    let mut buf = b"%PDF-1.4\n".to_vec();
    let mut off = vec![0usize; 4 + per_page * PAGES];
    obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    let kids: Vec<String> = (0..PAGES)
        .map(|i| format!("{} 0 R", 4 + per_page * i))
        .collect();
    obj(
        &mut buf,
        &mut off,
        2,
        &format!("<< /Type /Pages /Kids [{}] /Count {PAGES} >>", kids.join(" ")),
    );
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
    );
    for i in 0..PAGES {
        let (page, content, form) = (4 + per_page * i, 5 + per_page * i, 6 + per_page * i);
        obj(
            &mut buf,
            &mut off,
            page,
            &format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
                 /Resources << /Font << /F1 3 0 R >> /XObject << /Fm0 {form} 0 R >> >> \
                 /Contents {content} 0 R >>"
            ),
        );
        let mut text = String::new();
        for line in 0..12 {
            text.push_str(&format!(
                "BT /F1 11 Tf 72 {} Td (Page {i} line {line} of its own text) Tj ET\n",
                700 - 14 * line
            ));
        }
        text.push_str("q 1 0 0 1 72 200 cm /Fm0 Do Q\n");
        stream(&mut buf, &mut off, content, text.as_bytes());
        let form_body = format!("BT /F1 9 Tf 0 0 Td (Form of page {i}) Tj ET");
        off[form] = buf.len();
        buf.extend_from_slice(
            format!(
                "{form} 0 obj\n<< /Resources << /Font << /F1 3 0 R >> >> /BBox [0 0 300 40] \
                 /Subtype /Form /Type /XObject /Length {} >>\nstream\n{form_body}\nendstream\nendobj\n",
                form_body.len()
            )
            .as_bytes(),
        );
    }
    write_xref(&mut buf, &off);
    buf
}

#[test]
fn test_concurrent_page_reads_match_serial_reads() {
    let bytes = document();
    let serial: Vec<String> = {
        let doc = PdfDocument::from_bytes(bytes.clone()).expect("open");
        (0..PAGES)
            .map(|i| doc.extract_text(i).expect("serial read"))
            .collect()
    };
    for (i, text) in serial.iter().enumerate() {
        assert!(text.contains(&format!("Page {i} line 11")), "page {i}: {text:?}");
    }
    for round in 0..ROUNDS {
        let doc = PdfDocument::from_bytes(bytes.clone()).expect("open");
        let next = AtomicUsize::new(0);
        let read: Vec<(usize, String)> = std::thread::scope(|scope| {
            let workers: Vec<_> = (0..THREADS)
                .map(|_| {
                    scope.spawn(|| {
                        let mut out = Vec::new();
                        loop {
                            let i = next.fetch_add(1, Ordering::Relaxed);
                            if i >= PAGES {
                                break out;
                            }
                            out.push((i, doc.extract_text(i).unwrap_or_default()));
                        }
                    })
                })
                .collect();
            workers
                .into_iter()
                .flat_map(|w| w.join().expect("worker"))
                .collect()
        });
        let wrong: Vec<usize> = read
            .iter()
            .filter(|(i, text)| *text != serial[*i])
            .map(|(i, _)| *i)
            .collect();
        assert!(
            wrong.is_empty(),
            "round {round}: {} of {PAGES} pages read concurrently differ from the serial \
             read, first {:?}",
            wrong.len(),
            &wrong[..wrong.len().min(10)]
        );
    }
}
