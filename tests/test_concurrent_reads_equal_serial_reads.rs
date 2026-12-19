//! Concurrent reads of one shared document equal serial reads, on every
//! surface and under every runtime a caller is likely to use.
//!
//! `PdfDocument` is `Send + Sync`, and callers share one across a thread pool,
//! rayon, an async runtime's blocking pool, or a binding's single native
//! handle. Crashing is not the only failure: two defects returned wrong
//! content with no error — another page's text and a page index naming
//! a different page depending on which thread's walk answered. So each
//! surface here is compared, page by page, with a serial read.
//!
//! The fixture carries every hazard those defects needed: uncompressed objects
//! and a form XObject per page, more than 64 pages so the bulk page-tree walk
//! runs, a page-tree kid that does not load, a form large enough to be read
//! region by region, and form fonts whose name only some pages define
//! at page level.

mod common;

use common::{obj, write_xref};
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

const PAGES: usize = 90;
const THREADS: usize = 8;

fn fixture() -> Vec<u8> {
    // Objects: 1 catalog, 2 root, 3 left subtree, 4 right subtree, 5 Courier,
    // then per page k: page 10+4k, content 11+4k, form 12+4k, form font 13+4k.
    let left = 6; // /Count claimed by the left subtree; one kid does not load.
    let ids = |k: usize| (10 + 4 * k, 11 + 4 * k, 12 + 4 * k, 13 + 4 * k);
    let mut buf = b"%PDF-1.4\n".to_vec();
    let mut off = vec![0usize; 10 + 4 * PAGES];
    obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    obj(
        &mut buf,
        &mut off,
        2,
        &format!("<< /Type /Pages /Kids [3 0 R 4 0 R] /Count {} >>", PAGES + 1),
    );
    let refs = |ks: std::ops::Range<usize>| {
        ks.map(|k| format!("{} 0 R", ids(k).0))
            .collect::<Vec<_>>()
            .join(" ")
    };
    obj(
        &mut buf,
        &mut off,
        3,
        &format!(
            "<< /Type /Pages /Parent 2 0 R /Kids [{} 99999 0 R] /Count {left} >>",
            refs(0..left - 1)
        ),
    );
    obj(
        &mut buf,
        &mut off,
        4,
        &format!(
            "<< /Type /Pages /Parent 2 0 R /Kids [{}] /Count {} >>",
            refs(left - 1..PAGES),
            PAGES - (left - 1)
        ),
    );
    obj(
        &mut buf,
        &mut off,
        5,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Courier /Encoding /WinAnsiEncoding >>",
    );
    for k in 0..PAGES {
        let (page, content, form, font) = ids(k);
        let parent = if k < left - 1 { 3 } else { 4 };
        // Even pages define /F1 at page level; odd pages do not.
        let page_font = if k % 2 == 0 {
            "/Font << /F1 5 0 R >> "
        } else {
            ""
        };
        obj(
            &mut buf,
            &mut off,
            page,
            &format!(
                "<< /Type /Page /Parent {parent} 0 R /MediaBox [0 0 400 400] \
                 /Resources << {page_font}/XObject << /Fm0 {form} 0 R >> >> \
                 /Contents {content} 0 R >>"
            ),
        );
        let mut text = String::from("q 0.8 0 0 0.8 0 0 cm /Fm0 Do Q\n");
        if k % 2 == 0 {
            text.push_str(&format!("BT /F1 10 Tf 20 360 Td (Header of page {k}) Tj ET\n"));
        }
        raw_stream(&mut buf, &mut off, content, "", text.as_bytes());
        let mut body = format!(
            "q\nBT /F1 11 Tf 30 200 Td (Page {k} body WWW 10) Tj ET\n\
             BT /F1 11 Tf 30 180 Td (Second line of page {k}) Tj ET\n"
        );
        if k == 40 {
            // One figure-sized form, read region by region.
            body.push_str(&"0 0 m 1 1 l S\n".repeat(300 * 1024 / 14));
        }
        body.push_str("Q\n");
        raw_stream(
            &mut buf,
            &mut off,
            form,
            &format!(
                "/Type /XObject /Subtype /Form /BBox [0 0 400 400] \
                 /Resources << /Font << /F1 {font} 0 R >> >> "
            ),
            body.as_bytes(),
        );
        obj(
            &mut buf,
            &mut off,
            font,
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
        );
    }
    write_xref(&mut buf, &off);
    buf
}

fn raw_stream(buf: &mut Vec<u8>, off: &mut [usize], id: usize, dict: &str, data: &[u8]) {
    off[id] = buf.len();
    buf.extend_from_slice(
        format!("{id} 0 obj\n<< {dict}/Length {} >>\nstream\n", data.len()).as_bytes(),
    );
    buf.extend_from_slice(data);
    buf.extend_from_slice(b"\nendstream\nendobj\n");
}

#[derive(Clone, Copy, Debug)]
enum Surface {
    Chars,
    Spans,
    Text,
    Markdown,
    Html,
    #[cfg(feature = "rendering")]
    Render,
}

const SURFACES: &[Surface] = &[
    Surface::Chars,
    Surface::Spans,
    Surface::Text,
    Surface::Markdown,
    Surface::Html,
    #[cfg(feature = "rendering")]
    Surface::Render,
];

/// One page on one surface, reduced to a comparable string.
fn read(doc: &PdfDocument, surface: Surface, page: usize) -> String {
    let opts = ConversionOptions::default();
    let out = match surface {
        Surface::Chars => doc.extract_chars(page).map(|cs| {
            cs.iter()
                .map(|c| format!("{}@{:.2},{:.2}+{:.2}", c.char, c.bbox.x, c.bbox.y, c.bbox.width))
                .collect::<Vec<_>>()
                .join(" ")
        }),
        Surface::Spans => doc.extract_spans(page).map(|ss| {
            ss.iter()
                .map(|s| format!("{:?}@{:.2},{:.2}", s.text, s.bbox.x, s.bbox.y))
                .collect::<Vec<_>>()
                .join(" ")
        }),
        Surface::Text => doc.extract_text(page),
        Surface::Markdown => doc.to_markdown(page, &opts),
        Surface::Html => doc.to_html(page, &opts),
        #[cfg(feature = "rendering")]
        Surface::Render => {
            let mut renderer = pdf_oxide::rendering::PageRenderer::new(
                pdf_oxide::rendering::RenderOptions::default(),
            );
            renderer.render_page(doc, page).map(|img| {
                use std::hash::{Hash, Hasher};
                let mut h = std::collections::hash_map::DefaultHasher::new();
                img.data.hash(&mut h);
                format!("{}x{} {:016x}", img.width, img.height, h.finish())
            })
        },
    };
    out.unwrap_or_else(|e| format!("error: {e}"))
}

fn serial(bytes: &[u8], surface: Surface) -> Vec<String> {
    let doc = PdfDocument::from_bytes(bytes.to_vec()).expect("open");
    let n = doc.page_count().expect("page count");
    (0..n).map(|i| read(&doc, surface, i)).collect()
}

fn assert_same(runtime: &str, surface: Surface, want: &[String], got: Vec<(usize, String)>) {
    assert_eq!(got.len(), want.len(), "{runtime} {surface:?}: pages read");
    let differ: Vec<usize> = got
        .iter()
        .filter(|(i, s)| *s != want[*i])
        .map(|(i, _)| *i)
        .collect();
    assert!(
        differ.is_empty(),
        "{runtime} {surface:?}: {} of {} pages differ from the serial read, first {:?}",
        differ.len(),
        want.len(),
        &differ[..differ.len().min(10)]
    );
}

#[test]
fn test_threads_sharing_a_document_read_what_one_thread_reads() {
    let bytes = fixture();
    for &surface in SURFACES {
        let want = serial(&bytes, surface);
        let doc = PdfDocument::from_bytes(bytes.clone()).expect("open");
        let next = AtomicUsize::new(0);
        let got: Vec<(usize, String)> = std::thread::scope(|scope| {
            let workers: Vec<_> = (0..THREADS)
                .map(|_| {
                    scope.spawn(|| {
                        let mut out = Vec::new();
                        loop {
                            let i = next.fetch_add(1, Ordering::Relaxed);
                            if i >= want.len() {
                                break out;
                            }
                            out.push((i, read(&doc, surface, i)));
                        }
                    })
                })
                .collect();
            workers
                .into_iter()
                .flat_map(|w| w.join().expect("worker"))
                .collect()
        });
        assert_same("std::thread", surface, &want, got);
    }
}

#[test]
fn test_reading_pages_in_reverse_reads_what_reading_them_in_order_reads() {
    let bytes = fixture();
    for &surface in SURFACES {
        let want = serial(&bytes, surface);
        let doc = PdfDocument::from_bytes(bytes.clone()).expect("open");
        let got: Vec<(usize, String)> = (0..want.len())
            .rev()
            .map(|i| (i, read(&doc, surface, i)))
            .collect();
        assert_same("reverse order", surface, &want, got);
    }
}

#[cfg(feature = "parallel")]
#[test]
fn test_rayon_over_one_document_reads_what_one_thread_reads() {
    use rayon::prelude::*;
    let bytes = fixture();
    for &surface in SURFACES {
        let want = serial(&bytes, surface);
        let doc = PdfDocument::from_bytes(bytes.clone()).expect("open");
        let got: Vec<(usize, String)> = (0..want.len())
            .into_par_iter()
            .map(|i| (i, read(&doc, surface, i)))
            .collect();
        assert_same("rayon", surface, &want, got);
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn test_tokio_blocking_pool_sharing_a_document_reads_what_one_thread_reads() {
    let bytes = fixture();
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(4)
        .max_blocking_threads(THREADS)
        .build()
        .expect("runtime");
    for &surface in SURFACES {
        let want = serial(&bytes, surface);
        let doc = Arc::new(PdfDocument::from_bytes(bytes.clone()).expect("open"));
        let got: Vec<(usize, String)> = runtime.block_on(async {
            let tasks: Vec<_> = (0..want.len())
                .map(|i| {
                    let doc = Arc::clone(&doc);
                    tokio::task::spawn_blocking(move || (i, read(&doc, surface, i)))
                })
                .collect();
            let mut out = Vec::with_capacity(tasks.len());
            for t in tasks {
                out.push(t.await.expect("task"));
            }
            out
        });
        assert_same("tokio spawn_blocking", surface, &want, got);
    }
}
