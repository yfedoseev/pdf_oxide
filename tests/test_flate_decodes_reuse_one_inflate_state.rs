//! Decoding many small Flate streams reuses one inflate state: a decode
//! allocates its output, not a fresh decompressor with its 32 KB window and
//! input buffer.
//!
//! A book drawn from tens of thousands of small form XObjects decodes each
//! of them once; a decoder built per stream made two blocks of about 32 KB
//! for every decode, whatever the stream's size (ISO 32000-1:2008 §7.4.4
//! takes the zlib format as it is; nothing in it needs a new state per
//! stream). Ten thousand streams of a few dozen bytes each are decoded here,
//! and the blocks of 16 KiB or more allocated during the decoding are
//! counted: a few at most, for the one state the thread keeps, not one or
//! two per stream.
//!
//! A second test reads the same 600 lines twice, each line one word at the
//! same place, drawn from small Flate form XObjects: 60 forms of ten lines,
//! then 600 forms of one line. The text and its runs are the same, so the
//! lists that grow with them grow alike; ten times the forms must not cost
//! ten times the large blocks.
//!
//! The allocator below counts the whole process, so the tests take a lock
//! and run one at a time.

use pdf_oxide::decoders::decode_stream;
use pdf_oxide::PdfDocument;
use std::sync::Mutex;

static SERIAL: Mutex<()> = Mutex::new(());
use std::alloc::{GlobalAlloc, Layout, System};
use std::io::Write;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

struct Counting;
static WATCHING: AtomicBool = AtomicBool::new(false);
static LARGE: AtomicUsize = AtomicUsize::new(0);
const LARGE_BYTES: usize = 16 * 1024;

fn note(size: usize) {
    if size >= LARGE_BYTES && WATCHING.load(Ordering::Relaxed) {
        LARGE.fetch_add(1, Ordering::Relaxed);
    }
}

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        note(layout.size());
        unsafe { System.alloc(layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        note(layout.size());
        unsafe { System.alloc_zeroed(layout) }
    }
    unsafe fn dealloc(&self, p: *mut u8, layout: Layout) {
        unsafe { System.dealloc(p, layout) }
    }
    unsafe fn realloc(&self, p: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        note(size);
        unsafe { System.realloc(p, layout, size) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

fn zlib(bytes: &[u8]) -> Vec<u8> {
    let mut e = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
    e.write_all(bytes).unwrap();
    e.finish().unwrap()
}

#[test]
fn test_ten_thousand_small_flate_streams_share_one_inflate_state() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    const STREAMS: usize = 10_000;
    let streams: Vec<(Vec<u8>, Vec<u8>)> = (0..STREAMS)
        .map(|i| {
            let plain = format!("q 1 0 0 1 {i} 0 cm BT /F1 9 Tf (cell {i}) Tj ET Q\n").into_bytes();
            (zlib(&plain), plain)
        })
        .collect();
    let filters = vec!["FlateDecode".to_string()];

    // One decode first, so a state kept for the thread is already built.
    assert_eq!(decode_stream(&streams[0].0, &filters).unwrap(), streams[0].1);

    LARGE.store(0, Ordering::Relaxed);
    WATCHING.store(true, Ordering::Relaxed);
    let mut decoded_bytes = 0usize;
    for (compressed, plain) in &streams {
        let out = decode_stream(compressed, &filters).unwrap();
        decoded_bytes += out.len();
        assert_eq!(&out, plain);
    }
    WATCHING.store(false, Ordering::Relaxed);
    let large = LARGE.load(Ordering::Relaxed);

    assert!(decoded_bytes > 0);
    assert!(
        large <= 4,
        "{large} blocks of 16 KiB or more were allocated to decode {STREAMS} streams of \
         under 100 bytes each: a decompressor is built per stream"
    );
}

/// A document of `pages` pages, each drawing `per_page` form XObjects whose
/// content is Flate-compressed and shows `words` lines of one word each in
/// Helvetica. Line `n` of a page (form `n / words`, its line `n % words`)
/// sits in column `n / 60`, row `n % 60`, however the lines are split into
/// forms.
fn pdf_of_small_forms(pages: usize, per_page: usize, words: usize) -> Vec<u8> {
    let mut objects: Vec<Vec<u8>> = Vec::new();
    let font = 3; // object numbers: 1 catalog, 2 pages, 3 font, then pages and forms
    let first_page = 4;
    let first_form = first_page + 2 * pages;
    objects.push(b"<< /Type /Catalog /Pages 2 0 R >>".to_vec());
    let kids: String = (0..pages)
        .map(|p| format!("{} 0 R ", first_page + 2 * p))
        .collect();
    objects.push(format!("<< /Type /Pages /Kids [{kids}] /Count {pages} >>").into_bytes());
    objects.push(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec());
    for p in 0..pages {
        let names: String = (0..per_page)
            .map(|k| format!("/Fm{k} {} 0 R ", first_form + p * per_page + k))
            .collect();
        objects.push(
            format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {} 0 R \
                 /Resources << /Font << /F1 {font} 0 R >> /XObject << {names}>> >> >>",
                first_page + 2 * p + 1
            )
            .into_bytes(),
        );
        let mut content = String::new();
        for k in 0..per_page {
            let first = k * words;
            let (x, y) = (36 + (first / 60) * 110, 760 - (first % 60) * 12);
            content.push_str(&format!("q 1 0 0 1 {x} {y} cm /Fm{k} Do Q\n"));
        }
        objects.push(
            format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()).into_bytes(),
        );
    }
    for p in 0..pages {
        for k in 0..per_page {
            let lines: String = (0..words)
                .map(|j| format!("(w{p}x{k}y{j}) Tj 0 -12 Td "))
                .collect();
            let body = zlib(format!("BT /F1 9 Tf 0 0 Td {lines}ET").as_bytes());
            let mut o = format!(
                "<< /Type /XObject /Subtype /Form /BBox [0 -120 100 12] /Filter /FlateDecode \
                 /Resources << /Font << /F1 {font} 0 R >> >> /Length {} >>\nstream\n",
                body.len()
            )
            .into_bytes();
            o.extend_from_slice(&body);
            o.extend_from_slice(b"\nendstream");
            objects.push(o);
        }
    }
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        out.extend_from_slice(o);
        out.extend_from_slice(b"\nendobj\n");
    }
    let xref = out.len();
    out.extend_from_slice(
        format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1).as_bytes(),
    );
    for off in &offsets {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            objects.len() + 1
        )
        .as_bytes(),
    );
    out
}

/// Large blocks allocated while reading every page's text, and the text.
fn large_blocks_reading(pdf: &[u8]) -> (usize, String) {
    let doc = PdfDocument::from_bytes(pdf.to_vec()).unwrap();
    let pages = doc.page_count().unwrap();
    LARGE.store(0, Ordering::Relaxed);
    WATCHING.store(true, Ordering::Relaxed);
    let mut text = String::new();
    for p in 0..pages {
        text.push_str(&doc.extract_text(p).unwrap());
    }
    WATCHING.store(false, Ordering::Relaxed);
    (LARGE.load(Ordering::Relaxed), text)
}

#[test]
fn test_pages_of_many_small_flate_forms_do_not_build_a_decoder_per_form() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    // Two pages each, under the per-page limit on form decodes; 600 words
    // either way.
    let (few, few_text) = large_blocks_reading(&pdf_of_small_forms(2, 30, 10));
    let (many, many_text) = large_blocks_reading(&pdf_of_small_forms(2, 300, 1));
    assert!(few_text.contains("w0x0y0") && few_text.contains("w1x29y9"), "{few_text}");
    assert!(many_text.contains("w0x0y0") && many_text.contains("w1x299y0"));
    assert!(
        many <= few + 60,
        "600 words in 600 small Flate forms took {many} blocks of 16 KiB or more where \
         the same words in 60 forms took {few}: \
         each form's decode builds its own inflate state"
    );
}
