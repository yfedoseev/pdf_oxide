//! Finding where each text region of a large content stream starts costs
//! time in proportion to the stream, however densely its text operators are
//! packed.
//!
//! Above 256 KiB the text extractor prescans the stream for text regions and
//! looks back from each `BT` and `Do` for the `q` that encloses it. That
//! look-back covers a window of a few kilobytes, so a stream of `BT` every
//! few bytes read each byte once per `BT` whose window covers it — thousands
//! of times. The same dense text is measured above that size and below it
//! (where no prescan runs): read once, the prescanned stream costs about two
//! and a half times three unscanned thirds of it; reread at every `BT`, it
//! cost about nineteen times.
//!
//! ISO 32000-1:2008 §9.4.1 (text objects) and §8.4.2 (`q`/`Q` save and
//! restore the graphics state); nothing in locating a text object's
//! enclosing state needs the bytes before it read again for every object.

mod common;

use pdf_oxide::PdfDocument;
use std::time::Duration;

fn page(stream: &[u8]) -> Vec<u8> {
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R >>".to_vec(),
        [
            format!("<< /Length {} >>\nstream\n", stream.len()).as_bytes(),
            stream,
            b"\nendstream",
        ]
        .concat(),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(o);
        pdf.extend_from_slice(b"\nendobj\n");
    }
    let xref = pdf.len();
    pdf.extend_from_slice(b"xref\n0 5\n0000000000 65535 f \n");
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size 5 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

fn cost(stream: &[u8]) -> Duration {
    let doc = PdfDocument::from_bytes(page(stream)).expect("open");
    let start = common::cost::thread_cpu();
    let _ = doc.extract_text(0);
    common::cost::thread_cpu().saturating_sub(start)
}

/// The least of three measurements: the one least disturbed by the rest of the
/// machine.
fn least_cost(stream: &[u8]) -> Duration {
    (0..3).map(|_| cost(stream)).min().expect("three runs")
}

/// The same dense text measured above the size the prescan starts at and
/// below it: 600 KiB of `BT` every three bytes against three times 200 KiB of
/// it, which no prescan reads. A prescan that reads each byte once adds little;
/// one that rereads a window of kilobytes at every `BT` costs several times the
/// unscanned parse. The least of three runs of each is compared, so the bound
/// holds on a busy machine.
#[test]
fn test_a_stream_of_dense_text_operators_is_prescanned_in_linear_time() {
    const LARGE: usize = 600 * 1024;
    const SMALL: usize = 200 * 1024;
    let large = b"BT ".repeat(LARGE / 3);
    let small = b"BT ".repeat(SMALL / 3);
    let base = least_cost(&small) * 3;
    let took = least_cost(&large);
    let ratio = took.as_secs_f64() / base.as_secs_f64().max(1e-6);
    eprintln!(
        "3 x {} bytes {base:?}, {} bytes {took:?}, ratio {ratio:.1}",
        small.len(),
        large.len()
    );
    assert!(
        ratio < 6.0 || took < Duration::from_millis(500),
        "three unscanned streams of dense text operators took {base:?}, one prescanned \
         stream of their length {took:?}: ratio {ratio:.1}"
    );
}
