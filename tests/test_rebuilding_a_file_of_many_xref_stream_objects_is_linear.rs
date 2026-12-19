//! Rebuilding a file's cross-reference data costs time in proportion to the
//! file, however many `/Type /XRef` objects it holds.
//!
//! A rebuilt trailer reads each cross-reference stream's dictionary
//! (ISO 32000-1:2008 §7.5.8.2). Each such object was parsed from its header to
//! the end of the file, so an object whose stream never ends read the rest of
//! the file looking for `endstream`, once per object: quadratic in their
//! number. Each is now read no further than the next object's header.
//!
//! The test measures a ratio, as the other cost tests do: doubling the objects
//! doubles linear work and quadruples quadratic work, and a threshold of 3 sits
//! between them on any machine.

use pdf_oxide::PdfDocument;
mod common;

use common::cost::thread_cpu;

/// `n` cross-reference stream objects whose streams have no `endstream`, then
/// a `startxref` that points nowhere, so the table is rebuilt.
fn many_unended_xref_streams(n: usize) -> Vec<u8> {
    let mut pdf = b"%PDF-1.5\n1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n\
                    2 0 obj\n<< /Type /Pages /Kids [] /Count 0 >>\nendobj\n"
        .to_vec();
    let filler = [b'x'; 200];
    for i in 0..n {
        pdf.extend_from_slice(
            format!(
                "{} 0 obj\n<< /Type /XRef /Size 3 /W [1 1 1] /Length 99999999 >>\nstream\n",
                i + 3
            )
            .as_bytes(),
        );
        pdf.extend_from_slice(&filler);
        pdf.push(b'\n');
    }
    pdf.extend_from_slice(b"trailer\n<< /Size 3 /Root 1 0 R >>\nstartxref\n999999999\n%%EOF\n");
    pdf
}

fn open_time(n: usize) -> f64 {
    let pdf = many_unended_xref_streams(n);
    let start = thread_cpu();
    let _ = PdfDocument::from_bytes(pdf);
    thread_cpu().saturating_sub(start).as_secs_f64()
}

#[test]
fn test_rebuilding_a_file_of_many_xref_stream_objects_is_linear() {
    let n = 3000;
    // Warm up, then take the best of three for each size.
    let _ = open_time(n / 4);
    let best = |n: usize| (0..3).map(|_| open_time(n)).fold(f64::INFINITY, f64::min);
    let one = best(n);
    let two = best(2 * n);
    assert!(
        two < 3.0 * one.max(0.005),
        "doubling the objects took {:.1}x as long ({one:.3}s -> {two:.3}s): quadratic",
        two / one
    );
}
