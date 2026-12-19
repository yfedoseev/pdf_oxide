//! A page of thousands of separate one-glyph vertical items among thousands of
//! horizontal runs is split into its regions and extracted in bounded time.

mod common;

use common::scripts::type0_page_from_stream;
use pdf_oxide::PdfDocument;

#[test]
fn test_five_thousand_vertical_items_and_five_thousand_runs_extract_in_bounded_time() {
    // Two-point type on an eight-point lattice: an item, then a run beside it.
    let mut s = String::new();
    let mut items = 0;
    'fill: for row in 0..80 {
        for col in 0..70 {
            if items == 5000 {
                break 'fill;
            }
            let (x, y) = (10 + 8 * col, 20 + 8 * row);
            s.push_str(&format!(
                "BT /F1 2 Tf 1 0 0 1 {x} {y} Tm \u{27E8}\u{4E00}\u{27E9} Tj ET\n\
                 BT /F2 2 Tf 1 0 0 1 {} {y} Tm (r) Tj ET\n",
                x + 4
            ));
            items += 1;
        }
    }
    let pdf = type0_page_from_stream(&s, true);
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let start = std::time::Instant::now();
        let text = PdfDocument::from_bytes(pdf)
            .unwrap()
            .extract_text(0)
            .unwrap();
        let _ = tx.send((start.elapsed(), text));
    });
    let (elapsed, text) = rx
        .recv_timeout(std::time::Duration::from_secs(120))
        .expect("the page extracts within two minutes");
    eprintln!("extracted in {elapsed:?}");
    assert!(text.contains('\u{4E00}') && text.contains('r'), "both modes are read");
}
