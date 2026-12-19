//! Four runs drawn from one origin, each turned a quarter further (a
//! pinwheel), two of them opening with a word space: a turned run's advances
//! run along its own direction (ISO 32000-1:2008 §9.4.4), so its opening
//! blank does not move where along the page's row it is read. The runs keep
//! their drawing order on every text surface: each first word before the
//! word it was drawn with.

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

const CONTENT: &[u8] = b"BT /F1 12 Tf \
0.70710678 -0.70710678 0.70710678 0.70710678 100 100 Tm (Morning,) Tj \
-0.70710678 -0.70710678 0.70710678 -0.70710678 100 100 Tm ( light!) Tj \
-0.70710678 0.70710678 -0.70710678 -0.70710678 100 100 Tm (Evening,) Tj \
0.70710678 0.70710678 -0.70710678 0.70710678 100 100 Tm ( shade!) Tj \
ET";

fn page() -> Vec<u8> {
    let mut buf = Vec::new();
    let mut off = vec![0usize; 6];
    buf.extend_from_slice(b"%PDF-1.4\n");
    obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
         /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>",
    );
    stream(&mut buf, &mut off, 4, CONTENT);
    obj(
        &mut buf,
        &mut off,
        5,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Times-Roman /Encoding /WinAnsiEncoding >>",
    );
    write_xref(&mut buf, &off);
    buf
}

#[test]
fn test_turned_runs_from_one_origin_read_in_drawing_order() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let text = doc.extract_text(0).expect("text");
    let at = |w: &str| text.find(w).unwrap_or_else(|| panic!("{w}: {text:?}"));
    assert!(
        at("Morning,") < at("light!") && at("light!") < at("Evening,"),
        "the first pair is read before the second: {text:?}"
    );
    assert!(at("Evening,") < at("shade!"), "{text:?}");
    // Markdown and HTML order turned runs by their own layout; every run is
    // there.
    let options = ConversionOptions::default();
    for (surface, out) in [
        ("markdown", doc.to_markdown(0, &options).expect("markdown")),
        ("html", doc.to_html(0, &options).expect("html")),
    ] {
        for w in ["Morning,", "light!", "Evening,", "shade!"] {
            assert!(out.contains(w), "{surface}: {w}: {out:?}");
        }
    }
}

/// The same pinwheel turned in quarter turns (0°, 90°, 180°, 270°): a
/// quarter-turned run's box lies along its advances, so its opening blank
/// places its ink as in an upright run, and every surface reads the runs in
/// drawing order.
const QUARTER: &[u8] = b"BT /F1 12 Tf \
1 0 0 1 100 100 Tm (Morning,) Tj \
0 1 -1 0 100 100 Tm ( light!\\r\\n) Tj \
-1 0 0 -1 100 100 Tm (Evening,) Tj \
0 -1 1 0 100 100 Tm ( shade!) Tj \
ET";

#[test]
fn test_quarter_turned_runs_from_one_origin_keep_the_upside_down_run_in_its_place() {
    let mut bytes = page();
    // Same length, so the cross-reference offsets still hold.
    let at = bytes
        .windows(CONTENT.len())
        .position(|w| w == CONTENT)
        .expect("content");
    let mut quarter = QUARTER.to_vec();
    quarter.resize(CONTENT.len(), b' ');
    bytes[at..at + CONTENT.len()].copy_from_slice(&quarter);
    let doc = PdfDocument::from_bytes(bytes).expect("open");
    let options = ConversionOptions::default();
    for (surface, out) in [
        ("text", doc.extract_text(0).expect("text")),
        ("markdown", doc.to_markdown(0, &options).expect("markdown")),
        ("html", doc.to_html(0, &options).expect("html")),
    ] {
        let at = |w: &str| {
            out.find(w)
                .unwrap_or_else(|| panic!("{surface}: {w}: {out:?}"))
        };
        // The upright run first; the upside-down run stays third, where
        // it is drawn, not after both quarter-turned runs.
        let mut places = [at("Morning,"), at("light!"), at("Evening,"), at("shade!")];
        let morning = places[0];
        let evening = places[2];
        places.sort_unstable();
        assert_eq!(places[0], morning, "{surface}: the upright run first: {out:?}");
        assert_eq!(places[2], evening, "{surface}: the upside-down run third: {out:?}");
        assert_eq!(out.matches("light!").count(), 1, "{surface}: {out:?}");
        assert_eq!(out.matches("shade!").count(), 1, "{surface}: {out:?}");
    }
}
