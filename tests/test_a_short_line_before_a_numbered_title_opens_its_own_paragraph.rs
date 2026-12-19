//! A short line standing alone between gaps, with a numbered title below it,
//! is a paragraph of its own.
//!
//! A section title, a numbered subtitle and a body line set at one pitch read
//! as one paragraph (`電線関係 １．１ 絶縁電線関係…`), where the title is a line
//! of its own: it is short, it has space above it, and a numbered title
//! follows it.

mod common;

use common::scripts::{type0_page, Placed};
use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    let mut runs = Vec::new();
    // Body lines above, at a 14 pt pitch, as long as the measure.
    for k in 0..5 {
        runs.push(Placed {
            x: 72.0,
            y: 760.0 - 14.0 * k as f32,
            size: 10.0,
            text: "本文の行はここで終わりまで続きこの幅いっぱいに組まれている行です。".repeat(2),
        });
    }
    // A gap, then a short title, a numbered subtitle and a body line at the
    // same 14 pt pitch.
    runs.push(Placed {
        x: 72.0,
        y: 640.0,
        size: 10.0,
        text: "電線関係".into(),
    });
    runs.push(Placed {
        x: 72.0,
        y: 626.0,
        size: 10.0,
        text: "１．１ 絶縁電線関係".into(),
    });
    runs.push(Placed {
        x: 72.0,
        y: 612.0,
        size: 10.0,
        text: "ポリエチレン絶縁電線について説明する本文の最初の行です。".into(),
    });
    type0_page(&runs, false)
}

#[test]
fn test_a_short_line_before_a_numbered_title_opens_its_own_paragraph() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let md = doc.to_markdown(0, &Default::default()).unwrap();
    assert!(md.contains("電線関係"), "the title is missing: {md:?}");
    assert!(
        !md.contains("電線関係 １．１") && !md.contains("電線関係１．１"),
        "the title was merged into the line below it: {md:?}"
    );
}
