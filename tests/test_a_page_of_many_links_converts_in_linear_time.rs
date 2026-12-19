//! A page with many link or markup annotations converts in time close to
//! proportional to its spans and annotations.
//!
//! The link and markup passes tested every span against every annotation's
//! region (§12.5.6.5 `/Link`, §12.5.6.10 text markup), and cut the spans a
//! region covers by removing and inserting them in the page's list one at a
//! time, so a page of N spans and K annotations cost O(N × K) plus O(N) per
//! cut.
//!
//! A reference list of K lines, each with an annotation over part of its
//! line. The work is counted, not timed: the regions examined for the page's
//! runs, and the paragraph text read to strip its markup (HTML tests the end
//! of the paragraph it builds at every line). Eight times the lines is about
//! eight times linear work and sixty-four times quadratic work.

#![cfg(feature = "test-support")]

mod common;

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// `lines` lines `Entry i: see the source.`, each with a `/Link` to a URI (or
/// a `/Highlight`) over its first word.
fn page(lines: usize, links: bool) -> Vec<u8> {
    let height = 60.0 + 10.0 * lines as f64;
    let mut content = String::new();
    let mut annots = Vec::new();
    for i in 0..lines {
        let y = height - 30.0 - 10.0 * i as f64;
        content.push_str(&format!("BT /F1 8 Tf 40 {y} Td (Entry{i}: see the source.) Tj ET\n"));
        let rect = format!("[39 {} 80 {}]", y - 2.0, y + 7.0);
        annots.push(if links {
            format!(
                "<< /Type /Annot /Subtype /Link /Rect {rect} /Border [0 0 0] \
                 /A << /S /URI /URI (https://example.org/{i}) >> >>"
            )
        } else {
            format!(
                "<< /Type /Annot /Subtype /Highlight /Rect {rect} \
                 /QuadPoints [39 {top} 80 {top} 39 {bottom} 80 {bottom}] /C [1 1 0] >>",
                top = y + 7.0,
                bottom = y - 2.0
            )
        });
    }
    let refs: String = (0..lines).map(|i| format!("{} 0 R ", 6 + i)).collect();
    common::sized_page(&content, (400.0, height), &format!("/Annots [{refs}]"), "", &annots)
}

fn cost(lines: usize, links: bool) -> (usize, usize) {
    let doc = PdfDocument::from_bytes(page(lines, links)).expect("open");
    let options = ConversionOptions::default();
    pdf_oxide::work::reset();
    let out = if links {
        doc.to_html(0, &options).expect("html")
    } else {
        doc.to_markdown(0, &options).expect("markdown")
    };
    let spent = (
        pdf_oxide::work::count(pdf_oxide::work::Work::RegionTests),
        pdf_oxide::work::count(pdf_oxide::work::Work::ParagraphChars),
    );
    if links {
        assert_eq!(out.matches("https://example.org/").count(), lines, "every link is kept");
    }
    assert!(out.contains(&format!("Entry{}", lines - 1)), "{out:.300}");
    spent
}

#[test]
fn test_eight_times_the_annotated_lines_convert_with_about_eight_times_the_work() {
    for links in [true, false] {
        let (small, large) = (cost(320, links), cost(2_560, links));
        let what = if links { "links" } else { "highlights" };
        assert!(small.0 > 0, "{what}: the region tests are counted");
        assert!(
            large.0 <= 9 * small.0,
            "{what}: 320 lines tested {} regions, 2,560 tested {}",
            small.0,
            large.0
        );
        assert!(
            large.1 <= 9 * small.1.max(1),
            "{what}: 320 lines read {} paragraph characters, 2,560 read {}",
            small.1,
            large.1
        );
    }
}
