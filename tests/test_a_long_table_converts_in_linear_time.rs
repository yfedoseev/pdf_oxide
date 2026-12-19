//! A page with a long table converts to Markdown and HTML in time close to
//! proportional to its spans.
//!
//! The converters asked, for every span on the page, whether a table holds
//! it, by comparing it with every span the table holds, so a page with a table
//! of S_t spans among S spans cost O(S × S_t).
//!
//! The work is counted, not timed: the table members and rows examined to
//! tell which table holds each span. Eight times the rows is about eight times
//! indexed work and sixty-four times the pairwise test. The grid is ruled, so it is detected as a
//! table whatever the converter's settings.

#![cfg(feature = "test-support")]

mod common;

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

const COLUMNS: usize = 6;

/// Twenty lines of prose, then a ruled table of `rows` × 6 one-word cells.
fn page(rows: usize) -> Vec<u8> {
    let height = 300.0 + 14.0 * rows as f64;
    let mut content = String::from("0.5 w\n");
    for l in 0..20 {
        let y = height - 30.0 - 11.0 * l as f64;
        content.push_str(&format!(
            "BT /F1 9 Tf 20 {y} Td (A line of prose before the table, number {l}.) Tj ET\n"
        ));
    }
    let top = height - 280.0;
    for r in 0..rows {
        let y = top - 14.0 * (r + 1) as f64;
        for c in 0..COLUMNS {
            let x = 20.0 + 70.0 * c as f64;
            content.push_str(&format!("{x} {y} 70 14 re S\n"));
            content.push_str(&format!("BT /F1 8 Tf {} {} Td (r{r}c{c}) Tj ET\n", x + 4.0, y + 4.0));
        }
    }
    common::sized_page(&content, (460.0, height), "", "", &[])
}

fn cost(rows: usize, html: bool) -> usize {
    let doc = PdfDocument::from_bytes(page(rows)).expect("open");
    let options = ConversionOptions::default();
    pdf_oxide::work::reset();
    let out = if html {
        doc.to_html(0, &options).expect("html")
    } else {
        doc.to_markdown(0, &options).expect("markdown")
    };
    let spent = pdf_oxide::work::count(pdf_oxide::work::Work::TableMembers);
    let last = format!("r{}c{}", rows - 1, COLUMNS - 1);
    assert!(out.contains("r0c0") && out.contains(&last), "{out:.300}");
    spent
}

#[test]
fn test_a_table_of_eight_times_the_rows_converts_with_about_eight_times_the_work() {
    for html in [false, true] {
        let (small, large) = (cost(200, html), cost(1_600, html));
        assert!(small > 0, "the table tests are counted");
        assert!(
            large <= 11 * small,
            "{}: 200 rows examined {small}, 1,600 examined {large}: {:.1}x",
            if html { "HTML" } else { "Markdown" },
            large as f64 / small as f64
        );
    }
}
