//! A three-column page reads down each column in turn, not across the page.
//!
//! ISO 32000-1:2008 specifies no reading order for an UNTAGGED page, so this
//! is our heuristic and it is judged by what the page draws. The nearest
//! clause is §14.8.2.3.1 (`docs/spec/pdf.md`:37219), and it binds the other
//! party: "The conforming writer is responsible for establishing both an
//! appropriate page content order for each page and an appropriate logical
//! structure hierarchy for the entire document." A reader given a file whose
//! writer did neither has nothing to conform to. What a newspaper page draws is
//! three columns; reading it row-major interleaves them line by line and
//! produces sentences the document does not contain.
//!
//! From olmOCR-bench's `20_pg40_pg1.pdf`:
//!
//! ```text
//! imagery, this show includes work his Manchester photographs,
//! by Otto Dix, George Grosz, Albert ranging from black-and-white
//! ```
//!
//! Two listings fused row by row, and elsewhere on the same page three.
//!
//! **The cause is arity, not detection.** `is_multi_column_page` recognises
//! the page perfectly well — that is pinned by
//! `a_three_column_page_is_detected_as_multi_column` in `document.rs`. What
//! could not represent it was the reorder:
//! `reorder_column_major_with_bands(spans, gutter_x)` takes **one** gutter,
//! and both detectors feeding it return `Option<f32>`. A three-column page was
//! detected, found no single gutter, and fell through to the row-major
//! assembler.
//!
//! The N-column path added for this engages only when two or more gutters are
//! found, so a two-column page still goes through the single-gutter reorder
//! and cannot move.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::document::PdfDocument;

/// A page of `columns` columns, each with `rows` lines, whose text names its
/// own column and row so the reading order is legible in an assertion.
///
/// Geometry follows the reported newspaper page: three columns of real
/// measure separated by empty gutters well past the 30 pt minimum.
fn multi_column_page(columns: &[(f32, &str)], rows: usize) -> Vec<u8> {
    let mut content = String::new();
    for row in 0..rows {
        let y = 700 - row * 12;
        for (x, name) in columns {
            // Lines long enough to give each column a realistic measure —
            // roughly 125 pt at 8 pt. A column only a few words wide is not
            // what a column detector is looking at, and a fixture built that
            // way tests a different page from the one reported.
            content.push_str(&format!(
                "BT /F1 8 Tf {x} {y} Td ({name} line {row} of the column body) Tj ET\n"
            ));
        }
    }
    let content = content.into_bytes();

    let mut objs: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 760] /Contents 4 0 R \
          /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_vec(),
    ];
    let mut o4 = format!("<< /Length {} >>\nstream\n", content.len()).into_bytes();
    o4.extend_from_slice(&content);
    o4.extend_from_slice(b"\nendstream");
    objs.push(o4);
    objs.push(
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_vec(),
    );

    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offs = Vec::new();
    for (i, body) in objs.iter().enumerate() {
        offs.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
    }
    let xref = out.len();
    out.extend_from_slice(format!("xref\n0 {}\n", objs.len() + 1).as_bytes());
    out.extend_from_slice(b"0000000000 65535 f \n");
    for off in &offs {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{}\n%%EOF\n",
            objs.len() + 1,
            xref
        )
        .as_bytes(),
    );
    out
}

/// Three columns at x=40, 230 and 420, each ~125 pt wide, leaving empty
/// gutters of about 65 pt — the shape of the reported newspaper page.
const THREE: [(f32, &str); 3] = [(40.0, "alpha"), (230.0, "beta"), (420.0, "gamma")];
/// The two-column control, same measure, one 165 pt gutter.
const TWO: [(f32, &str); 2] = [(40.0, "alpha"), (330.0, "beta")];

fn text_of(columns: &[(f32, &str)], rows: usize) -> String {
    let doc = PdfDocument::from_bytes(multi_column_page(columns, rows)).expect("open fixture");
    doc.extract_text(0).expect("extract_text")
}

/// Index of the first occurrence of `needle`, or a failure naming what was
/// produced instead — a missing marker is a different defect from a
/// misordered one and the message has to say which happened.
fn at(text: &str, needle: &str) -> usize {
    text.find(needle)
        .unwrap_or_else(|| panic!("{needle:?} missing entirely from:\n{text}"))
}

#[test]
fn test_each_column_is_read_before_the_next_one_begins() {
    let text = text_of(&THREE, 20);
    let a_last = at(&text, "alpha line 19");
    let b_first = at(&text, "beta line 0");
    let b_last = at(&text, "beta line 19");
    let g_first = at(&text, "gamma line 0");

    assert!(
        a_last < b_first,
        "the whole first column must be read before the second begins — \
         `alpha line 19` at {a_last}, `beta line 0` at {b_first}.\n{text}"
    );
    assert!(
        b_last < g_first,
        "and the whole second before the third — `beta line 19` at {b_last}, \
         `gamma line 0` at {g_first}.\n{text}"
    );
}

#[test]
fn test_no_line_is_fused_across_a_gutter() {
    // The symptom as reported: two columns' lines joined into one. Row-major
    // assembly produces `alpha line 0 beta line 0`, which is the sentence the
    // document does not contain.
    let text = text_of(&THREE, 20);
    for fused in [
        "alpha line 0 beta",
        "beta line 0 gamma",
        "alpha line 5 beta",
    ] {
        assert!(
            !text.contains(fused),
            "{fused:?} fuses two columns into one line, which is the symptom this test guards against.\n{text}"
        );
    }
}

#[test]
fn test_two_column_page_still_reads_column_by_column() {
    // The control that matters most: the N-column path must not disturb the
    // two-column one, which several issues' worth of behaviour depends on.
    let text = text_of(&TWO, 20);
    let a_last = at(&text, "alpha line 19");
    let b_first = at(&text, "beta line 0");
    assert!(
        a_last < b_first,
        "a two-column page must still read column-major — `alpha line 19` at \
         {a_last}, `beta line 0` at {b_first}.\n{text}"
    );
}

#[test]
fn test_every_line_of_every_column_survives() {
    // Conservation, so a reorder that dropped a column could not satisfy the
    // ordering assertions by making one side empty.
    let text = text_of(&THREE, 20);
    for (_, name) in THREE {
        for row in 0..20 {
            let marker = format!("{name} line {row}");
            assert!(text.contains(&marker), "{marker:?} was lost.\n{text}");
        }
    }
}

#[test]
fn test_markdown_and_html_read_the_columns_in_the_same_order() {
    // The three surfaces have separate assembly cascades, and this page is
    // where they diverged: `extract_text` tries `topological_block_order`
    // first and reads the columns correctly, while the converters tried only
    // the two-column reorder — which resolves to a single `gutter_x`, finds
    // none on three columns, and declined — then fell through to a row-major
    // assembly. They emitted
    //
    //     alpha 0-4, beta 0-4, gamma 0-4, alpha 5-9, beta 5-9, ...
    //
    // column-major within five-row blocks, cycling.
    //
    // Same shape as an earlier report, where the fix lived on the converters and not on
    // the text surface. This is its mirror.
    let doc = PdfDocument::from_bytes(multi_column_page(&THREE, 20)).expect("open fixture");
    let opts = ConversionOptions::default();
    for (name, out) in [
        ("to_markdown", doc.to_markdown(0, &opts).expect("md")),
        ("to_html", doc.to_html(0, &opts).expect("html")),
    ] {
        let a_last = at(&out, "alpha line 19");
        let b_first = at(&out, "beta line 0");
        let b_last = at(&out, "beta line 19");
        let g_first = at(&out, "gamma line 0");
        assert!(
            a_last < b_first,
            "{name} must read the whole first column before the second.\n{out}"
        );
        assert!(
            b_last < g_first,
            "{name} must read the whole second column before the third.\n{out}"
        );
    }
}
