//! Content a table already renders is not emitted a second time as prose.
//!
//! ISO 32000-1:2008 does not govern this: it has no Markdown output model and
//! no rule for inferring a table from geometry — its only table concept is a
//! declared `/Table` structure element (§14.8.4.3.4, `docs/spec/pdf.md`:37805),
//! which an untagged page does not have. The invariant here is the converter's
//! own: **each drawn glyph is emitted once.**
//!
//! Markdown's orphan-recovery pass asks "will the table already show this
//! span?" by comparing whitespace-stripped strings. It compared against the
//! *rendered markdown*, and a row's `|` delimiters are not whitespace, so they
//! survived the squash:
//!
//! ```text
//! span    EditedbyFoxitPDFEditor
//! table   |Edited|byFoxit|PDFEditor|
//! ```
//!
//! The span is not a substring, so it is declared an orphan and re-emitted in
//! full below the table it is already inside. **Every flow span the detector
//! splits across two or more cells is an orphan by construction**, so the
//! defect fires on exactly the pages where the detector is most active. On
//! `colorspace.pdf` the entire three-line page came out twice — once as a
//! table, once as a paragraph — in a 226-byte file.
//!
//! `to_html` already compares against the cell texts, bounded to one row, and
//! has done since the same defect was fixed there; a regression test pins it —
//! and asserts `to_html` only. This converter kept an older copy of the guard.
//! The fix ports the row-bounded comparison and moves the shared span walk into
//! `converters::cell_plain_text`, so there is one implementation instead of two
//! that already drifted once.
//!
//! Bounding to a **row** is what keeps the fix from over-suppressing: cells of
//! one row are adjacent on the page, so a span running across them is the same
//! content, while a span whose glyphs are only found by running across the
//! whole table is not — matching that would let any coincidental occurrence of
//! a short orphan's glyphs anywhere in the table swallow it, and the span would
//! stay lost. `test_span_absent_from_the_table_is_still_recovered` is that half.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::document::PdfDocument;

/// A page of `rows`, each drawn as ONE show string whose wide internal gaps
/// give the detector its columns.
///
/// One string per row is what makes this fixture reproduce: the flow span then
/// straddles every cell the detector cuts it into, which is the precondition
/// the defect needs. Drawing each cell as its own `Tj` produces spans that each
/// sit inside one cell and never trip the guard.
fn page_of_rows(rows: &[&str]) -> Vec<u8> {
    let mut content = String::new();
    for (i, row) in rows.iter().enumerate() {
        let y = 700 - i * 24;
        content.push_str(&format!("BT /F1 11 Tf 60 {y} Td ({row}) Tj ET\n"));
    }
    build(content.into_bytes())
}

fn build(content: Vec<u8>) -> Vec<u8> {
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

/// The reported page's shape: three rows, three columns, wide gutters.
const ROWS: [&str; 3] = [
    "Edited          by Foxit          PDF Editor",
    "Copyright          \\(c\\) by          Foxit Software",
    "For          Evaluation          Only.",
];

fn markdown_of(rows: &[&str]) -> String {
    let doc = PdfDocument::from_bytes(page_of_rows(rows)).expect("open fixture");
    doc.to_markdown(0, &ConversionOptions::default())
        .expect("to_markdown")
}

/// Occurrences of `needle` in `haystack`, ignoring whitespace and the `|` and
/// `-` characters markdown uses to draw a table — so one logical appearance is
/// counted once whether it was rendered as a row or as a paragraph.
fn appearances(haystack: &str, needle: &str) -> usize {
    let strip = |s: &str| -> String {
        s.chars()
            .filter(|c| !c.is_whitespace() && *c != '|' && *c != '-')
            .collect()
    };
    strip(haystack).matches(&strip(needle)).count()
}

#[test]
fn test_row_content_is_emitted_once() {
    let md = markdown_of(&ROWS);
    for row in ["EditedbyFoxitPDFEditor", "ForEvaluationOnly."] {
        let n = appearances(&md, row);
        assert!(
            n <= 1,
            "{row:?} appears {n} times; a span the detector split across cells is \
             rendered by the table and must not be recovered as prose too.\n\n{md}"
        );
    }
}

#[test]
fn test_no_content_is_lost() {
    // The half that stops the fix being "suppress everything". Every word must
    // survive somewhere in the output, table or prose.
    let md = markdown_of(&ROWS);
    for word in [
        "Edited",
        "Foxit",
        "Editor",
        "Copyright",
        "Software",
        "For",
        "Evaluation",
        "Only",
    ] {
        assert!(md.contains(word), "{word:?} was lost entirely.\n\n{md}");
    }
}

#[test]
fn test_span_absent_from_the_table_is_still_recovered() {
    // **The counter-case, and the reason the comparison is bounded to a row.**
    // A caption below the grid shares no row with it, so it is a genuine orphan
    // and must still be emitted. A guard that compared against the whole table
    // concatenated — or that suppressed anything whose glyphs occur anywhere —
    // would swallow it.
    let mut rows: Vec<&str> = ROWS.to_vec();
    rows.push("Table 1: a caption that belongs to no row above");
    let md = markdown_of(&rows);
    assert!(
        md.contains("caption that belongs to no row"),
        "a span the table does not render must still reach the output.\n\n{md}"
    );
}
