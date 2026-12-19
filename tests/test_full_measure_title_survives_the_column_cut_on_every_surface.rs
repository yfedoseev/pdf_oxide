//! A full-measure heading above two columns belongs to neither column, and
//! every surface has to agree about that.
//!
//! ISO 32000-1:2008 specifies no reading order for an untagged page, so column
//! assignment is our heuristic and its correctness is judged by what the page
//! draws. §14.8.2.3.1 (`docs/spec/pdf.md`:37219) assigns page content order to
//! "the conforming writer", which is the other party to this file. What the
//! page draws here is one line: a title whose glyphs run from the left margin
//! to the right, set one run per word because that is how LaTeX and many
//! typesetters emit centred headings. Cutting the page into columns first
//! puts the title's left words in the left column and its right words in the
//! right, and the right half then surfaces after the whole left column's body
//! — dozens of lines below the title it belongs to.
//!
//! `coalesce_gutter_crossing_runs` stitches such a line back into one span
//! before the column cut can see it, and a fix wired it into `to_markdown`
//! and `to_html`. **`extract_text` has its own assembly cascade and was never
//! given it**, so the two surfaces disagreed about the same page.
//!
//! On a two-column paper whose title is one line from margin to margin in
//! word runs, `to_markdown` read the title on its first line while
//! `extract_text` read the title's left words first and its right words
//! dozens of lines further down.
//!
//! That was first filed as a *loss* — "no ordering fix recovers a discarded
//! run". It is not loss: a character-conservation check over the page shows
//! every letter of the title present in `extract_text`'s output, the only
//! absences being hyphens closed by de-hyphenation. The run was misplaced,
//! and an ordering fix is exactly what recovers it.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::document::PdfDocument;

/// A two-column page with a full-measure title above it, set one run per
/// word.
///
/// Geometry chosen so the page is unambiguously two-column — line starts at
/// x=54 and x=318 — and so the title straddles the midline: its words run
/// from x=60 to ~572, across the gutter between the two columns.
fn two_column_page_with_full_measure_title() -> Vec<u8> {
    let mut content = String::new();

    // The title: six words, each its own show operator, positioned by the
    // advance so consecutive words are separated by one Helvetica word space
    // at this size (0.278 em = 5.00 pt at 18 pt) and no space glyph is
    // drawn. Positions are computed from the AFM widths rather than guessed:
    // the run builder requires a NON-NEGATIVE seam gap, so words that
    // overlapped would model the column-abut case this rule is narrowed
    // against instead of the continuation case under test.
    //
    // An 18 pt title from a 60 pt left margin.
    const TITLE: [(&str, f64); 9] = [
        ("Alpha", 60.00),
        ("Bravo", 111.03),
        ("Delta", 163.05),
        ("Gamma", 210.07),
        ("Kappa", 279.08),
        ("Sigma", 336.12),
        ("Omega", 392.14),
        ("Theta", 456.16),
        ("Lambda", 507.19),
    ];
    const ADV: [f64; 9] = [
        46.03, 47.02, 42.01, 64.01, 52.04, 51.01, 59.02, 46.03, 65.03,
    ];
    for (i, (word, x)) in TITLE.iter().enumerate() {
        content.push_str(&format!("BT /F1 18 Tf {x:.2} 696 Td ({word}) Tj ET\n"));
        // The word space is drawn as its own show operator, which is what
        // such a title does: it carries ` ` spans between its words.
        // A blank span has no weight or slope, so every pairwise style
        // comparison across one of them disagrees unless the run builder
        // treats it as transparent — the mechanism a fix addressed, and the
        // reason a fixture without these spans models a different page.
        if i + 1 < TITLE.len() {
            content.push_str(&format!("BT /F1 18 Tf {:.2} 696 Td ( ) Tj ET\n", x + ADV[i]));
        }
    }

    // An ACM-style two-column body: left column at x=53.8, right at x=318,
    // eight lines each. Enough lines that the column detector has a bimodal
    // line-start distribution to find, which is what makes this a column-cut
    // test rather than a single-column one.
    for row in 0..8 {
        let y = 650 - row * 12;
        content.push_str(&format!(
            "BT /F1 9 Tf 53.8 {y} Td (left column body line {row} of the paper) Tj ET\n"
        ));
        content.push_str(&format!(
            "BT /F1 9 Tf 318 {y} Td (right column body line {row} of the paper) Tj ET\n"
        ));
    }

    let content = content.into_bytes();
    let mut objs: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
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

/// Collapse runs of whitespace so the assertion is about word order rather
/// than about each surface's spacing. §14.8.2.5 "Identifying Word Breaks"
/// (`docs/spec/pdf.md`:37461) is the clause that leaves that to the reader.
fn squash(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[test]
fn test_extract_text_keeps_the_title_together() {
    let doc =
        PdfDocument::from_bytes(two_column_page_with_full_measure_title()).expect("open fixture");
    let text = doc.extract_text(0).expect("extract_text");
    let squashed = squash(&text);
    assert!(
        squashed.contains("Alpha Bravo Delta Gamma Kappa Sigma Omega Theta Lambda"),
        "the title is one line the page draws from margin to margin; the column cut \
         must not bucket its words into different columns.\nGot: {squashed:?}"
    );
}

#[test]
fn test_converters_keep_it_together_too() {
    // Already fixed these two, so this is the arm that says the
    // fixture models the right shape: if markdown lost the title as well,
    // the fixture would be exercising something other than the column cut.
    let doc =
        PdfDocument::from_bytes(two_column_page_with_full_measure_title()).expect("open fixture");
    let opts = ConversionOptions::default();
    for (name, out) in [
        ("to_markdown", doc.to_markdown(0, &opts).expect("md")),
        ("to_html", doc.to_html(0, &opts).expect("html")),
    ] {
        let squashed = squash(&out);
        assert!(
            squashed.contains("Alpha Bravo Delta Gamma Kappa Sigma Omega Theta Lambda"),
            "{name} must keep the full-measure title together.\nGot: {squashed:?}"
        );
    }
}

#[test]
fn test_body_still_reads_column_by_column() {
    // The control, and the one that stops the fix being "give up on columns".
    // A two-column body must still read down the left column before the
    // right, so the title stitch cannot have been bought by disabling the
    // column cut it runs before.
    let doc =
        PdfDocument::from_bytes(two_column_page_with_full_measure_title()).expect("open fixture");
    let text = squash(&doc.extract_text(0).expect("extract_text"));
    let left_last = text
        .find("left column body line 7")
        .expect("left column present");
    let right_first = text
        .find("right column body line 0")
        .expect("right column present");
    assert!(
        left_last < right_first,
        "the left column's last line must precede the right column's first — the page \
         is still two columns below the title.\nGot: {text:?}"
    );
}
