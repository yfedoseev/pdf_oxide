//! An `/ActualText` replacement must not put its sequence on a line of its own.
//!
//! `quick_start_guide.pdf` (pdfium suite) p0 is a Tagged PDF whose table of
//! contents tags each entry as several marked-content sequences on ONE
//! baseline — the title, a space, the dot leader, a final `.`, a space and the
//! page number — and gives each its own `/ActualText`. `extract_text` emitted
//!
//! ```text
//!  Different Views
//!  ................................
//! .
//!  2
//! ```
//!
//! severing every entry from its page number.
//!
//! The cause is in the emitter, not in the file. The two structure-order text
//! assemblers pushed a `'\n'` before every replacement that did not follow a
//! space:
//!
//! ```ignore
//! if !text.is_empty() && !text.ends_with(' ') && !text.ends_with('\n') {
//!     text.push('\n');
//! }
//! text.push_str(repl);
//! ```
//!
//! ISO 32000-1:2008 §14.9.4 makes `/ActualText` the text of the marked-content
//! sequence it replaces. It says nothing about lines, and a replacement carries
//! no geometry of its own — so the separator has to come from the glyphs being
//! replaced, which is what the glyph path already does with
//! `line_separation_y`. The two sites that rewrite a span's `text` in place
//! never had this problem, precisely because they leave the geometry attached.

use pdf_oxide::document::PdfDocument;

/// A Tagged PDF whose three marked-content sequences sit on one baseline at
/// x=60, 160 and 300, each wrapped in its own `/Span` structure element
/// carrying `/ActualText`.
///
/// **The `/ActualText` has to be on the structure elements, not on the `BDC`
/// property dictionaries.** A marked-content-scope replacement is applied by
/// rewriting the span's own `text`, which keeps its geometry and so never
/// reached the code under test — the first version of this fixture put it there
/// and passed on baseline.
fn tagged_toc_line_with_actualtext() -> Vec<u8> {
    let content = "BT /F1 12 Tf\n\
        /Span <</MCID 0>> BDC 1 0 0 1 60 700 Tm (Different Views) Tj EMC\n\
        /Span <</MCID 1>> BDC 1 0 0 1 160 700 Tm (....................) Tj EMC\n\
        /Span <</MCID 2>> BDC 1 0 0 1 300 700 Tm (2) Tj EMC\n\
        ET\n";
    build(&[
        b"<< /Type /Catalog /Pages 2 0 R /StructTreeRoot 6 0 R \
           /MarkInfo << /Marked true >> >>"
            .to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /StructParents 0 \
           /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{content}endstream", content.len()).into_bytes(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec(),
        b"<< /Type /StructTreeRoot /K [7 0 R] /ParentTree 9 0 R /ParentTreeNextKey 1 >>".to_vec(),
        b"<< /Type /StructElem /S /Document /P 6 0 R /K [8 0 R] >>".to_vec(),
        b"<< /Type /StructElem /S /P /P 7 0 R /Pg 3 0 R /K [10 0 R 11 0 R 12 0 R] >>".to_vec(),
        b"<< /Nums [0 [10 0 R 11 0 R 12 0 R]] >>".to_vec(),
        b"<< /Type /StructElem /S /Span /P 8 0 R /Pg 3 0 R /K [0] \
           /ActualText (Different Views) >>"
            .to_vec(),
        b"<< /Type /StructElem /S /Span /P 8 0 R /Pg 3 0 R /K [1] /ActualText (...) >>".to_vec(),
        b"<< /Type /StructElem /S /Span /P 8 0 R /Pg 3 0 R /K [2] /ActualText (2) >>".to_vec(),
    ])
}

fn build(objs: &[Vec<u8>]) -> Vec<u8> {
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

fn page_text() -> String {
    let doc = PdfDocument::from_bytes(tagged_toc_line_with_actualtext()).expect("open fixture");
    doc.extract_text(0).expect("extract")
}

#[test]
fn test_one_baseline_is_one_line() {
    let text = page_text();
    // Premise: all three replacements must be present, or "they are on one
    // line" is satisfied by output that lost two of them.
    for want in ["Different Views", "...", "2"] {
        assert!(
            text.contains(want),
            "premise: {want:?} missing from the output.\nGot:\n{text:?}"
        );
    }
    let line = text
        .lines()
        .find(|l| l.contains("Different Views"))
        .expect("the entry must be somewhere");
    assert!(
        line.contains("2"),
        "the entry was severed from its page number: three marked-content \
         sequences on one baseline (y=700) were emitted on separate lines \
        .\nLine: {line:?}\nFull output:\n{text:?}"
    );
}

#[test]
fn test_replacements_keep_their_order_and_spacing() {
    // The separator between two replacements is now decided by the geometry of
    // the runs they stand in for, so a real gap becomes a space — not nothing,
    // and not a line break.
    let text = page_text();
    assert!(
        text.contains("Different Views ... 2"),
        "expected the three replacements separated as their glyphs are \
         (x=60, 160, 300 on one baseline).\nGot:\n{text:?}"
    );
}
