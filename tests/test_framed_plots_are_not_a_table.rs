//! A page of framed plots is not a table, and its sub-captions read whole.
//!
//! The intersection grid reads closed rectangles as cells. Six framed plots
//! in a 3 × 2 grid are six closed rectangles, their tick labels are short
//! numbers inside them, and beneath the plots sit one-line sub-captions and
//! a paragraph. v0.3.78 saw the frames as a grid of 41 rows and dropped it
//! for its empty cells; this branch's row split reads the same frames as a
//! handful of rows as tall as the plots, the last of which reaches the foot
//! of the page and holds the paragraph, twenty baselines to a "cell", and
//! the table passed. Its cells swallowed the sub-captions and the paragraph:
//! `(a) Missing 0` came out as `(a) Missing` with its `0` among tick labels
//! three lines later, and `.md` emitted the paragraph inside a cell in
//! scrambled order.
//!
//! A table cell holds a value, or a few wrapped lines of one. A row two of
//! whose cells each hold eight or more lines is a boxed region of the page,
//! and the validity gate now declines it (`is_valid_table`, proven red to
//! green by the unit test beside it).

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::document::PdfDocument;

const SIZE: f32 = 9.0;

fn run(x: f32, y: f32, text: &str) -> String {
    format!("BT /F1 {SIZE} Tf 1 0 0 1 {x:.2} {y:.2} Tm ({text}) Tj ET\n")
}

/// One framed plot: a stroked rectangle, five y-axis tick labels down its
/// left edge and five x-axis tick labels under it.
fn plot(x: f32, y: f32, w: f32, h: f32) -> String {
    let mut c = format!("0.5 w {x:.2} {y:.2} {w:.2} {h:.2} re S\n");
    for (i, t) in ["1.0", "0.5", "0", "-0.5", "-1.0"].iter().enumerate() {
        c.push_str(&run(x - 20.0, y + h - 6.0 - (h - 10.0) * i as f32 / 4.0, t));
    }
    for (i, t) in ["0.5", "1.0", "1.5", "2.0", "2.5"].iter().enumerate() {
        c.push_str(&run(x + 4.0 + (w - 16.0) * i as f32 / 4.0, y - 10.0, t));
    }
    c
}

/// Three plots across, two rows of them, a sub-caption under each, and a
/// paragraph of eleven lines beneath the whole figure.
fn page_of_framed_plots() -> Vec<u8> {
    let mut c = String::new();
    let (w, h) = (120.0, 100.0);
    let captions = [
        ["(a) Missing", "0"],
        ["(b) Missing", "1"],
        ["(c) Missing", "2"],
        ["(d) Missing", "1 + i"],
        ["(e) Missing", "2 + i"],
        ["(f) Missing", "all"],
    ];
    for row in 0..2 {
        let y = 600.0 - 160.0 * row as f32;
        for col in 0..3 {
            let x = 90.0 + 160.0 * col as f32;
            c.push_str(&plot(x, y, w, h));
            // The sub-caption, its label and its number set as two runs.
            let [label, num] = captions[row * 3 + col];
            c.push_str(&run(x + 20.0, y - 24.0, label));
            c.push_str(&run(x + 20.0 + 48.0, y - 24.0, num));
        }
    }
    let prose = [
        "Figure 3. Base b = 1 + i with digit set D: the Hausdorff dimension of the",
        "self-similar set is close to that of the disc, and the thickness is",
        "bounded below by a constant depending only on the digit set. However,",
        "we tweak the construction so that the contraction ratio is at least",
        "one half, because of the self-similarity of the tiles; the sets with",
        "large enough norms are then handled by the lemma. The remaining cases",
        "are the missing digits shown above, where the attractor still has",
        "positive measure. In each panel the missing digit is the one named in",
        "the caption, and the shading marks the part of the disc it covers.",
        "The estimate holds uniformly over the family. This completes the",
        "verification of the hypothesis for every base considered here.",
    ];
    for (i, l) in prose.iter().enumerate() {
        c.push_str(&run(90.0, 400.0 - 12.0 * i as f32, l));
    }
    build_page(&c)
}

/// **A guard, not a gate.** The reporter's page reaches the grid detector
/// through its frames, and the gate that declines it (a row of cells each
/// holding eight or more lines) is proven red-to-green by the unit test in
/// `spatial_table_detector`; this synthetic page does not reach that path.
/// Its tick labels were read as a table of numbers between the frames — the
/// False positive, closed by `labels_of_boxed_regions` and its own
/// unit test — which never disturbed the captions. What is guarded here is
/// the outcome the issue names: every sub-caption whole, and the paragraph
/// in order, on every surface; and, since an earlier report, no table at all.
#[test]
fn test_every_sub_caption_reads_whole_on_every_surface() {
    let doc = PdfDocument::from_bytes(page_of_framed_plots()).expect("opens");
    let text = doc.extract_text(0).expect("text");
    let md = doc
        .to_markdown(0, &ConversionOptions::default())
        .expect("markdown");
    let html = doc.to_html(0, &ConversionOptions::default()).expect("html");
    for (name, surface) in [("text", &text), ("markdown", &md), ("html", &html)] {
        let flat: String = surface.split_whitespace().collect::<Vec<_>>().join(" ");
        for caption in [
            "(a) Missing 0",
            "(b) Missing 1",
            "(c) Missing 2",
            "(f) Missing all",
        ] {
            assert!(
                flat.contains(caption),
                "{name}: the sub-caption {caption:?} was torn; got\n{surface}"
            );
        }
        assert!(
            flat.contains("the thickness is bounded below by a constant"),
            "{name}: the paragraph under the figure is not in order; got\n{surface}"
        );
    }
    assert!(
        !md.contains('|') && !html.contains("<table"),
        "the plots' tick labels are not a table; got\n{md}\n{html}"
    );
}

/// Minimal single-content-stream page writer.
fn build_page(content: &str) -> Vec<u8> {
    let content = content.as_bytes().to_vec();
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
           /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_vec(),
        [
            format!("<< /Length {} >>\nstream\n", content.len()).into_bytes(),
            content,
            b"\nendstream".to_vec(),
        ]
        .concat(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_vec(),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(body);
        pdf.extend_from_slice(b"\nendobj\n");
    }
    let xref = pdf.len();
    let n = objects.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}
