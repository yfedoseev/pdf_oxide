//! An uncoloured tiling pattern is a stencil the current colour pours through.
//!
//! ISO 32000-1:2008 §8.7.3.3 (`docs/spec/pdf.md:12650`) and Table 65's
//! `/PaintType` entry (`:12405`): a `PaintType 2` cell *"shall not specify any
//! colour information … the content stream describes a stencil through which
//! the current colour shall be poured"*. The colour comes from the operands
//! given to `scn` before the pattern name — `0 0 1 /P0 scn` is blue.
//!
//! One test file paints such a pattern grey where the file says blue, and
//! another renders its magenta lattice as a flat pale-pink block. **The
//! reference engines cannot arbitrate the first file** — they disagree widely
//! on its tone — so the file settles it and not a vote.
//!
//! Two things must hold and only together do they mean anything: the ink must
//! be the operand colour, and it must **vary across the fill**. A pattern
//! collapsed to a flat wash of the right average would satisfy the first
//! alone.
//!
//! The `PaintType 1` counter-case is the guard the issue calls important: a
//! coloured cell carries its own colour and must ignore `scn` entirely. The
//! two paint types must not converge.
#![cfg(feature = "rendering")]

use pdf_oxide::document::PdfDocument;
use pdf_oxide::rendering::{render_page, RenderOptions};

/// A page filling `0 0 100 100` with a tiling pattern.
///
/// `paint_type` selects the cell's kind; `cell` is its content stream; `scn`
/// is the operand list placed before the pattern name.
fn page(paint_type: u8, cell: &str, scn: &str) -> Vec<u8> {
    let cell = cell.as_bytes().to_vec();
    let pattern = format!(
        "<< /Type /Pattern /PatternType 1 /PaintType {paint_type} /TilingType 1 \
         /BBox [0 0 10 10] /XStep 10 /YStep 10 /Resources << >> /Length {} >>\nstream\n",
        cell.len()
    );
    let content = format!("/CS0 cs {scn} scn 0 0 100 100 re f").into_bytes();
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
           /Resources << /Pattern << /P0 5 0 R >> \
           /ColorSpace << /CS0 [/Pattern /DeviceRGB] >> >> >>"
            .to_vec(),
        [
            format!("<< /Length {} >>\nstream\n", content.len()).into_bytes(),
            content,
            b"\nendstream".to_vec(),
        ]
        .concat(),
        [pattern.into_bytes(), cell, b"\nendstream".to_vec()].concat(),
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

/// Every distinct RGB in the render, with counts, plus how many pixels differ
/// from the most common one.
fn colours(pdf: &[u8]) -> (Vec<([u8; 3], usize)>, usize) {
    let doc = PdfDocument::from_bytes(pdf.to_vec()).expect("fixture parses");
    let mut opts = RenderOptions::default();
    opts.dpi = 72;
    let img = render_page(&doc, 0, &opts).expect("renders");
    let px = image::load_from_memory(&img.data)
        .expect("PNG decodes")
        .to_rgba8();
    let mut counts: std::collections::HashMap<[u8; 3], usize> = std::collections::HashMap::new();
    for p in px.pixels() {
        if p[3] == 0 {
            continue;
        }
        // Quantise so antialiasing does not shatter the histogram.
        let q = |v: u8| (v / 32) * 32;
        *counts.entry([q(p[0]), q(p[1]), q(p[2])]).or_default() += 1;
    }
    let mut v: Vec<_> = counts.into_iter().collect();
    v.sort_by_key(|(_, n)| std::cmp::Reverse(*n));
    let total: usize = v.iter().map(|(_, n)| *n).sum();
    let others = total - v.first().map(|(_, n)| *n).unwrap_or(0);
    (v, others)
}

/// A quarter-cell square, drawn with no colour operator of its own — the
/// stencil the spec describes.
const STENCIL_CELL: &str = "0 0 5 5 re f";

/// The premise: the fixture paints, and it paints more than one colour. A
/// blank page or a solid wash would make every assertion below vacuous.
#[test]
fn test_fixture_tiles_rather_than_washing() {
    let (hist, others) = colours(&page(2, STENCIL_CELL, "0 0 1 /P0"));
    assert!(hist.len() >= 2, "expected tiling, got one flat colour: {hist:?}");
    assert!(
        others > 500,
        "the cell covers a quarter of each tile, so a large minority of pixels \
         must differ from the majority; got {others}"
    );
}

/// **The defect.** The ink is the `scn` operand colour, not grey.
#[test]
fn test_uncoloured_cell_takes_the_scn_colour() {
    let (hist, _) = colours(&page(2, STENCIL_CELL, "0 0 1 /P0"));
    // The inked colour is the non-white one.
    let ink = hist
        .iter()
        .find(|([r, g, b], _)| !(*r > 200 && *g > 200 && *b > 200))
        .unwrap_or_else(|| panic!("no inked colour at all: {hist:?}"));
    let [r, g, b] = ink.0;
    assert!(
        b > 128 && r < 96 && g < 96,
        "`0 0 1 scn` is blue, so the stencil must pour blue; got rgb({r},{g},{b}) \
         from {hist:?}"
    );
}

/// The same cell with red operands must pour red — the colour comes from the
/// operands each time, not from a constant.
#[test]
fn test_different_scn_colour_gives_a_different_ink() {
    let (hist, _) = colours(&page(2, STENCIL_CELL, "1 0 0 /P0"));
    let ink = hist
        .iter()
        .find(|([r, g, b], _)| !(*r > 200 && *g > 200 && *b > 200))
        .unwrap_or_else(|| panic!("no inked colour: {hist:?}"));
    let [r, g, b] = ink.0;
    assert!(
        r > 128 && g < 96 && b < 96,
        "`1 0 0 scn` is red; got rgb({r},{g},{b}) from {hist:?}"
    );
}

/// **The guard.** A coloured (`PaintType 1`) cell carries its own colour and
/// must ignore the operands entirely. The two paint types must not converge:
/// a fix that always poured the `scn` colour would pass everything above and
/// fail this.
#[test]
fn test_coloured_cell_ignores_the_scn_operands() {
    // The cell paints itself green; the operands say blue and must be ignored.
    let (hist, _) = colours(&page(1, "0 1 0 rg 0 0 5 5 re f", "0 0 1 /P0"));
    let ink = hist
        .iter()
        .find(|([r, g, b], _)| !(*r > 200 && *g > 200 && *b > 200))
        .unwrap_or_else(|| panic!("no inked colour: {hist:?}"));
    let [r, g, b] = ink.0;
    assert!(
        g > 128 && r < 96 && b < 96,
        "a PaintType 1 cell keeps its own green; got rgb({r},{g},{b}) from {hist:?}"
    );
}
