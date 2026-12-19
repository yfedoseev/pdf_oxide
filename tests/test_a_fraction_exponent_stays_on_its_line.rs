//! An exponent set as a small fraction stays on the line it belongs to.
//!
//! LaTeX sets `2^{(D-2)/2}` as a 9.96 pt `2` with a 4.98 pt fraction beside
//! it: the numerator `D−2` 6.7 pt above the line, the denominator `2` on it.
//! The row snapping keeps all of it on the line's row — the numerator's top
//! edge agrees with the line's to 1.7 pt, and a run half the line's height is
//! still of comparable height — so the text sort put the pieces in place, left
//! to right. The text assembler then broke the line at each piece: it measured
//! every seam by the two runs' own positions, and 6.7 pt is more than its
//! same-line threshold for a 4.98 pt run beside a 9.96 pt one. The line came
//! out as `2` / `D - 2` / `2 , labeled by …`. Two runs the rows put on one
//! line are one line.

mod common;

use common::one_page;
use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    one_page(
        "BT /F1 9.96 Tf 1 0 0 1 90 530 Tm (One can classify the inequivalent spinor representation as follows.) Tj ET \
         BT /F1 9.96 Tf 1 0 0 1 90 510 Tm (There are two inequivalent real spinor representations, of real dimension) Tj ET \
         BT /F1 9.96 Tf 1 0 0 1 114.2 486.34 Tm (2) Tj ET \
         BT /F1 4.98 Tf 1 0 0 1 120.5 493.06 Tm (D) Tj ET \
         BT /F1 4.98 Tf 1 0 0 1 125.9 486.34 Tm (2) Tj ET \
         BT /F1 4.98 Tf 1 0 0 1 126.1 493.06 Tm (-) Tj ET \
         BT /F1 4.98 Tf 1 0 0 1 131.5 493.06 Tm (2) Tj ET \
         BT /F1 9.96 Tf 1 0 0 1 136.6 486.34 Tm (, labeled by the eigenvalue being 1 or -1;) Tj ET \
         BT /F1 9.96 Tf 1 0 0 1 90 460 Tm (There is a unique spinor representation, which is real.) Tj ET",
    )
}

#[test]
fn test_a_fraction_exponent_stays_on_its_line() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let text = doc.extract_text(0).expect("text");
    let line = text
        .lines()
        .find(|l| l.contains("labeled by"))
        .unwrap_or_else(|| panic!("no line: {text:?}"));
    assert!(
        line.starts_with('2') && line.contains('D'),
        "the exponent broke its line: {text:?}"
    );
}
