//! Runs the rows keep on one line, at different heights, stay separate words.
//!
//! The text assembler no longer breaks a line the rows put together, but the
//! break it used to insert between two runs set a line apart vertically was
//! also what separated them. Without it the runs were glued: a fraction
//! exponent `2^{(D-2)/2}` read `2D - 22`, and a figure's colorbar tick and the
//! axis tick 5.8 pt below it — chained onto one row through a second plot set
//! 2.4 pt lower — read as one number, `2.540` for `2.5` and `40`. Two runs
//! whose baselines are a line apart are two pieces, not one word.

mod common;

use common::one_page;
use pdf_oxide::PdfDocument;

/// `2^{(D-2)/2}` at the positions a LaTeX page sets it: the numerator 6.7 pt
/// above the line, the denominator on it.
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
fn test_pieces_at_different_heights_are_not_one_word() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let text = doc.extract_text(0).expect("text");
    let tokens: Vec<&str> = text.split_whitespace().collect();
    for glued in ["2D", "22"] {
        assert!(
            !tokens.contains(&glued),
            "pieces at different heights glued into {glued:?}: {text:?}"
        );
    }
}
