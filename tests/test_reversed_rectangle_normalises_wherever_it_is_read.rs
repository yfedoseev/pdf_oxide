//! Every rectangle read from a file is normalised, not just the page boxes.
//!
//! ISO 32000-1:2008 §7.9.5 (`docs/spec/pdf.md:6443`):
//!
//! > Although rectangles are conventionally specified by their lower-left and
//! > upper-right corners, it is acceptable to specify any two diagonally
//! > opposite corners. Applications that process PDF should be prepared to
//! > normalize such rectangles in situations where specific corners are
//! > required.
//!
//! Found this at `/MediaBox`, where a reversed box gave a negative width
//! and `Pixmap::new` failed, so the page did not render at all. Fixing it there
//! is not the whole fix; the issue says so:
//!
//! > **Any box read from a file** (`/MediaBox`, `/CropBox`, `/BleedBox`,
//! > `/TrimBox`, `/ArtBox`, annotation `/Rect`) should go through the same
//! > constructor.
//!
//! `/MediaBox` and `/CropBox` were converted (`test_reversed_page_box_corners.rs`).
//! This file covers the four readers that were not, and each has a distinct
//! failure, none of which surfaces as an error:
//!
//! * `Annotation::rect` and `FormField::bounds` are `[f64; 4]` handed to callers
//!   verbatim, so a consumer computing `x2 - x0` gets a negative width from a
//!   perfectly legal file. Both are public API.
//! * The PDF/X validator compares boxes corner-by-corner, so a reversed
//!   `/TrimBox` fails `TrimBox ⊆ BleedBox` and is reported as
//!   `TrimBoxInvalid` — a **false** compliance error against a conforming file.
//! * PDF/A conversion synthesises a missing `/AP` by rendering the annotation's
//!   rect, and skips any rect whose computed width or height is `<= 0`. A
//!   reversed rect is therefore silently left without an appearance stream.
//!   That site is corrected too, but **there is deliberately no test for it
//!   here**: no PDF/A validator ever raises `ErrorCode::MissingAppearanceStream`,
//!   so `fix_annotation_appearance` is unreachable from `convert_to_pdf_a` and
//!   a test written against it would assert nothing while looking as though it
//!   did. That is a separate defect; the premise test that exposed it is the
//!   reason it is not being certified here.
//!
//! Each case is paired with the upright spelling of the *same* rectangle, which
//! must be unchanged, and the two containment tests are paired with a box that
//! is genuinely out of bounds and must still be reported — normalising must not
//! turn the check into one that always passes.

use pdf_oxide::compliance::{validate_pdf_x, PdfXLevel, XErrorCode};
use pdf_oxide::extractors::forms::FormExtractor;
use pdf_oxide::PdfDocument;

/// A one-page PDF carrying the given extra page-dictionary entries and, when
/// `annot` is non-empty, one annotation dictionary spelled exactly as given.
///
/// Built in code rather than checked in, so the *only* difference between a
/// reversed case and its control is the four numbers under test.
fn pdf_with(page_extra: &str, annot: &str, acroform: bool) -> Vec<u8> {
    let mut buf: Vec<u8> = Vec::new();
    let mut off = vec![0usize; 6];
    let obj = |buf: &mut Vec<u8>, off: &mut Vec<usize>, id: usize, body: String| {
        off[id] = buf.len();
        buf.extend_from_slice(format!("{id} 0 obj\n{body}\nendobj\n").as_bytes());
    };

    buf.extend_from_slice(b"%PDF-1.7\n%\xE2\xE3\xCF\xD3\n");
    let catalog = if acroform {
        "<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [5 0 R] >> >>".to_string()
    } else {
        "<< /Type /Catalog /Pages 2 0 R >>".to_string()
    };
    obj(&mut buf, &mut off, 1, catalog);
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string());
    let annots = if annot.is_empty() {
        ""
    } else {
        " /Annots [5 0 R]"
    };
    obj(
        &mut buf,
        &mut off,
        3,
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
             /Contents 4 0 R{page_extra}{annots} >>"
        ),
    );

    let content = b"0 0 1 rg 10 10 100 100 re f\n";
    off[4] = buf.len();
    buf.extend_from_slice(format!("4 0 obj\n<< /Length {} >>\nstream\n", content.len()).as_bytes());
    buf.extend_from_slice(content);
    buf.extend_from_slice(b"\nendstream\nendobj\n");

    let count = if annot.is_empty() {
        5
    } else {
        off[5] = buf.len();
        buf.extend_from_slice(format!("5 0 obj\n{annot}\nendobj\n").as_bytes());
        6
    };

    let xref = buf.len();
    buf.extend_from_slice(format!("xref\n0 {count}\n0000000000 65535 f \n").as_bytes());
    for id in 1..count {
        buf.extend_from_slice(format!("{:010} 00000 n \n", off[id]).as_bytes());
    }
    buf.extend_from_slice(
        format!("trailer\n<< /Size {count} /Root 1 0 R >>\nstartxref\n").as_bytes(),
    );
    buf.extend_from_slice(format!("{xref}\n%%EOF\n").as_bytes());
    buf
}

/// A `/Text` annotation whose `/Rect` is exactly the given array text.
fn pdf_with_annot_rect(rect: &str) -> Vec<u8> {
    pdf_with(
        "",
        &format!("<< /Type /Annot /Subtype /Text /Rect {rect} /Contents (note) >>"),
        false,
    )
}

/// A widget annotation for a single text field whose `/Rect` is as given.
fn pdf_with_widget_rect(rect: &str) -> Vec<u8> {
    pdf_with(
        "",
        &format!("<< /Type /Annot /Subtype /Widget /FT /Tx /T (name) /Rect {rect} >>"),
        true,
    )
}

/// The rectangle under test, on both diagonals. Same rectangle, two spellings.
const UPRIGHT: &str = "[100 200 300 400]";
const REVERSED: &str = "[300 400 100 200]";
const EXPECTED: [f64; 4] = [100.0, 200.0, 300.0, 400.0];

#[test]
fn test_reversed_annotation_rect_reports_the_same_corners_as_the_upright_one() {
    let doc = PdfDocument::from_bytes(pdf_with_annot_rect(REVERSED)).expect("parse");
    let annots = doc.get_annotations(0).expect("annotations");
    assert_eq!(annots.len(), 1, "the fixture has exactly one annotation");
    let rect = annots[0].rect.expect("the annotation has a /Rect");

    assert_eq!(
        rect,
        EXPECTED,
        "`/Rect {REVERSED}` is the other diagonal of `/Rect {UPRIGHT}` and \
         describes the same rectangle (§7.9.5). Handed back verbatim, a caller \
         computing `rect[2] - rect[0]` gets a width of {}.",
        rect[2] - rect[0]
    );
}

#[test]
fn test_upright_annotation_rect_is_left_exactly_as_written() {
    // The control. Normalising must be a no-op on the conventional spelling,
    // or it is not normalising — it is rewriting.
    let doc = PdfDocument::from_bytes(pdf_with_annot_rect(UPRIGHT)).expect("parse");
    let annots = doc.get_annotations(0).expect("annotations");
    assert_eq!(annots[0].rect, Some(EXPECTED));
}

#[test]
fn test_reversed_widget_rect_gives_the_same_field_bounds_as_the_upright_one() {
    let doc = PdfDocument::from_bytes(pdf_with_widget_rect(REVERSED)).expect("parse");
    let fields = FormExtractor::extract_fields(&doc).expect("extract fields");
    assert_eq!(fields.len(), 1, "the fixture has exactly one field");
    let bounds = fields[0].bounds.expect("the widget has a /Rect");

    assert_eq!(
        bounds, EXPECTED,
        "a form field's bounds are public API; a negative width here is a \
         negative width in every consumer that lays the field out"
    );
}

#[test]
fn test_upright_widget_rect_is_left_exactly_as_written() {
    let doc = PdfDocument::from_bytes(pdf_with_widget_rect(UPRIGHT)).expect("parse");
    let fields = FormExtractor::extract_fields(&doc).expect("extract fields");
    assert_eq!(fields[0].bounds, Some(EXPECTED));
}

/// Every PDF/X box error reported for page 1, by code.
fn pdf_x_box_errors(page_extra: &str) -> Vec<XErrorCode> {
    let bytes = pdf_with(page_extra, "", false);
    let doc = PdfDocument::from_bytes(bytes).expect("parse");
    let result = validate_pdf_x(&doc, PdfXLevel::X1a2003).expect("validate");
    result
        .errors
        .iter()
        .map(|e| e.code)
        .filter(|c| {
            matches!(
                c,
                XErrorCode::BleedBoxInvalid
                    | XErrorCode::TrimBoxInvalid
                    | XErrorCode::BoxesInconsistent
            )
        })
        .collect()
}

#[test]
fn test_reversed_trim_box_inside_its_bleed_box_is_not_a_compliance_error() {
    // /TrimBox [592 772 20 20] is the other diagonal of [20 20 592 772], which
    // sits inside /BleedBox [10 10 602 782], inside /MediaBox [0 0 612 792].
    // Compared corner-by-corner unnormalised, 592 > 602 fails and 772 > 782
    // fails, so the file is reported as non-conforming when it conforms.
    let errors = pdf_x_box_errors(" /BleedBox [10 10 602 782] /TrimBox [592 772 20 20]");
    assert!(
        errors.is_empty(),
        "a conforming file was reported non-conforming: {errors:?}. A false \
         compliance error is worse than a missed one — it sends someone to \
         repair a file that is already correct."
    );
}

#[test]
fn test_upright_spelling_of_that_trim_box_is_also_clean() {
    let errors = pdf_x_box_errors(" /BleedBox [10 10 602 782] /TrimBox [20 20 592 772]");
    assert!(errors.is_empty(), "{errors:?}");
}

#[test]
fn test_trim_box_genuinely_outside_its_bleed_box_is_still_reported() {
    // The negative control, and the reason normalising cannot be done by
    // widening the comparison: this box is out of bounds on either diagonal,
    // and the check must survive the fix.
    let errors = pdf_x_box_errors(" /BleedBox [10 10 100 100] /TrimBox [20 20 592 772]");
    assert!(
        errors.contains(&XErrorCode::TrimBoxInvalid),
        "a /TrimBox extending well beyond its /BleedBox must still be an \
         error; normalising the corners must not turn the containment check \
         into one that always passes. Got {errors:?}"
    );
}

#[test]
fn test_reversed_trim_box_genuinely_outside_its_bleed_box_is_still_reported() {
    // The same out-of-bounds box on the other diagonal. Both spellings must
    // reach the same verdict — that is the whole point of normalising.
    let errors = pdf_x_box_errors(" /BleedBox [10 10 100 100] /TrimBox [592 772 20 20]");
    assert!(errors.contains(&XErrorCode::TrimBoxInvalid), "got {errors:?}");
}
