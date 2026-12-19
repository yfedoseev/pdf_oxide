//! A render for print follows the print rules, a render for display the
//! display rules.
//!
//! Table 165: Print means "print the annotation when the page is printed";
//! clear, it is never printed, "regardless of whether it is displayed on the
//! screen". NoView means do not display it on screen, but it may still print.
//! §8.11.4.4 Table 102: an optional content group's /Usage /Print /PrintState
//! says whether it is on when printed. Every render used the screen rules.
//! pdf.js, pdfium and poppler take a print-or-display intent.
#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, ImageFormat, RenderIntent, RenderOptions};
use pdf_oxide::PdfDocument;

/// A 300x100 page with three 100x100 cells:
/// - left: a red square annotation with /F 0 (Print clear, NoView clear);
/// - middle: a green square annotation with /F 36 (Print + NoView);
/// - right: blue page content in a layer whose /Usage /Print /PrintState is
///   /OFF.
fn pdf() -> Vec<u8> {
    pdf_with(true)
}

/// The same page; `applied` says whether `/D /AS` names the layer for the
/// print event (Table 101): a usage dictionary alone switches nothing.
fn pdf_with(applied: bool) -> Vec<u8> {
    let applications = if applied {
        "/AS [<< /Event /Print /Category [/Print] /OCGs [9 0 R] >>]"
    } else {
        ""
    };
    let content = "/OC /L BDC 0 0 1 rg 200 0 100 100 re f EMC\n";
    let red = "1 0 0 rg 0 0 100 100 re f\n";
    let green = "0 1 0 rg 0 0 100 100 re f\n";
    let objects = [
        format!(
            "<< /Type /Catalog /Pages 2 0 R /OCProperties << /OCGs [9 0 R] /D << {applications} >> >> >>"
        ),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 100] /Contents 4 0 R \
         /Resources << /Properties << /L 9 0 R >> >> /Annots [5 0 R 6 0 R] >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}endstream", content.len()),
        "<< /Type /Annot /Subtype /Square /Rect [0 0 100 100] /F 0 /AP << /N 7 0 R >> >>"
            .to_string(),
        "<< /Type /Annot /Subtype /Square /Rect [100 0 200 100] /F 36 /AP << /N 8 0 R >> >>"
            .to_string(),
        format!(
            "<< /Type /XObject /Subtype /Form /BBox [0 0 100 100] /Length {} >>\nstream\n{red}endstream",
            red.len()
        ),
        format!(
            "<< /Type /XObject /Subtype /Form /BBox [0 0 100 100] /Length {} >>\nstream\n{green}endstream",
            green.len()
        ),
        "<< /Type /OCG /Name (Screen only) /Usage << /Print << /PrintState /OFF >> >> >>"
            .to_string(),
    ];
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = out.len();
    let n = objects.len() + 1;
    out.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    out
}

/// The colour at the centre of each of the three cells.
fn cells(intent: RenderIntent) -> [[u8; 3]; 3] {
    cells_of(pdf(), intent)
}

fn cells_of(pdf: Vec<u8>, intent: RenderIntent) -> [[u8; 3]; 3] {
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let mut opts = RenderOptions::default();
    opts.dpi = 72;
    opts.format = ImageFormat::RawRgba8;
    opts.intent = intent;
    let img = render_page(&doc, 0, &opts).unwrap();
    let px = |x: u32| {
        let at = ((50 * img.width + x) * 4) as usize;
        [img.data[at], img.data[at + 1], img.data[at + 2]]
    };
    [px(50), px(150), px(250)]
}

const WHITE: [u8; 3] = [255, 255, 255];

#[test]
fn test_a_display_render_follows_the_screen_rules() {
    let [left, middle, right] = cells(RenderIntent::Display);
    assert_eq!(left, [255, 0, 0], "Print clear still displays");
    assert_eq!(middle, WHITE, "NoView is not displayed");
    assert_eq!(right, [0, 0, 255], "a print-off layer is on screen");
}

#[test]
fn test_a_print_render_follows_the_print_rules() {
    let [left, middle, right] = cells(RenderIntent::Print);
    assert_eq!(left, WHITE, "Print clear is never printed");
    assert_eq!(middle, [0, 255, 0], "NoView with Print is printed");
    assert_eq!(right, WHITE, "/PrintState /OFF hides the layer in print");
}

#[test]
fn test_a_print_state_no_application_names_switches_nothing() {
    let [_, _, right] = cells_of(pdf_with(false), RenderIntent::Print);
    assert_eq!(right, [0, 0, 255], "without /D /AS the layer keeps its default state");
}
