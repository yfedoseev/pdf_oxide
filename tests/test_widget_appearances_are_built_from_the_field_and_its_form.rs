//! A widget's appearance is built from its field and the interactive form
//! when the file asks for that or carries none.
//!
//! ISO 32000-1:2008 §12.7.3.3: for a field whose value is not known until
//! viewing time, "the conforming reader shall construct an appearance stream
//! dynamically" from `/DA`, `/DR`, `/Q` and `/V`; that applies to text fields
//! and to choice fields. Table 218: `/NeedAppearances true` asks the reader to
//! construct the appearance streams of every widget, so an appearance a file
//! carries is stale and not what the page shows. Table 218 also gives `/DA`
//! and `/Q` document-wide defaults for fields that leave them out, and `/DR`
//! holds the fonts a `/DA` names.
//!
//! The page is 200 x 100 with white paper and one widget over the band at PDF
//! y 10..40; every dark pixel there is the field's text.

#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

/// A one-page PDF whose interactive form carries `form` entries besides
/// `/Fields`, the widget as object 4 and `extra` objects numbered from 5 on.
fn file(form: &str, widget: &str, extra: &[&str]) -> Vec<u8> {
    let mut objects = vec![
        format!("<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [4 0 R] {form} >> >>"),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 100] /Annots [4 0 R] >>".to_string(),
        format!("<< /Type /Annot /Subtype /Widget /Rect [10 10 190 40] {widget} >>"),
    ];
    objects.extend(extra.iter().map(|s| s.to_string()));
    let mut pdf: Vec<u8> = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, obj) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{obj}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    pdf.extend_from_slice(
        format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1).as_bytes(),
    );
    for off in offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            objects.len() + 1
        )
        .as_bytes(),
    );
    pdf
}

/// An appearance stream that paints nothing: what a file whose values were
/// changed without rebuilding the appearances carries.
const EMPTY_APPEARANCE: &str = "<< /Type /XObject /Subtype /Form /BBox [0 0 180 30] /Length 0 >>\n\
                                stream\n\nendstream";

fn render(pdf: Vec<u8>) -> image::RgbImage {
    let doc = PdfDocument::from_bytes(pdf).expect("open");
    let mut opts = RenderOptions::default();
    opts.dpi = 72;
    let png = render_page(&doc, 0, &opts).expect("render").data;
    image::load_from_memory(&png)
        .expect("PNG decodes")
        .to_rgb8()
}

/// The pixels inside the widget's rectangle that `inked` selects.
fn extent(img: &image::RgbImage, inked: impl Fn(&image::Rgb<u8>) -> bool) -> Option<(u32, u32)> {
    let mut extent: Option<(u32, u32)> = None;
    for y in 60..90 {
        for x in 10..190 {
            if inked(img.get_pixel(x, y)) {
                extent = Some(match extent {
                    Some((lo, hi)) => (lo.min(x), hi.max(x)),
                    None => (x, x),
                });
            }
        }
    }
    extent
}

/// The horizontal extent of dark ink in the widget.
fn ink(img: &image::RgbImage) -> Option<(u32, u32)> {
    extent(img, |p| p[0] < 128 && p[1] < 128 && p[2] < 128)
}

/// The horizontal extent of red ink in the widget.
fn red_ink(img: &image::RgbImage) -> Option<(u32, u32)> {
    extent(img, |p| p[0] > 160 && p[1] < 100 && p[2] < 100)
}

#[test]
fn test_need_appearances_rebuilds_a_stale_text_field_appearance_from_its_value() {
    let widget = "/FT /Tx /T (name) /V (Sample value) /DA (/Helv 14 Tf 0 g) /AP << /N 5 0 R >>";
    let rebuilt = render(file("/NeedAppearances true", widget, &[EMPTY_APPEARANCE]));
    assert!(ink(&rebuilt).is_some(), "the value was not drawn over the stale appearance");
}

#[test]
fn test_without_need_appearances_the_files_appearance_is_what_shows() {
    let widget = "/FT /Tx /T (name) /V (Sample value) /DA (/Helv 14 Tf 0 g) /AP << /N 5 0 R >>";
    let kept = render(file("", widget, &[EMPTY_APPEARANCE]));
    assert!(ink(&kept).is_none(), "an appearance the file carries is drawn as it is");
}

#[test]
fn test_need_appearances_leaves_a_check_box_on_its_own_state_appearance() {
    // A button's states are the file's drawings; there is no value text to
    // build them from, so its /AP stays what is shown.
    let widget = "/FT /Btn /T (box) /V /Yes /AS /Yes /AP << /N << /Yes 5 0 R /Off 6 0 R >> >>";
    let on = "<< /Type /XObject /Subtype /Form /BBox [0 0 180 30] /Length 20 >>\n\
              stream\n0 g 0 0 180 30 re f\nendstream";
    let img = render(file("/NeedAppearances true", widget, &[on, EMPTY_APPEARANCE]));
    let (lo, hi) = ink(&img).expect("the on-state appearance");
    assert!(hi - lo > 170, "the on-state drawing fills the box: {lo}..{hi}");
}

#[test]
fn test_combo_box_without_an_appearance_shows_its_value() {
    // Ff bit 18 (combo) = 1 << 17.
    let img =
        render(file("", "/FT /Ch /Ff 131072 /T (pick) /V (Second) /DA (/Helv 14 Tf 0 g)", &[]));
    assert!(ink(&img).is_some(), "the selected value of the combo box was not drawn");
}

#[test]
fn test_combo_box_shows_the_display_text_its_options_pair_with_the_value() {
    // Table 231: an /Opt pair is [export display]; /V holds the export value.
    let shown = |opt: &str| {
        let widget =
            format!("/FT /Ch /Ff 131072 /T (pick) /V (i) /Opt [{opt}] /DA (/Helv 14 Tf 0 g)");
        ink(&render(file("", &widget, &[]))).expect("combo ink")
    };
    let (lo, hi) = shown("[(i) (WWWWWWWW)] [(j) (Other)]");
    assert!(hi - lo > 60, "the display text, not the one-letter export value: {lo}..{hi}");
}

#[test]
fn test_list_box_without_an_appearance_shows_its_options() {
    let img = render(file(
        "",
        "/FT /Ch /T (list) /Opt [(First) (Second)] /V (Second) /DA (/Helv 10 Tf 0 g)",
        &[],
    ));
    assert!(ink(&img).is_some(), "the list box's options were not drawn");
}

#[test]
fn test_field_without_a_da_takes_the_forms_default_colour() {
    let img =
        render(file("/DA (/Helv 14 Tf 1 0 0 rg)", "/FT /Tx /T (name) /V (Sample value)", &[]));
    assert!(red_ink(&img).is_some(), "the form's /DA colour was not used");
}

#[test]
fn test_field_without_a_q_takes_the_forms_default_alignment() {
    let img = render(file("/Q 2", "/FT /Tx /T (name) /V (ab) /DA (/Helv 14 Tf 0 g)", &[]));
    let (_, hi) = ink(&img).expect("ink");
    assert!(hi > 180, "the form's /Q 2 right-aligns the text: ends at {hi}");
}

#[test]
fn test_da_font_named_in_the_default_resources_sets_the_text() {
    // Courier's i is 600/1000 em wide, Helvetica's 222: eight of them at 14 pt
    // span about 67 pt in Courier and 25 pt in Helvetica.
    let img = render(file(
        "/DR << /Font << /Mono << /Type /Font /Subtype /Type1 /BaseFont /Courier >> >> >>",
        "/FT /Tx /T (name) /V (iiiiiiii) /DA (/Mono 14 Tf 0 g)",
        &[],
    ));
    let (lo, hi) = ink(&img).expect("ink");
    assert!(hi - lo > 50, "the /DR font, not a stand-in, measures the text: {lo}..{hi}");
}

#[test]
fn test_a_rotated_widget_sets_its_text_along_its_rotation() {
    // Table 189 /MK /R: the widget is turned 90 degrees counterclockwise, so
    // its text runs up the page across a tall, narrow box.
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [4 0 R] >> >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 100] /Annots [4 0 R] >>",
        "<< /Type /Annot /Subtype /Widget /Rect [90 5 120 95] /FT /Tx /T (up) \
         /V (WWWWWW) /DA (/Helv 14 Tf 0 g) /MK << /R 90 >> >>",
    ];
    let mut pdf: Vec<u8> = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, obj) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{obj}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    pdf.extend_from_slice(b"xref\n0 5\n0000000000 65535 f \n");
    for off in offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size 5 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    let img = render(pdf);
    let (mut x0, mut x1, mut y0, mut y1) = (u32::MAX, 0, u32::MAX, 0);
    for y in 0..100 {
        for x in 0..200 {
            let p = img.get_pixel(x, y);
            if p[0] < 128 && p[1] < 128 && p[2] < 128 {
                (x0, x1, y0, y1) = (x0.min(x), x1.max(x), y0.min(y), y1.max(y));
            }
        }
    }
    assert!(y1 > y0 && x1 >= x0, "the value was drawn");
    assert!(
        y1 - y0 > 2 * (x1 - x0),
        "the text runs up the widget: x {x0}..{x1}, y {y0}..{y1}"
    );
}

#[test]
fn test_need_appearances_keeps_the_background_and_border_of_an_empty_field() {
    // Table 189: /MK /BG and /BC are the widget's background and border; a
    // field with no value still shows its box.
    let widget = "/FT /Tx /T (name) /V () /DA (/Helv 12 Tf 0 g) /AP << /N 5 0 R >> \
                  /MK << /BG [0.75 1 1] /BC [0 0 0] >>";
    let img = render(file("/NeedAppearances true", widget, &[EMPTY_APPEARANCE]));
    let (lo, hi) = ink(&img).expect("the border");
    assert!(hi - lo > 170, "the border runs along the box: {lo}..{hi}");
    let cyan = extent(&img, |p| p[0] < 220 && p[1] > 240 && p[2] > 240);
    assert!(cyan.is_some(), "the background fills the box");
}
