//! Text shown in a knockout group advances as it does on the page.
//!
//! ISO 32000-1:2008 §11.4.6 composites each element of a knockout group
//! with the group's initial backdrop, but nothing in it suspends the text
//! state: §9.4.4 advances the text position by each glyph's displacement,
//! whether the show is the first element of a group or the fifth. A group
//! drawing `(AAAA) Tj (BBBB) Tj` in one text object shows the second string
//! after the first, as the same text outside a group does.
//!
//! The page is 300x100. The group shows two runs of four `M`s at 30 pt from
//! x=10, in one text object, the first red and the second blue. The second
//! run starts about 100 pt to the right, so the blue ink lies to the right
//! of x=110 and the red to its left.

#![cfg(feature = "rendering")]

use pdf_oxide::document::PdfDocument;
use pdf_oxide::rendering::{render_page, RenderOptions};

const TWO_RUNS: &[u8] = b"BT /F1 30 Tf 10 40 Td 1 0 0 rg (MMMM) Tj 0 0 1 rg (MMMM) Tj ET";
/// Both runs add their glyphs to the clip (mode 7, §9.3.6); a green fill of
/// the whole page then shows through both.
const TWO_CLIPS: &[u8] =
    b"q BT /F1 30 Tf 10 40 Td 7 Tr (MMMM) Tj (MMMM) Tj ET 0 1 0 rg 0 0 300 100 re f Q";

fn page(group: bool, form: &[u8]) -> Vec<u8> {
    let page_content: &[u8] = b"/G1 Do";
    let group_entry = if group {
        "/Group << /Type /Group /S /Transparency /CS /DeviceRGB /I true /K true >>"
    } else {
        ""
    };
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 100] \
          /Resources << /XObject << /G1 4 0 R >> >> /Contents 5 0 R >>"
            .to_vec(),
        [
            format!(
                "<< /Type /XObject /Subtype /Form /BBox [0 0 300 100] \
                 /Resources << /Font << /F1 6 0 R >> >> {group_entry} /Length {} >>\nstream\n",
                form.len()
            )
            .as_bytes(),
            form,
            b"\nendstream",
        ]
        .concat(),
        [
            format!("<< /Length {} >>\nstream\n", page_content.len()).as_bytes(),
            page_content,
            b"\nendstream",
        ]
        .concat(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec(),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(o);
        pdf.extend_from_slice(b"\nendobj\n");
    }
    let xref = pdf.len();
    pdf.extend_from_slice(b"xref\n0 7\n0000000000 65535 f \n");
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size 7 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

/// Count of (red or green, blue) pixels left and right of x=110.
fn ink(group: bool, form: &[u8]) -> [(usize, usize); 2] {
    let doc = PdfDocument::from_bytes(page(group, form)).expect("open");
    let mut opts = RenderOptions::default();
    opts.dpi = 72;
    let img = render_page(&doc, 0, &opts).expect("render");
    let rgb = image::load_from_memory(&img.data)
        .expect("decode")
        .to_rgb8();
    let mut sides = [(0, 0); 2];
    for (x, _, p) in rgb.enumerate_pixels() {
        let side = usize::from(x >= 110);
        if (p[0] > 180 || p[1] > 180) && p[2] < 90 {
            sides[side].0 += 1;
        }
        if p[2] > 180 && p[0] < 90 {
            sides[side].1 += 1;
        }
    }
    sides
}

#[test]
fn test_the_second_show_of_a_knockout_group_starts_after_the_first() {
    let plain = ink(false, TWO_RUNS);
    let knockout = ink(true, TWO_RUNS);
    // Outside a group: red on the left, blue on the right.
    assert!(plain[0].0 > 50 && plain[1].1 > 50, "plain page: {plain:?}");
    // In a knockout group the same: the blue run is not drawn over the red.
    assert!(knockout[1].1 > 50, "blue to the right of x=110: {knockout:?}");
    assert!(knockout[0].0 > 50, "red to the left of x=110: {knockout:?}");
    assert!(knockout[0].1 < 10, "no blue over the red run: {knockout:?}");
}

/// Text-clip modes gather the glyphs of every show in the text object
/// (§9.3.6), in a knockout group as on the page.
#[test]
fn test_text_clips_of_a_knockout_group_gather_every_show() {
    let plain = ink(false, TWO_CLIPS);
    let knockout = ink(true, TWO_CLIPS);
    assert!(plain[0].0 > 50 && plain[1].0 > 50, "plain page: {plain:?}");
    assert!(knockout[0].0 > 50 && knockout[1].0 > 50, "both runs show green: {knockout:?}");
    // The clip is the glyphs, not the page: a fill with no clip turns all
    // 30,000 pixels green.
    let green = knockout[0].0 + knockout[1].0;
    assert!(green < 10_000, "the fill is clipped to the glyphs: {green} green pixels");
}
