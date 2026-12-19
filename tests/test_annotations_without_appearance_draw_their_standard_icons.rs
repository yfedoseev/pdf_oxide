//! Annotations with no appearance stream are drawn as the standard icons and
//! borders their tables call for.
//!
//! ISO 32000-1:2008: a closed text annotation appears as an icon (Table 172,
//! default Note); a stamp shows its named stamp (Table 181, default Draft); a
//! file attachment its icon (Table 184, default PushPin); a caret with
//! `/Sy /P` a paragraph symbol (Table 180); a link its border (Table 164, in
//! `/C`); a pushbutton its `/MK /I` icon (Table 189). Without `/AP` each of
//! these left its rectangle blank, and a stamp's name was never extracted.
#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

/// A 400 × 500 page whose annotations are `annots`; object 5 is a form
/// XObject filling its 10 × 10 box red, for a pushbutton icon.
fn page(annots: &[&str]) -> Vec<u8> {
    let refs: Vec<String> = (0..annots.len())
        .map(|i| format!("{} 0 R", i + 6))
        .collect();
    let mut objects = vec![
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 400 500] /Contents 4 0 R \
             /Annots [{}] >>",
            refs.join(" ")
        ),
        "<< /Length 0 >>\nstream\n\nendstream".to_string(),
        "<< /Type /XObject /Subtype /Form /BBox [0 0 10 10] /Length 23 >>\nstream\n\
         1 0 0 rg 0 0 10 10 re f\nendstream"
            .to_string(),
    ];
    objects.extend(annots.iter().map(|a| a.to_string()));
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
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

/// Pixels in the PDF rectangle [x0 y0 x1 y1] (y up) that are not white, and
/// those that are mostly red, at 72 dpi.
fn ink_in(pdf: Vec<u8>, r: [usize; 4]) -> (usize, usize) {
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
    let (w, h) = (img.width as usize, img.height as usize);
    let (mut any, mut red) = (0, 0);
    for y in r[1]..r[3] {
        for x in r[0]..r[2] {
            let i = ((h - 1 - y) * w + x) * 4;
            let (pr, pg, pb) = (img.data[i], img.data[i + 1], img.data[i + 2]);
            if pr < 240 || pg < 240 || pb < 240 {
                any += 1;
            }
            if pr > 180 && pg < 90 && pb < 90 {
                red += 1;
            }
        }
    }
    (any, red)
}

const STAMP: &str = "<< /Type /Annot /Subtype /Stamp /Name /Approved /Rect [100 100 260 160] >>";

#[test]
fn test_a_stamp_shows_its_named_stamp() {
    let (any, _) = ink_in(page(&[STAMP]), [100, 100, 260, 160]);
    assert!(any > 200, "the Approved stamp left its rectangle blank ({any} px)");
}

#[test]
fn test_a_stamps_name_is_extracted() {
    let text = PdfDocument::from_bytes(page(&[STAMP]))
        .unwrap()
        .extract_text(0)
        .unwrap();
    assert!(text.to_lowercase().contains("approved"), "{text:?}");
}

#[test]
fn test_a_caret_with_a_paragraph_symbol_is_drawn() {
    let (any, _) = ink_in(
        page(&["<< /Type /Annot /Subtype /Caret /Sy /P /Rect [100 80 120 100] >>"]),
        [100, 80, 120, 100],
    );
    assert!(any > 10, "the caret left its rectangle blank ({any} px)");
}

#[test]
fn test_a_file_attachment_shows_its_icon() {
    let (any, _) = ink_in(
        page(&[
            "<< /Type /Annot /Subtype /FileAttachment /Name /Paperclip /FS (note.txt) \
                /Rect [300 100 324 124] >>",
        ]),
        [300, 100, 324, 124],
    );
    assert!(any > 10, "the paperclip left its rectangle blank ({any} px)");
}

#[test]
fn test_a_text_annotation_shows_its_note_icon() {
    let (any, _) = ink_in(
        page(&["<< /Type /Annot /Subtype /Text /Rect [300 300 320 320] >>"]),
        [300, 300, 320, 320],
    );
    assert!(any > 20, "the note icon left its rectangle blank ({any} px)");
}

#[test]
fn test_a_link_border_is_stroked_in_its_colour() {
    let (_, red) = ink_in(
        page(&["<< /Type /Annot /Subtype /Link /C [1 0 0] /Border [0 0 2] \
                /Rect [100 400 220 420] >>"]),
        [98, 398, 222, 422],
    );
    assert!(red > 100, "the red 2-pt link border is missing ({red} px)");
}

#[test]
fn test_a_link_with_no_border_width_draws_nothing() {
    // The control: /Border [0 0 0] is no border.
    let (any, _) = ink_in(
        page(&["<< /Type /Annot /Subtype /Link /C [1 0 0] /Border [0 0 0] \
                /Rect [100 400 220 420] >>"]),
        [98, 398, 222, 422],
    );
    assert_eq!(any, 0);
}

#[test]
fn test_a_pushbutton_shows_its_icon() {
    let (_, red) = ink_in(
        page(&[
            "<< /Type /Annot /Subtype /Widget /FT /Btn /Ff 65536 /T (b) \
                /MK << /I 5 0 R /TP 1 >> /Rect [200 200 240 240] >>",
        ]),
        [200, 200, 240, 240],
    );
    assert!(red > 1000, "the pushbutton icon is missing ({red} px)");
}
