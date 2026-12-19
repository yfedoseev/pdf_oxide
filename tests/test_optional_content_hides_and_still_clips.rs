//! Hidden optional content is not drawn and not extracted, but its graphics
//! state still applies.
//!
//! ISO 32000-1:2008 §8.11:
//! - §8.11.3.2 (`docs/spec/pdf.md` 15700): hidden content "shall not be
//!   drawn", while "graphics state operations, such as setting the colour,
//!   transformation matrix, and clipping, shall still be applied".
//! - Table 96: a form XObject whose `/OC` is hidden is skipped "as if there
//!   were no Do operator".
//! - §8.11.2.2: an optional content membership dictionary is visible as its
//!   `/VE` expression (or `/P` policy) says, whether or not any group is off.
//! - Table 101 `/AS`: a usage application sets the state of its groups for
//!   an event (View) from their `/Usage` entries.
//! - Groups are objects; two groups with the same `/Name` are two groups.

use pdf_oxide::PdfDocument;

/// A page whose resources name the optional content groups 6 (`/g1`) and 7
/// (`/g2`), with the document's default configuration `d`; `extra` objects
/// follow from object 8.
fn file(d: &str, groups: [&str; 2], content: &str, extra: &[&str]) -> Vec<u8> {
    let mut objects = vec![
        format!("<< /Type /Catalog /Pages 2 0 R /OCProperties << /OCGs [6 0 R 7 0 R] /D {d} >> >>"),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> /Properties << /g1 6 0 R /g2 7 0 R \
         /m1 << /Type /OCMD /VE [/Not 6 0 R] >> >> /XObject << /Fm1 8 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
        groups[0].to_string(),
        groups[1].to_string(),
    ];
    objects.extend(extra.iter().map(|e| e.to_string()));
    let mut pdf = b"%PDF-1.5\n".to_vec();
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

const G1: &str = "<< /Type /OCG /Name (One) >>";
const G2: &str = "<< /Type /OCG /Name (Two) >>";

fn form(text: &str, oc: &str) -> String {
    let content = format!("BT /F1 12 Tf 10 10 Td ({text}) Tj ET");
    format!(
        "<< /Type /XObject /Subtype /Form /BBox [0 0 200 200] {oc} \
         /Resources << /Font << /F1 5 0 R >> >> /Length {} >>\nstream\n{content}\nendstream",
        content.len()
    )
}

fn text(pdf: Vec<u8>) -> String {
    PdfDocument::from_bytes(pdf)
        .unwrap()
        .extract_text(0)
        .unwrap()
}

#[test]
fn test_form_with_hidden_oc_is_not_extracted() {
    let t = text(file(
        "<< /OFF [6 0 R] >>",
        [G1, G2],
        "BT /F1 12 Tf 10 150 Td (Visible line) Tj ET /Fm1 Do",
        &[&form("Hidden form", "/OC 6 0 R")],
    ));
    assert!(t.contains("Visible line"), "{t:?}");
    assert!(!t.contains("Hidden form"), "a hidden form's text was extracted: {t:?}");
}

#[test]
fn test_ocmd_hiding_an_on_group_is_honoured_with_no_group_off() {
    // No group is off; /m1 is visible only when g1 is off, so it is hidden.
    let t = text(file(
        "<< >>",
        [G1, G2],
        "BT /F1 12 Tf 10 150 Td (Visible line) Tj ET \
         /OC /m1 BDC BT /F1 12 Tf 10 100 Td (Not g1 text) Tj ET EMC",
        &[&form("unused", "")],
    ));
    assert!(t.contains("Visible line"), "{t:?}");
    assert!(!t.contains("Not g1 text"), "the OCMD's /VE was not evaluated: {t:?}");
}

#[test]
fn test_view_usage_application_hides_its_group() {
    let g1 = "<< /Type /OCG /Name (One) /Usage << /View << /ViewState /OFF >> >> >>";
    let t = text(file(
        "<< /AS [<< /Event /View /Category [/View] /OCGs [6 0 R] >>] >>",
        [g1, G2],
        "BT /F1 12 Tf 10 150 Td (Visible line) Tj ET \
         /OC /g1 BDC BT /F1 12 Tf 10 100 Td (Viewstate off) Tj ET EMC",
        &[&form("unused", "")],
    ));
    assert!(t.contains("Visible line"), "{t:?}");
    assert!(!t.contains("Viewstate off"), "the View usage application was ignored: {t:?}");
}

#[test]
fn test_groups_sharing_a_name_are_separate_groups() {
    // Both groups are named "Same"; only object 6 is off.
    let t = text(file(
        "<< /OFF [6 0 R] >>",
        [
            "<< /Type /OCG /Name (Same) >>",
            "<< /Type /OCG /Name (Same) >>",
        ],
        "/OC /g1 BDC BT /F1 12 Tf 10 150 Td (In group one) Tj ET EMC \
         /OC /g2 BDC BT /F1 12 Tf 10 100 Td (In group two) Tj ET EMC",
        &[&form("unused", "")],
    ));
    assert!(!t.contains("In group one"), "{t:?}");
    assert!(t.contains("In group two"), "the on group was hidden with its namesake: {t:?}");
}

#[cfg(feature = "rendering")]
mod render {
    use super::*;
    use pdf_oxide::rendering::{render_page, RenderOptions};

    fn dark_at(pdf: Vec<u8>, points: &[(usize, usize)]) -> Vec<bool> {
        let doc = PdfDocument::from_bytes(pdf).unwrap();
        let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
        let (w, h) = (img.width as usize, img.height as usize);
        points
            .iter()
            .map(|&(x, y)| {
                let i = ((h - 1 - y) * w + x) * 4;
                u32::from(img.data[i]) + u32::from(img.data[i + 1]) + u32::from(img.data[i + 2])
                    < 3 * 128
            })
            .collect()
    }

    #[test]
    fn test_clip_set_inside_hidden_content_still_applies() {
        let d = dark_at(
            file(
                "<< /OFF [6 0 R] >>",
                [G1, G2],
                "/OC /g1 BDC 0 0 100 100 re W n EMC 0 0 200 200 re f",
                &[&form("unused", "")],
            ),
            &[(50, 50), (150, 150)],
        );
        assert_eq!(d, vec![true, false], "the hidden section's clip was dropped");
    }

    #[test]
    fn test_hidden_fill_is_not_drawn() {
        // The control: what hidden content draws stays off the page.
        let d = dark_at(
            file(
                "<< /OFF [6 0 R] >>",
                [G1, G2],
                "/OC /g1 BDC 0 0 200 200 re f EMC",
                &[&form("unused", "")],
            ),
            &[(100, 100)],
        );
        assert_eq!(d, vec![false]);
    }
}
