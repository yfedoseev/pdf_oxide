//! A properties dictionary is a membership dictionary because of its `/Type`
//! (`/OCMD`), not because it lacks a `/Name`. `/Name` is only the label of a
//! group; a membership dictionary that happens to carry one must still have
//! its `/P` policy and `/OCGs` evaluated.
#![cfg(feature = "rendering")]

use std::collections::HashSet;

use pdf_oxide::document::PdfDocument;
use pdf_oxide::rendering::{render_page, RenderOptions};

fn obj(buf: &mut Vec<u8>, off: &mut [usize], id: usize, body: &str) {
    off[id] = buf.len();
    buf.extend_from_slice(format!("{id} 0 obj\n{body}\nendobj\n").as_bytes());
}

/// 100x100 page painting a red square inside `/OC /MC0 BDC`, where object 6
/// is `props` and object 7 is a group named `Layer`.
fn pdf(props: &str) -> Vec<u8> {
    let content = "/OC /MC0 BDC 1 0 0 rg 0 0 100 100 re f EMC";
    let count = 8;
    let mut buf = Vec::new();
    let mut off = vec![0usize; count];
    buf.extend_from_slice(b"%PDF-1.7\n");
    obj(
        &mut buf,
        &mut off,
        1,
        "<< /Type /Catalog /Pages 2 0 R /OCProperties << /OCGs [7 0 R] /D << /ON [7 0 R] >> >> >>",
    );
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
         /Resources << /Properties << /MC0 6 0 R >> >> >>",
    );
    obj(
        &mut buf,
        &mut off,
        4,
        &format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
    );
    obj(&mut buf, &mut off, 5, "<< >>");
    obj(&mut buf, &mut off, 6, props);
    obj(&mut buf, &mut off, 7, "<< /Type /OCG /Name /Layer >>");
    let xref = buf.len();
    buf.extend_from_slice(format!("xref\n0 {count}\n0000000000 65535 f \n").as_bytes());
    for o in off.iter().take(count).skip(1) {
        buf.extend_from_slice(format!("{o:010} 00000 n \n").as_bytes());
    }
    buf.extend_from_slice(
        format!("trailer\n<< /Size {count} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    buf
}

fn centre_is_red(props: &str, excluded: &[&str]) -> bool {
    let doc = PdfDocument::from_bytes(pdf(props)).expect("fixture parses");
    let mut opts = RenderOptions::with_dpi(72).as_raw();
    opts.excluded_layers = excluded
        .iter()
        .map(|s| (*s).to_string())
        .collect::<HashSet<_>>();
    let img = render_page(&doc, 0, &opts).expect("renders");
    let i = (((img.height / 2) * img.width + img.width / 2) * 4) as usize;
    img.data[i] == 255 && img.data[i + 1] == 0 && img.data[i + 2] == 0
}

#[test]
fn test_membership_dictionary_with_a_stray_name_applies_its_policy() {
    // Group `Layer` is on; /P /AllOff therefore hides the content. Read as a
    // group named `x` it would never be excluded and the square would show.
    let props = "<< /Type /OCMD /Name (x) /OCGs [7 0 R] /P /AllOff >>";
    assert!(!centre_is_red(props, &["Other"]));
}

#[test]
fn test_membership_dictionary_with_a_stray_name_follows_its_groups() {
    // With the group switched off, /P /AllOn hides the content.
    let props = "<< /Type /OCMD /Name (x) /OCGs [7 0 R] /P /AllOn >>";
    assert!(!centre_is_red(props, &["Layer"]));
    assert!(centre_is_red(props, &["Other"]));
}

#[test]
fn test_plain_group_is_still_hidden_by_its_name() {
    // Guard: an ordinary OCG keeps working through its label.
    let props = "<< /Type /OCG /Name /Layer >>";
    assert!(!centre_is_red(props, &["Layer"]));
    assert!(centre_is_red(props, &["Other"]));
}

/// §8.11.2.2: a membership dictionary is told by its `/Type`; where `/Type` is
/// absent, `/OCGs` or `/VE` is what only a membership dictionary carries.
#[test]
fn test_membership_dictionary_without_a_type_is_known_by_its_groups() {
    let props = "<< /Name (x) /OCGs [7 0 R] /P /AllOff >>";
    assert!(!centre_is_red(props, &["Other"]), "group on, /AllOff hides");
    let props = "<< /Name (x) /OCGs [7 0 R] /P /AllOn >>";
    assert!(!centre_is_red(props, &["Layer"]), "group off, /AllOn hides");
    assert!(centre_is_red(props, &["Other"]));
}

#[test]
fn test_membership_dictionary_without_a_type_is_known_by_its_expression() {
    let props = "<< /Name (x) /VE [/Not 7 0 R] >>";
    assert!(!centre_is_red(props, &["Other"]), "group on, Not hides");
    assert!(centre_is_red(props, &["Layer"]), "group off, Not shows");
}

/// Guard: a dictionary that states it is a group stays one even if it has
/// an /OCGs entry.
#[test]
fn test_dictionary_typed_as_a_group_is_a_group() {
    let props = "<< /Type /OCG /Name /Layer /OCGs [7 0 R] >>";
    assert!(!centre_is_red(props, &["Layer"]));
    assert!(centre_is_red(props, &["Other"]));
}

/// A group is on or off by identity in the configuration; its `/Name` is only
/// a label. A group with no label that the configuration turns off is hidden.
#[test]
fn test_group_without_a_label_is_hidden_by_the_configuration() {
    let mut bytes = pdf("<< /Type /OCG >>");
    let from = b"/OCGs [7 0 R] /D << /ON [7 0 R] >>".to_vec();
    let to = b"/OCGs [6 0 R] /D <</OFF [6 0 R] >>".to_vec();
    assert_eq!(from.len(), to.len());
    let at = bytes
        .windows(from.len())
        .position(|w| w == from.as_slice())
        .expect("catalog entry present");
    bytes[at..at + to.len()].copy_from_slice(&to);
    let doc = PdfDocument::from_bytes(bytes).expect("fixture parses");
    let opts = RenderOptions::with_dpi(72).as_raw();
    let img = render_page(&doc, 0, &opts).expect("renders");
    let i = (((img.height / 2) * img.width + img.width / 2) * 4) as usize;
    let red = img.data[i] == 255 && img.data[i + 1] == 0 && img.data[i + 2] == 0;
    assert!(
        !red,
        "the unlabelled group is off in the configuration, so its content is hidden"
    );
}
