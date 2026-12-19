//! The bounds `get_page_images` lists are what the editing calls consume:
//! feeding them back leaves the placement as it was, for a flipped image, and
//! an image that only a form paints cannot be edited through the form's name.
//!
//! `x` and `y` of the listed bounds are the translation of the matrix the
//! image is painted under (`e`, `f`), not a corner of its bounding box, which
//! is listed apart as `bbox`.

use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::PdfDocument;

fn build(page_content: &str, form: bool) -> Vec<u8> {
    let image = b"abcd".to_vec();
    let form_content = b"q 20 0 0 20 5 5 cm /Im1 Do Q".to_vec();
    let mut objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 400 300] /Contents 4 0 R \
           /Resources << /XObject << /Im0 5 0 R /Fm0 6 0 R >> >> >>"
            .to_vec(),
        [
            format!("<< /Length {} >>\nstream\n", page_content.len()).into_bytes(),
            page_content.as_bytes().to_vec(),
            b"\nendstream".to_vec(),
        ]
        .concat(),
        [
            b"<< /Type /XObject /Subtype /Image /Width 2 /Height 2 /ColorSpace /DeviceGray \
              /BitsPerComponent 8 /Length 4 >>\nstream\n"
                .to_vec(),
            image,
            b"\nendstream".to_vec(),
        ]
        .concat(),
    ];
    if form {
        objects.push(
            [
                format!(
                    "<< /Type /XObject /Subtype /Form /BBox [0 0 100 100] \
                     /Resources << /XObject << /Im1 5 0 R >> >> /Length {} >>\nstream\n",
                    form_content.len()
                )
                .into_bytes(),
                form_content,
                b"\nendstream".to_vec(),
            ]
            .concat(),
        );
    } else {
        objects.push(b"<< /Type /Pages /Kids [] /Count 0 >>".to_vec());
    }
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, obj) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        out.extend_from_slice(obj);
        out.extend_from_slice(b"\nendobj\n");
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

/// The six numbers of the `cm` that precedes `name Do` in the saved page.
fn saved_matrix_before(bytes: Vec<u8>, name: &str) -> Vec<f64> {
    let doc = PdfDocument::from_bytes(bytes).unwrap();
    let content = String::from_utf8_lossy(&doc.get_page_content_data(0).unwrap()).to_string();
    let at = content.find(&format!("/{name} Do")).expect("the Do");
    let cm = content[..at].rfind(" cm").expect("a cm");
    content[..cm]
        .split_whitespace()
        .rev()
        .take(6)
        .map(|t| t.parse::<f64>().unwrap())
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect()
}

fn close(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-3)
}

#[test]
fn test_feeding_the_bounds_of_a_flipped_image_back_does_not_move_it() {
    let mut editor =
        DocumentEditor::from_bytes(build("q 50 0 0 -40 10 60 cm /Im0 Do Q\n", false)).unwrap();
    let listed = editor.get_page_images(0).unwrap();
    assert_eq!(listed.len(), 1);
    let image = &listed[0];
    assert!(!image.inside_form);
    assert_eq!(image.bounds, [10.0, 60.0, 50.0, 40.0], "the translation and axis lengths");
    assert_eq!(image.bbox, [10.0, 20.0, 50.0, 40.0], "the bounding box of the painted image");
    let [x, y, w, h] = image.bounds;
    editor.set_image_bounds(0, "Im0", x, y, w, h).unwrap();
    let m = saved_matrix_before(editor.save_to_bytes().unwrap(), "Im0");
    assert!(close(&m, &[50.0, 0.0, 0.0, -40.0, 10.0, 60.0]), "{m:?}");
    let mut editor =
        DocumentEditor::from_bytes(build("q 50 0 0 -40 10 60 cm /Im0 Do Q\n", false)).unwrap();
    editor.reposition_image(0, "Im0", x, y).unwrap();
    let m = saved_matrix_before(editor.save_to_bytes().unwrap(), "Im0");
    assert!(close(&m, &[50.0, 0.0, 0.0, -40.0, 10.0, 60.0]), "{m:?}");
}

#[test]
fn test_an_image_only_a_form_paints_is_listed_but_cannot_be_edited_by_the_forms_name() {
    let page = "q 1 0 0 1 100 100 cm /Fm0 Do Q\n";
    let mut editor = DocumentEditor::from_bytes(build(page, true)).unwrap();
    let listed = editor.get_page_images(0).unwrap();
    assert_eq!(listed.len(), 1);
    assert!(listed[0].inside_form);
    assert_eq!(listed[0].name, "Fm0");
    // Feeding the listed bounds back would scale the whole form twentyfold.
    let [x, y, w, h] = listed[0].bounds;
    assert!(editor.set_image_bounds(0, "Fm0", x, y, w, h).is_err());
    assert!(editor.reposition_image(0, "Fm0", x, y).is_err());
    assert!(editor.resize_image(0, "Fm0", w, h).is_err());
    let m = saved_matrix_before(editor.save_to_bytes().unwrap(), "Fm0");
    assert!(close(&m, &[1.0, 0.0, 0.0, 1.0, 100.0, 100.0]), "{m:?}");
}

#[test]
fn test_a_page_level_image_next_to_a_form_stays_editable() {
    let page = "q 1 0 0 1 100 100 cm /Fm0 Do Q q 30 0 0 30 5 5 cm /Im0 Do Q\n";
    let mut editor = DocumentEditor::from_bytes(build(page, true)).unwrap();
    let listed = editor.get_page_images(0).unwrap();
    assert_eq!(listed.iter().filter(|i| i.inside_form).count(), 1);
    editor.reposition_image(0, "Im0", 50.0, 60.0).unwrap();
    let m = saved_matrix_before(editor.save_to_bytes().unwrap(), "Im0");
    assert!(close(&m, &[30.0, 0.0, 0.0, 30.0, 50.0, 60.0]), "{m:?}");
}
