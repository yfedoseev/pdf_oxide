//! An edit saved twice from the same input writes the same bytes.
//!
//! Two editor paths numbered the objects they create by walking a hash map:
//! filling form fields gave each field's new appearance stream an object id
//! in the hash order of the modified fields, and merging a document gave each
//! imported object an id in the hash order of the dictionary it was found in.
//! Every run was a valid file, but each numbered the same objects differently.
//! ISO 32000-1:2008 §7.3.7: a dictionary's entries "shall be unordered … That
//! ordering shall be ignored", so the ids must not depend on it.

use pdf_oxide::editor::form_fields::FormFieldValue;
use pdf_oxide::editor::DocumentEditor;

fn obj(buf: &mut Vec<u8>, off: &mut [usize], id: usize, body: &str) {
    off[id] = buf.len();
    buf.extend_from_slice(format!("{id} 0 obj\n{body}\nendobj\n").as_bytes());
}

fn stream(buf: &mut Vec<u8>, off: &mut [usize], id: usize, dict: &str, data: &[u8]) {
    off[id] = buf.len();
    buf.extend_from_slice(
        format!("{id} 0 obj\n<< {dict} /Length {} >>\nstream\n", data.len()).as_bytes(),
    );
    buf.extend_from_slice(data);
    buf.extend_from_slice(b"\nendstream\nendobj\n");
}

fn finish(mut buf: Vec<u8>, off: &[usize]) -> Vec<u8> {
    let n = off.len();
    let xref = buf.len();
    buf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for o in &off[1..] {
        buf.extend_from_slice(format!("{o:010} 00000 n \n").as_bytes());
    }
    buf.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    buf
}

const FIELDS: usize = 8;

/// A one-page form with eight text fields, each a merged field/widget.
fn form() -> Vec<u8> {
    let first = 6;
    let mut buf = b"%PDF-1.7\n".to_vec();
    let mut off = vec![0usize; first + FIELDS];
    let refs: Vec<String> = (0..FIELDS).map(|k| format!("{} 0 R", first + k)).collect();
    obj(
        &mut buf,
        &mut off,
        1,
        &format!(
            "<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [{}] /DA (/Helv 0 Tf 0 g) \
             /DR << /Font << /Helv 4 0 R >> >> >> >>",
            refs.join(" ")
        ),
    );
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        &format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 5 0 R /Annots [{}] \
             /Resources << /Font << /Helv 4 0 R >> >> >>",
            refs.join(" ")
        ),
    );
    obj(&mut buf, &mut off, 4, "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>");
    stream(&mut buf, &mut off, 5, "", b"0 0 m 1 1 l S");
    for k in 0..FIELDS {
        let y = 700 - 30 * k;
        obj(
            &mut buf,
            &mut off,
            first + k,
            &format!(
                "<< /Type /Annot /Subtype /Widget /FT /Tx /T (field{k}) /F 4 \
                 /Rect [72 {y} 300 {}] /P 3 0 R /DA (/Helv 10 Tf 0 g) >>",
                y + 20
            ),
        );
    }
    finish(buf, &off)
}

/// A one-page document whose page resources are eight separate objects.
fn source_with_resources() -> Vec<u8> {
    let mut buf = b"%PDF-1.7\n".to_vec();
    let mut off = vec![0usize; 13];
    obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    let fonts: Vec<String> = (0..8).map(|k| format!("/F{k} {} 0 R", 5 + k)).collect();
    obj(
        &mut buf,
        &mut off,
        3,
        &format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
             /Resources << /Font << {} >> >> >>",
            fonts.join(" ")
        ),
    );
    stream(&mut buf, &mut off, 4, "", b"BT /F0 12 Tf 72 700 Td (merged) Tj ET");
    for k in 0..8 {
        obj(
            &mut buf,
            &mut off,
            5 + k,
            &format!("<< /Type /Font /Subtype /Type1 /BaseFont /Font{k} >>"),
        );
    }
    finish(buf, &off)
}

fn blank_page() -> Vec<u8> {
    let mut buf = b"%PDF-1.7\n".to_vec();
    let mut off = vec![0usize; 5];
    obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R >>",
    );
    stream(&mut buf, &mut off, 4, "", b"");
    finish(buf, &off)
}

fn filled() -> Vec<u8> {
    let mut editor = DocumentEditor::from_bytes(form()).expect("open");
    for k in 0..FIELDS {
        editor
            .set_form_field_value(&format!("field{k}"), FormFieldValue::Text(format!("value {k}")))
            .expect("set value");
    }
    editor.save_to_bytes().expect("save")
}

fn merged() -> Vec<u8> {
    let mut editor = DocumentEditor::from_bytes(blank_page()).expect("open");
    editor
        .merge_from_bytes(&source_with_resources())
        .expect("merge");
    editor.save_to_bytes().expect("save")
}

#[test]
fn test_a_filled_form_saves_the_same_bytes_every_run() {
    let first = filled();
    for run in 1..12 {
        assert!(filled() == first, "run {run} numbered the appearance streams differently");
    }
}

#[test]
fn test_a_merged_document_saves_the_same_bytes_every_run() {
    let first = merged();
    for run in 1..12 {
        assert!(merged() == first, "run {run} numbered the imported objects differently");
    }
}
