//! A script drawn as its brackets and its index, each a run of its own,
//! keeps the brackets around the index in the order they are drawn.
//!
//! Page: a 10 pt letter, then a 7 pt superscript set as three runs (an
//! opening bracket, an italic letter, a closing bracket), each starting where the run
//! before it ends, and a 7 pt subscript digit stacked under the opening
//! bracket. The index letter is the script's head; the brackets are not
//! letters or digits, so only their geometry ties them to it: same size, same
//! baseline, each run starting where the last one ends (ISO 32000-1:2008
//! §9.4.4).
//!
//! Expected: the letter, then the bracketed index in drawing order, then the
//! subscript; the closing bracket never comes before the opening one.

use pdf_oxide::document::PdfDocument;

fn build(objs: &[Vec<u8>]) -> Vec<u8> {
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offs = Vec::new();
    for (i, body) in objs.iter().enumerate() {
        offs.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
    }
    let xref = out.len();
    out.extend_from_slice(format!("xref\n0 {}\n", objs.len() + 1).as_bytes());
    out.extend_from_slice(b"0000000000 65535 f \n");
    for off in &offs {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{}\n%%EOF\n",
            objs.len() + 1,
            xref
        )
        .as_bytes(),
    );
    out
}

/// Each run is placed on its own (`Tm`), as a typesetter sets a script, in
/// the roman face (`F1`) or, for the index letter, the italic one (`F2`).
fn run_in(font: &str, size: f32, x: f32, y: f32, text: &str) -> String {
    format!("BT /{font} {size} Tf 1 0 0 1 {x} {y} Tm ({text}) Tj ET\n")
}

fn run(size: f32, x: f32, y: f32, text: &str) -> String {
    run_in("F1", size, x, y, text)
}

fn page() -> Vec<u8> {
    // Helvetica advances: Q 0.778 em, [ and ] 0.278 em, k 0.5 em. Each run
    // starts where the one before it ends.
    let q_end = 210.0 + 7.78;
    let k_x = q_end + 7.0 * 0.278;
    let close_x = k_x + 7.0 * 0.5;
    let mut c = String::new();
    c += &run(10.0, 72.0, 700.0, "the user sends queries");
    c += &run(10.0, 210.0, 700.0, "Q");
    c += &run(7.0, q_end, 705.0, "[");
    c += &run_in("F2", 7.0, k_x, 705.0, "k");
    c += &run(7.0, close_x, 705.0, "]");
    c += &run(7.0, q_end, 697.0, "1");
    c += &run(10.0, close_x + 7.0 * 0.278 + 2.5, 700.0, "to the server at once.");
    build(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
           /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> /Contents 4 0 R >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{c}endstream", c.len()).into_bytes(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Oblique >>".to_vec(),
    ])
}

#[test]
fn test_the_brackets_of_a_script_index_stay_in_drawing_order() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let text = doc.extract_text(0).expect("text");
    let open = text.find('[').expect("opening bracket read");
    let close = text.find(']').expect("closing bracket read");
    let index = text.find("k]").expect("index read");
    assert!(open < index && index < close, "brackets in order around the index: {text:?}");
    assert!(text.contains("[k]"), "the bracketed index is read whole: {text:?}");
}
