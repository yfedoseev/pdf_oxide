//! A word drawn from one point in two directions is two runs, each along its
//! own text-space axis (ISO 32000-1 §9.4.4), and reads twice; drawn twice in
//! one direction (a bold faked by overprinting, the second time by a `Tm`
//! back to the same origin) it is one drawing of one word and reads once.

use pdf_oxide::PdfDocument;

fn page(runs: &[(f32, &str)]) -> PdfDocument {
    drawn(0, 12.0, 1.0, runs)
}

/// A page turned by `rotate` (its `/Rotate`) with each run drawn from the
/// same point at its angle, in a `size` font under a text matrix scaled by
/// `scale` (a 1 pt font scaled by 12 sets the same 12 pt text as a 12 pt
/// font, as many producers write it).
fn drawn(rotate: u16, size: f32, scale: f32, runs: &[(f32, &str)]) -> PdfDocument {
    drawn_beside(rotate, size, scale, runs, "")
}

/// As [`drawn`], with `body` (text-object content in the same font) drawn
/// after the runs.
fn drawn_beside(
    rotate: u16,
    size: f32,
    scale: f32,
    runs: &[(f32, &str)],
    body: &str,
) -> PdfDocument {
    let mut content = format!("BT /F1 {size} Tf\n");
    for (degrees, text) in runs {
        let (s, c) = degrees.to_radians().sin_cos();
        let (s, c) = (s * scale, c * scale);
        content += &format!("{c} {s} {} {c} 300 400 Tm ({text}) Tj\n", -s);
    }
    content += body;
    content += "ET";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Rotate {rotate} \
             /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>"
        ),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Times-Roman >>".to_string(),
    ];
    let mut pdf = b"%PDF-1.4\n".to_vec();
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
    PdfDocument::from_bytes(pdf).expect("parse")
}

/// The runs holding `word`, each with how many times it holds it, and how
/// many times the page's text reads it.
fn counts(doc: &PdfDocument, word: &str) -> (Vec<usize>, usize) {
    let spans = doc.extract_spans(0).expect("spans");
    let runs = spans
        .iter()
        .filter(|s| s.text.contains(word))
        .map(|s| s.text.matches(word).count())
        .collect();
    (runs, doc.extract_text(0).expect("text").matches(word).count())
}

#[test]
fn test_a_word_drawn_forwards_and_backwards_from_one_point_reads_twice() {
    for order in [[0.0, 180.0], [180.0, 0.0]] {
        let doc = page(&[(order[0], "Signal"), (order[1], "Signal")]);
        assert_eq!(counts(&doc, "Signal"), (vec![1, 1], 2), "drawn at {order:?}");
    }
}

#[test]
fn test_a_word_drawn_twice_in_one_direction_reads_once() {
    for degrees in [45.0, 0.0] {
        let doc = page(&[(degrees, "Signal"), (degrees, "Signal")]);
        assert_eq!(counts(&doc, "Signal"), (vec![1], 1), "drawn twice at {degrees}°");
    }
}

#[test]
fn test_a_word_drawn_twice_in_place_under_a_scaled_text_matrix_reads_once() {
    let doc = drawn(0, 1.0, 12.0, &[(0.0, "Signal"), (0.0, "Signal")]);
    assert_eq!(counts(&doc, "Signal"), (vec![1], 1));
}

#[test]
fn test_a_word_drawn_back_the_other_way_on_a_turned_page_reads_twice() {
    // On a page turned a quarter, text drawn at 90° reads upright; the
    // same word drawn from that point at 270° is a second drawing.
    let doc = drawn(90, 12.0, 1.0, &[(90.0, "Signal"), (270.0, "Signal")]);
    assert_eq!(counts(&doc, "Signal"), (vec![1, 1], 2));
}

#[test]
fn test_a_short_word_drawn_twice_in_place_reads_once() {
    // Two letters, under an em wide together.
    let doc = page(&[(0.0, "of"), (0.0, "of")]);
    let spans = doc.extract_spans(0).expect("spans");
    let runs: Vec<&str> = spans
        .iter()
        .map(|s| s.text.trim())
        .filter(|t| t.contains("of"))
        .collect();
    assert_eq!(runs, ["of"]);
    assert_eq!(doc.extract_text(0).expect("text").matches("of").count(), 1);
}

#[test]
fn test_a_word_drawn_up_and_down_from_one_point_reads_twice() {
    let doc = page(&[(90.0, "Signal"), (270.0, "Signal")]);
    assert_eq!(counts(&doc, "Signal"), (vec![1, 1], 2));
}

#[test]
fn test_a_word_drawn_forwards_and_backwards_among_upright_lines_reads_twice() {
    let mut body = String::new();
    for (i, line) in ["First body line", "Second body line", "Third body line"]
        .iter()
        .enumerate()
    {
        body += &format!("1 0 0 1 72 {} Tm ({line}) Tj\n", 700 - 20 * i);
    }
    let doc = drawn_beside(0, 12.0, 1.0, &[(0.0, "Signal"), (180.0, "Signal")], &body);
    assert_eq!(counts(&doc, "Signal"), (vec![1, 1], 2));
    let text = doc.extract_text(0).expect("text");
    assert!(text.contains("Second body line"), "the body lines read whole: {text:?}");
}
