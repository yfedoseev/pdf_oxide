//! Text that is not set upright is read along its own lines: tick labels
//! turned 45 degrees and set side by side along an axis read as one row,
//! and a note turned up the left margin in two lines reads along them on
//! every surface, whether it is set in one face or changes face mid-line.
//! All text is invented.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::document::PdfDocument;

/// A page of `content` with `/F1` Helvetica, `/F2` Helvetica-Bold and `/F3`
/// Helvetica-BoldOblique.
fn page(content: &str) -> Vec<u8> {
    let face = |base: &str| {
        format!("<< /Type /Font /Subtype /Type1 /BaseFont /{base} /Encoding /WinAnsiEncoding >>")
    };
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R /F2 6 0 R /F3 7 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        face("Helvetica"),
        face("Helvetica-Bold"),
        face("Helvetica-BoldOblique"),
    ];
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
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

fn doc(content: &str) -> PdfDocument {
    PdfDocument::from_bytes(page(content)).expect("open")
}

/// The page on text, Markdown and HTML, markup and emphasis left out and
/// white space folded.
fn surfaces(doc: &PdfDocument) -> [(&'static str, String); 3] {
    let opts = ConversionOptions::default();
    let plain = |out: String| {
        let mut s = String::new();
        let mut tag = false;
        for c in out.chars() {
            match c {
                '<' => tag = true,
                '>' if tag => {
                    tag = false;
                    s.push(' ');
                },
                '*' => {},
                _ if !tag => s.push(c),
                _ => {},
            }
        }
        s.split_whitespace().collect::<Vec<_>>().join(" ")
    };
    [
        ("text", plain(doc.extract_text(0).expect("text"))),
        ("md", plain(doc.to_markdown(0, &opts).expect("md"))),
        ("html", plain(doc.to_html(0, &opts).expect("html"))),
    ]
}

#[test]
fn test_tick_labels_turned_45_degrees_side_by_side_read_as_one_row() {
    let mut c = String::new();
    for (x, label) in [
        (120, "10"),
        (150, "20"),
        (180, "30"),
        (210, "40"),
        (240, "50"),
    ] {
        c.push_str(&format!("BT /F1 1 Tf 5 5 -5 5 {x} 400 Tm ({label}) Tj ET\n"));
    }
    let t = doc(&c).extract_text(0).expect("text");
    assert!(
        t.lines()
            .any(|l| l.contains("10") && l.contains("30") && l.contains("50")),
        "the labels share one line: {t:?}"
    );
}

/// A note turned up the left margin: two lines, the second changing face
/// mid-line when `faces` (regular, bold space, bold oblique, bold space,
/// regular), all regular otherwise; body lines beside it.
fn turned_note(faces: bool) -> String {
    let (b, o) = if faces {
        ("/F2", "/F3")
    } else {
        ("/F1", "/F1")
    };
    format!(
        "BT /F1 9 Tf 1 0 0 1 72 700 Tm (A line of body text beside the note.) Tj ET\n\
         BT /F1 9 Tf 1 0 0 1 72 500 Tm (Another body line further down the page.) Tj ET\n\
         BT {b} 1 Tf 0 8 -8 0 40 450 Tm (Keep this card dry. )Tj /F1 1 Tf -5 -1.2 Td \
         (See)Tj {b} 1 Tf ( )Tj {o} 1 Tf (Garden Rules)Tj {b} 1 Tf ( )Tj /F1 1 Tf (on the back.)Tj ET\n"
    )
}

const NOTE: &str = "Keep this card dry. See Garden Rules on the back.";

#[test]
fn test_a_turned_note_in_one_face_reads_along_its_lines() {
    for (surface, out) in surfaces(&doc(&turned_note(false))) {
        assert!(out.contains(NOTE), "{surface}: {out}");
    }
}

#[test]
fn test_a_turned_note_in_several_faces_reads_along_its_lines() {
    for (surface, out) in surfaces(&doc(&turned_note(true))) {
        assert!(out.contains(NOTE), "{surface}: {out}");
    }
}
