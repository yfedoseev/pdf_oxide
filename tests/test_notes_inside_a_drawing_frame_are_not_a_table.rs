//! A drawing sheet's notes — a paragraph of numbered lines inside the
//! sheet's frame, with the frame's zone ticks and part of an outline nearby —
//! are read as a paragraph, once, not cut into a table.
//!
//! The frame's zone ticks, a few points long in the band between its two
//! rectangles, were taken as column boundaries across the whole frame and cut
//! the notes into a table of line fragments. A rule divides columns only
//! where it runs beside text.

use pdf_oxide::PdfDocument;

const NOTES: [&str; 8] = [
    "NOTES FOR THE BOARD (REVISION A)",
    "1. Six layers, stacked 1+4+1: small vias between the outer pairs (0.1 mm drill),",
    "through and buried vias elsewhere (rules file; supplier notes in the library).",
    "2. Board thickness at most 1.0 mm; stack and dielectric as the supplier offers",
    "(no thinner standard stack is published). Impedance: none, by design",
    "(the module carries its own antenna; no matched pairs).",
    "3. Finish as required by the supplier for small vias (see the library).",
    "4. Vias in pads filled and planarised; through vias plugged and plated over.",
];

fn page() -> Vec<u8> {
    let mut c = String::from("0.43 w 28.3 28.3 785.2 538.6 re S 34 34 773.9 527.3 re S\n");
    for x in [28.3f32, 807.9] {
        c.push_str(&format!("{x} 425.2 m {} 425.2 l S\n", x + 5.7));
    }
    for k in 1..6 {
        let x = 28.3 + 130.0 * k as f32;
        c.push_str(&format!("{x} 561.6 m {x} 566.9 l S {x} 28.3 m {x} 34 l S\n"));
    }
    c.push_str("0.52 w 215.9 337.4 m 419 337.4 l S\n");
    for (k, line) in NOTES.iter().enumerate() {
        let y = 490.0 - 12.0 * k as f32;
        c.push_str(&format!("BT /F1 9 Tf 120 {y} Td ({line}) Tj ET\n"));
    }
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 842 595] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{c}\nendstream", c.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_string(),
    ];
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

#[test]
fn test_no_table_is_found_in_the_notes() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    assert!(doc.extract_tables(0).unwrap().is_empty());
}

#[test]
fn test_each_line_of_the_notes_is_read_once_and_whole() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let opts = Default::default();
    for (surface, out) in [
        ("text", doc.extract_text(0).unwrap()),
        ("markdown", doc.to_markdown(0, &opts).unwrap()),
        ("html", doc.to_html(0, &opts).unwrap()),
    ] {
        for line in &NOTES[1..] {
            // A numbered note may be written as a list item, its number the
            // item's marker (HTML), so the line is matched without it.
            let words: Vec<&str> = line
                .split_whitespace()
                .skip_while(|w| {
                    w.ends_with('.') && w[..w.len() - 1].chars().all(|c| c.is_ascii_digit())
                })
                .collect();
            let joined = words.join(" ");
            let flat = out.split_whitespace().collect::<Vec<_>>().join(" ");
            assert_eq!(flat.matches(&joined).count(), 1, "{surface}: {line:?}: {out}");
        }
        assert_eq!(out.matches("library").count(), 2, "{surface}: {out}");
    }
}
