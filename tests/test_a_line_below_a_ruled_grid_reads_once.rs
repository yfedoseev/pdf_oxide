//! A line of text set just below the bottom rule of a ruled grid, inside the
//! page's outer frame, is no row of that grid: it reads once in text, and in
//! Markdown as the line it is, not split into table cells. Invented text.

use pdf_oxide::PdfDocument;

/// A form section: an outer frame (verticals at x 18.4 and 577.1), a grid of
/// rules from y 289.1 to 359.6 split by verticals at x 124.6, 275.4, 276.7
/// and 411.8, with `(Describe):` in its lowest band, and 7 pt under the
/// grid's bottom rule the line `Place of Batch Number Details Given` in 8 pt.
fn page() -> Vec<u8> {
    let rules: [(f32, f32, f32, f32); 9] = [
        (577.1, 219.2, 577.1, 648.0),
        (17.3, 359.6, 577.4, 359.6),
        (275.4, 349.9, 275.4, 360.7),
        (18.4, 265.3, 18.4, 675.7),
        (124.6, 288.7, 124.6, 360.4),
        (16.9, 317.9, 412.2, 317.9),
        (411.8, 288.7, 411.8, 360.0),
        (276.7, 310.3, 276.7, 318.2),
        (16.9, 289.1, 576.7, 289.1),
    ];
    let mut content = String::from("1 w\n");
    for (x0, y0, x1, y1) in rules {
        content.push_str(&format!("{x0} {y0} m {x1} {y1} l S\n"));
    }
    content.push_str(
        "BT /F1 8 Tf 1 0 0 1 35.11 282.24 Tm (Place of Batch Number Details Given ) Tj ET\n\
         BT /F1 9.4 Tf 1 0 0 1 457.05 294.13 Tm (\\(Describe\\): ) Tj ET\n",
    );
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
          /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()).into_bytes(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Times-Roman /Encoding /WinAnsiEncoding >>"
            .to_vec(),
    ];
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        out.extend_from_slice(body);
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

const LINE: &str = "Place of Batch Number Details Given";

#[test]
fn test_a_line_below_a_ruled_grid_reads_once_in_text() {
    let t = PdfDocument::from_bytes(page())
        .expect("open")
        .extract_text(0)
        .expect("text");
    assert_eq!(t.matches(LINE).count(), 1, "the line reads once: {t:?}");
    assert!(t.contains("(Describe):"), "{t:?}");
}

#[test]
fn test_a_line_below_a_ruled_grid_reads_whole_in_markdown() {
    let md = PdfDocument::from_bytes(page())
        .expect("open")
        .to_markdown(0, &pdf_oxide::converters::ConversionOptions::default())
        .expect("markdown");
    assert_eq!(md.matches(LINE).count(), 1, "the line reads once, whole: {md:?}");
}
