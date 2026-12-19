//! A waveform chart: a grid of thin rules, ten rows by eight columns, with
//! its axis figures beside and under it and two notes written over the
//! grid on white boxes, each note's lines running across several of the
//! grid's columns. The grid is the chart's, not a table's: lines of text
//! that run across its rules are not cut into cells. Invented text.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    // Page space from the top, as the chart was measured; flipped below.
    let top = |y: f32| 792.0 - y;
    let run = |size: f32, x: f32, y: f32, text: &str| {
        format!("BT /F1 {size} Tf 1 0 0 1 {x} {:.2} Tm ({text}) Tj ET\n", top(y))
    };
    let mut c = String::new();
    c.push_str("0.45 w\n");
    for k in 0..9 {
        let x = 213.3 + 25.675 * k as f32;
        c.push_str(&format!("{x:.2} {:.2} m {x:.2} {:.2} l S\n", top(541.8), top(685.9)));
    }
    for k in 0..11 {
        let y = 541.8 + 14.41 * k as f32;
        c.push_str(&format!("213.3 {:.2} m 418.7 {:.2} l S\n", top(y), top(y)));
    }
    // The curve: up from the origin, then down to the right.
    c.push_str(&format!(
        "1.4 w 214 {:.2} m 236 {:.2} l 300 {:.2} l 418 {:.2} l S\n",
        top(685.2),
        top(543.0),
        top(610.0),
        top(668.0)
    ));
    // White boxes behind the two notes.
    c.push_str(&format!("1 1 1 rg 307.8 {:.2} 99.9 30.4 re f 255.9 {:.2} 87.5 11.7 re f 283.6 {:.2} 94.7 11.7 re f 0 0 0 rg\n", top(593.1), top(556.2), top(613.8)));
    c.push_str(&run(8.0, 258.2, 553.0, "CREST LEVEL AT 8 us"));
    c.push_str(&run(8.0, 310.2, 571.1, "SPREAD TIME (tS) IS TAKEN"));
    c.push_str(&run(8.0, 310.2, 581.0, "AS THE MOMENT WHEN THE"));
    c.push_str(&run(8.0, 310.2, 591.1, "CREST FALLS BACK = 8 us"));
    c.push_str(&run(8.0, 286.0, 610.6, "MIDDLE LEVEL /2 AT 20 us"));
    for (k, v) in [
        "100", "90", "80", "70", "60", "50", "40", "30", "20", "10", "0",
    ]
    .iter()
    .enumerate()
    {
        c.push_str(&run(8.0, 200.7, 546.1 + 14.41 * k as f32, v));
    }
    for (k, v) in ["0", "20", "40", "60", "80"].iter().enumerate() {
        c.push_str(&run(8.0, 211.4 + 51.35 * k as f32, 695.0, v));
    }
    c.push_str(&run(8.0, 295.2, 705.4, "t, TIME (us)"));
    c.push_str(&run(9.0, 230.2, 716.9, "Figure 5. 8 x 20 us Wave Shape"));
    for k in 0..10 {
        c.push_str(&run(
            10.0,
            72.0,
            90.0 + 12.0 * k as f32,
            "a line of running text above the chart that reads on as prose",
        ));
    }
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
          /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{c}\nendstream", c.len()).into_bytes(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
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

#[test]
fn test_labels_written_across_a_chart_grid_make_no_table() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let md = doc
        .to_markdown(0, &ConversionOptions::default())
        .expect("md");
    assert!(!md.lines().any(|l| l.trim_start().starts_with('|')), "no table: {md}");
    assert!(md.contains("AS THE MOMENT WHEN THE"), "a note's line reads whole: {md}");
}
