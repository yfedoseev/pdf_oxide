//! A handout page of slides: a title slide, then a slide with its title, a
//! figure and, at the slide's foot, a source credit (`(Author et al., 2016)`)
//! set at the slide title's size in two runs, with only the running foot
//! under it. The credit names no section: Markdown made it a third-level
//! heading. The slide's title stays one. Invented text, the geometry of a
//! real page.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    let run = |font: &str, size: f32, x: f32, y: f32, text: &str| {
        format!("BT /{font} {size} Tf 1 0 0 1 {x} {y} Tm ({text}) Tj ET\n")
    };
    let mut c = String::new();
    c.push_str(&run("F1", 15.97, 218.52, 662.55, "HB-201 - Harbour craft"));
    c.push_str(&run("F1", 15.97, 172.90, 631.33, "1.2. Present uses and results"));
    c.push_str(&run("F1", 10.21, 261.29, 553.56, "Ada Lindqvist"));
    c.push_str(&run("F1", 10.21, 227.65, 536.61, "harbour.example/hb201/"));
    c.push_str(&run("F1", 10.21, 227.81, 519.65, "Sat Mar 9 06:12:38 UTC 2019"));
    c.push_str(&run("F1", 9.64, 108.95, 409.47, "16"));
    c.push_str(&run("F1", 9.64, 144.50, 409.47, "Lindqvist, Moreau, Okafor, Silva"));
    c.push_str(&run("F1", 11.67, 93.99, 369.02, "Boat detection and outlines"));
    for k in 0..8 {
        c.push_str(&run(
            "F1",
            9.5,
            110.0,
            320.0 - 22.0 * k as f32,
            "a label of the figure in the body size",
        ));
    }
    c.push_str(&run("F1", 11.67, 387.03, 34.42, "(Lindqvist et al., "));
    c.push_str(&run("F1", 11.67, 472.64, 34.42, "2016)"));
    c.push_str(&run("F1", 5.84, 35.60, 13.99, "Ada Lindqvist"));
    c.push_str(&run(
        "F1",
        5.84,
        213.95,
        13.99,
        "HB-201 - Harbour craft / 1.2. Present uses and results",
    ));
    c.push_str(&run("F1", 5.84, 541.08, 13.99, "1 / 23"));
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Contents 4 0 R \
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
fn test_a_source_credit_at_a_slides_foot_is_no_heading() {
    let md = PdfDocument::from_bytes(page())
        .expect("open")
        .to_markdown(0, &ConversionOptions::default())
        .expect("markdown");
    assert!(
        !md.lines()
            .any(|l| l.starts_with('#') && l.contains("Lindqvist et al.")),
        "the credit is no heading: {md}"
    );
}

/// The slide's title, with the credit under it, stays a heading.
#[test]
fn test_a_slide_title_over_its_source_credit_stays_a_heading() {
    let md = PdfDocument::from_bytes(page())
        .expect("open")
        .to_markdown(0, &ConversionOptions::default())
        .expect("markdown");
    assert!(
        md.lines()
            .any(|l| l.starts_with('#') && l.contains("Boat detection")),
        "the slide's title is a heading: {md}"
    );
}
