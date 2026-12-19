//! A title set over two lines — one size and weight, one heading-leading
//! apart, flush on a shared edge or centred alike — is one heading.
//!
//! A title page sets its title large over two lines, right-aligned or
//! centred, the second word alone on its line (`Measuring Every` / `Thing`).
//! Each new baseline in a heading ended it, and the two lines were rejoined
//! only when the second read as a wrap in words (lowercase, a connector):
//! the title became two `#` headings. The geometry says it is one: the
//! lines share the size and weight and an edge, at heading leading.

use pdf_oxide::PdfDocument;

/// Two 36 pt bold lines, then 11 pt body text. `x` gives each title line's
/// start: right-aligned, centred, or left-aligned layouts.
fn page(first: &str, first_x: f32, second: &str, second_x: f32) -> Vec<u8> {
    let content = format!(
        "BT /F2 36 Tf 1 0 0 1 {first_x} 600 Tm ({first}) Tj ET\n\
         BT /F2 36 Tf 1 0 0 1 {second_x} 560 Tm ({second}) Tj ET\n\
         BT /F1 11 Tf 1 0 0 1 72 480 Tm (The body of the page begins here and runs on.) Tj ET\n\
         BT /F1 11 Tf 1 0 0 1 72 466 Tm (It continues for a second line of body text.) Tj ET"
    );
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_string(),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>"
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

fn one_heading(pdf: Vec<u8>, title: &str) {
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let md = doc.to_markdown(0, &Default::default()).unwrap();
    let headings: Vec<&str> = md.lines().filter(|l| l.starts_with('#')).collect();
    assert_eq!(headings.len(), 1, "one heading: {md}");
    assert!(headings[0].ends_with(title), "the whole title: {md}");
}

#[test]
fn test_a_right_aligned_title_over_two_lines_is_one_heading() {
    // Helvetica-Bold at 36 pt: `Measuring Every` ~ 280 pt, `Thing` ~ 96 pt;
    // both end at x = 400.
    one_heading(page("Measuring Every", 120.0, "Thing", 304.0), "Measuring Every Thing");
}

#[test]
fn test_a_left_aligned_title_over_two_lines_is_one_heading() {
    one_heading(page("Measuring Every", 72.0, "Thing", 72.0), "Measuring Every Thing");
}

/// A title page has no body text of its own: its title and subtitle are
/// measured against the document's body, so they stay headings.
#[test]
fn test_a_title_page_without_body_text_keeps_its_headings() {
    let title = |size: u32, y: u32, text: &str| {
        format!("BT /F2 {size} Tf 1 0 0 1 72 {y} Tm ({text}) Tj ET\n")
    };
    let mut pages = String::new();
    let mut body = String::new();
    for k in 0..30 {
        body.push_str(&format!(
            "BT /F1 10 Tf 1 0 0 1 72 {} Tm (Body line {k} of the chapter, set in the text size.) Tj ET\n",
            740 - 14 * k
        ));
    }
    let title_page = format!(
        "{}{}{}",
        title(48, 600, "Measuring Things"),
        title(20, 540, "A Practical Guide"),
        title(18, 500, "Third Edition")
    );
    let contents = [title_page, body];
    let mut objects = vec![
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 >>".to_string(),
    ];
    for k in 0..2 {
        objects.push(format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {} 0 R \
             /Resources << /Font << /F1 7 0 R /F2 8 0 R >> >> >>",
            5 + k
        ));
    }
    for c in &contents {
        objects.push(format!("<< /Length {} >>\nstream\n{c}\nendstream", c.len()));
    }
    objects.push(
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>".into(),
    );
    objects.push(
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>"
            .into(),
    );
    pages.clear();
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
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let md = doc.to_markdown(0, &Default::default()).unwrap();
    assert!(md.contains("# Measuring Things"), "the title is a heading: {md}");
    assert!(
        md.lines()
            .any(|l| l.starts_with('#') && l.ends_with("A Practical Guide")),
        "the subtitle too: {md}"
    );
}

/// Short headings stacked flush left at heading leading — a menu, a form's
/// section labels — are separate headings: each line ends well short of the
/// page's measure, so none of them wrapped.
#[test]
fn test_short_headings_stacked_flush_left_stay_separate() {
    let content = "BT /F2 20 Tf 1 0 0 1 72 700 Tm (Overview) Tj ET\n\
                   BT /F2 20 Tf 1 0 0 1 72 678 Tm (Features) Tj ET\n\
                   BT /F2 20 Tf 1 0 0 1 72 656 Tm (Pricing) Tj ET\n\
                   BT /F1 11 Tf 1 0 0 1 72 620 Tm (The body of the page runs across the measure of the page, line after line.) Tj ET\n\
                   BT /F1 11 Tf 1 0 0 1 72 606 Tm (A second line of body text follows the first one here.) Tj ET";
    let doc = PdfDocument::from_bytes(raw_page(content)).unwrap();
    let md = doc.to_markdown(0, &Default::default()).unwrap();
    for line in md.lines() {
        let hits = ["Overview", "Features", "Pricing"]
            .iter()
            .filter(|n| line.contains(*n))
            .count();
        assert!(hits <= 1, "distinct headings fused: {line:?} in {md}");
    }
}

/// A page of large text set as its own body — a slide — is not all
/// headings because the document's body elsewhere is smaller.
#[test]
fn test_a_page_of_large_body_text_is_not_all_headings() {
    let mut slide = String::new();
    for k in 0..12 {
        slide.push_str(&format!(
            "BT /F1 24 Tf 1 0 0 1 72 {} Tm (Slide line {k} of large text set as the page body.) Tj ET\n",
            740 - 30 * k
        ));
    }
    let mut body = String::new();
    for k in 0..30 {
        body.push_str(&format!(
            "BT /F1 10 Tf 1 0 0 1 72 {} Tm (Body line {k} of the report in its text size.) Tj ET\n",
            740 - 14 * k
        ));
    }
    let doc = PdfDocument::from_bytes(two_pages(&slide, &body)).unwrap();
    let md = doc.to_markdown(0, &Default::default()).unwrap();
    let headings = md.lines().filter(|l| l.starts_with('#')).count();
    assert!(headings <= 1, "the slide's body lines are not headings: {md}");
}

/// A one-page document of `content`, Helvetica as F1 and Helvetica-Bold F2.
fn raw_page(content: &str) -> Vec<u8> {
    build(&[content.to_string()])
}

fn two_pages(first: &str, second: &str) -> Vec<u8> {
    build(&[first.to_string(), second.to_string()])
}

fn build(contents: &[String]) -> Vec<u8> {
    let n_pages = contents.len();
    let kids: String = (0..n_pages).map(|k| format!("{} 0 R ", 3 + k)).collect();
    let mut objects = vec![
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        format!("<< /Type /Pages /Kids [{kids}] /Count {n_pages} >>"),
    ];
    let fonts = 3 + 2 * n_pages;
    for k in 0..n_pages {
        objects.push(format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {} 0 R \
             /Resources << /Font << /F1 {} 0 R /F2 {} 0 R >> >> >>",
            3 + n_pages + k,
            fonts,
            fonts + 1
        ));
    }
    for c in contents {
        objects.push(format!("<< /Length {} >>\nstream\n{c}\nendstream", c.len()));
    }
    objects.push(
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>".into(),
    );
    objects.push(
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>"
            .into(),
    );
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
