//! A form XObject with fonts of its own changes the fonts its content
//! selects, and only inside it: a name the form gives another font selects
//! that font in the form and the page's font again after it, through nested
//! forms too (ISO 32000-1:2008 §7.8.3: a form's resources are its own).
//!
//! The page's `/F1` is Helvetica. Form A names `/F1` Times-Roman and draws
//! form B, whose `/F2` is Courier and whose text also selects `/F1`. Between
//! the forms the page selects `/F1` again. Each run is read with the font it
//! was drawn in: Helvetica on the page before, between and after the forms,
//! Times-Roman in A (and in B, which inherits A's `/F1`), Courier in B's
//! `/F2` run.

use pdf_oxide::PdfDocument;

fn pdf() -> Vec<u8> {
    let form_b =
        "BT /F2 10 Tf 0 0 Td (inner courier) Tj ET BT /F1 10 Tf 0 -12 Td (inner inherited) Tj ET";
    let form_a = "BT /F1 10 Tf 0 0 Td (outer times) Tj ET q 1 0 0 1 0 -40 cm /FmB Do Q";
    let page = "BT /F1 12 Tf 72 720 Td (page before) Tj ET \
                q 1 0 0 1 72 650 cm /FmA Do Q \
                BT /F1 12 Tf 72 560 Td (page between) Tj ET \
                q 1 0 0 1 300 650 cm /FmA Do Q \
                BT /F1 12 Tf 72 500 Td (page after) Tj ET";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> /XObject << /FmA 6 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{page}\nendstream", page.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
        format!(
            "<< /Type /XObject /Subtype /Form /BBox [0 -60 200 20] \
             /Resources << /Font << /F1 7 0 R >> /XObject << /FmB 8 0 R >> >> /Length {} >>\nstream\n{form_a}\nendstream",
            form_a.len()
        ),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Times-Roman >>".to_string(),
        format!(
            "<< /Type /XObject /Subtype /Form /BBox [0 -20 200 20] \
             /Resources << /Font << /F2 9 0 R >> >> /Length {} >>\nstream\n{form_b}\nendstream",
            form_b.len()
        ),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Courier >>".to_string(),
    ];
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
    }
    let xref = out.len();
    out.extend_from_slice(
        format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1).as_bytes(),
    );
    for off in &offsets {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            objects.len() + 1
        )
        .as_bytes(),
    );
    out
}

#[test]
fn test_each_run_is_read_in_the_font_its_form_or_page_selects() {
    let doc = PdfDocument::from_bytes(pdf()).unwrap();
    let spans = doc.extract_spans(0).unwrap();
    let font_of = |text: &str| -> Vec<String> {
        spans
            .iter()
            .filter(|s| s.text.contains(text))
            .map(|s| s.font_name.clone())
            .collect()
    };
    for page_run in ["page before", "page between", "page after"] {
        let fonts = font_of(page_run);
        assert!(
            !fonts.is_empty() && fonts.iter().all(|f| f.contains("Helvetica")),
            "{page_run}: {fonts:?}"
        );
    }
    for (run, font) in [
        ("outer times", "Times"),
        ("inner inherited", "Times"),
        ("inner courier", "Courier"),
    ] {
        let fonts = font_of(run);
        assert_eq!(fonts.len(), 2, "{run} is drawn twice: {fonts:?}");
        assert!(fonts.iter().all(|f| f.contains(font)), "{run}: {fonts:?}");
    }
}
