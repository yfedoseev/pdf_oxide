//! Annotation (widget/field) text is present in the plain-text assembly and
//! absent from the coordinate pipelines — the documented asymmetry.
//!
//! A form's field value is drawn by its appearance stream, not by the page
//! content. `extract_text` (and the converters) walk `/Annots` and include
//! the value; the coordinate pipelines (`extract_chars`, `extract_spans`,
//! `extract_words`, `extract_text_lines`) read only the page content. The
//! binding documents this; this test locks the behavior so a silent change
//! to either side fails loudly instead of drifting from the docs.
//!
//! Fixture (built in code, synthetic): one page drawing `Field:` in content;
//! one `/Tx` widget with `/V (Hello)` and an `/AP /N` appearance form
//! XObject drawing `Hello` with an indirect font reference — the shape a
//! filled form has when the page content does not draw the value.

use pdf_oxide::PdfDocument;

fn widget_appearance_pdf() -> Vec<u8> {
    let page_content = b"BT /F1 12 Tf 72 700 Td (Field:) Tj ET\n";
    let appearance = b"BT /F1 10 Tf 0 0 Td (Hello) Tj ET\n";

    let objs: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
           /Resources << /Font << /F1 4 0 R >> >> \
           /Contents 6 0 R /Annots [7 0 R] >>"
            .to_vec(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica \
           /Encoding /WinAnsiEncoding >>"
            .to_vec(),
        // The appearance form XObject drawing the field value.
        {
            let mut o = format!(
                "<< /Type /XObject /Subtype /Form /BBox [0 0 100 20] \
                 /Resources << /Font << /F1 4 0 R >> >> /Length {} >>\nstream\n",
                appearance.len()
            )
            .into_bytes();
            o.extend_from_slice(appearance);
            o.extend_from_slice(b"\nendstream");
            o
        },
        {
            let mut o = format!("<< /Length {} >>\nstream\n", page_content.len()).into_bytes();
            o.extend_from_slice(page_content);
            o.extend_from_slice(b"\nendstream");
            o
        },
        b"<< /Type /Annot /Subtype /Widget /FT /Tx /T (fld) /V (Hello) \
           /Rect [100 700 200 712] /DA (/F1 10 Tf 0 g) \
           /AP << /N 5 0 R >> >>"
            .to_vec(),
    ];

    let mut out = b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objs.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
    }
    let xref_pos = out.len();
    out.extend_from_slice(format!("xref\n0 {}\n", objs.len() + 1).as_bytes());
    out.extend_from_slice(b"0000000000 65535 f \n");
    for off in offsets {
        out.extend_from_slice(format!("{:010} 00000 n \n", off).as_bytes());
    }
    out.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{}\n%%EOF\n",
            objs.len() + 1,
            xref_pos
        )
        .as_bytes(),
    );
    out
}

#[test]
fn test_annotation_value_in_text_but_not_in_coordinate_pipelines() {
    let pdf = widget_appearance_pdf();
    let doc = PdfDocument::from_bytes(pdf).expect("open fixture");

    // The plain-text assembly includes the annotation value.
    let text = doc.extract_text(0).expect("extract_text");
    assert!(
        text.contains("Hello"),
        "extract_text must include the widget value; got {text:?}"
    );
    assert!(
        text.contains("Field:"),
        "extract_text must include the page content too; got {text:?}"
    );

    // The coordinate pipelines are page-content only.
    let chars: String = doc
        .extract_chars(0)
        .expect("extract_chars")
        .iter()
        .map(|c| c.char)
        .collect();
    assert!(
        !chars.contains("Hello"),
        "extract_chars must omit the widget value (page-content only, as \
         documented); got {chars:?}"
    );
    assert!(
        chars.contains("Field:"),
        "extract_chars must include the page content; got {chars:?}"
    );

    let spans: Vec<String> = doc
        .extract_spans(0)
        .expect("extract_spans")
        .iter()
        .map(|s| s.text.clone())
        .collect();
    assert!(
        !spans.iter().any(|s| s.contains("Hello")),
        "extract_spans must omit the widget value; got {spans:?}"
    );

    let words: Vec<String> = doc
        .extract_words(0)
        .expect("extract_words")
        .iter()
        .map(|w| w.text.clone())
        .collect();
    assert!(
        !words.iter().any(|w| w.contains("Hello")),
        "extract_words must omit the widget value; got {words:?}"
    );

    let lines: Vec<String> = doc
        .extract_text_lines(0)
        .expect("extract_text_lines")
        .iter()
        .map(|l| l.text.clone())
        .collect();
    assert!(
        !lines.iter().any(|l| l.contains("Hello")),
        "extract_text_lines must omit the widget value; got {lines:?}"
    );
}