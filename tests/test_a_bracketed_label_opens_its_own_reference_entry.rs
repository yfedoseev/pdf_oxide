//! A reference list sets each entry's label in a column of its own and the
//! entry in a hanging indent beside it, lines a plain line pitch apart. The
//! label opens the entry: each entry is a paragraph, and a citation that
//! opens a wrapped line of body text opens nothing.

use pdf_oxide::converters::ConversionOptions;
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

fn page(entries: &[(&str, &[&str])], body: &[&str]) -> Vec<u8> {
    let mut c = String::new();
    let mut y = 720.0_f32;
    for (label, lines) in entries {
        c.push_str(&format!("BT /F1 10 Tf 72 {y} Td ({label}) Tj ET\n"));
        for l in lines.iter() {
            c.push_str(&format!("BT /F1 10 Tf 130 {y} Td ({l}) Tj ET\n"));
            y -= 14.4;
        }
    }
    y -= 30.0;
    for l in body {
        c.push_str(&format!("BT /F1 10 Tf 72 {y} Td ({l}) Tj ET\n"));
        y -= 14.4;
    }
    build(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
           /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{c}endstream", c.len()).into_bytes(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_vec(),
    ])
}

#[test]
fn test_each_labelled_entry_of_a_reference_list_is_its_own_paragraph() {
    let doc = PdfDocument::from_bytes(page(
        &[
            (
                "[AB09]",
                &[
                    "Ann Brown and Carl Dean. Coding of",
                    "words in a long list. Journal, 2009.",
                ],
            ),
            (
                "[CD10]",
                &[
                    "Carl Dean and Eve Fox. Decoding of",
                    "words in a short list. Journal, 2010.",
                ],
            ),
            ("[EF11]", &["Eve Fox. Lists of words, 2011."]),
        ],
        &[],
    ))
    .expect("open");
    let md = doc
        .to_markdown(0, &ConversionOptions::default())
        .expect("md");
    for label in ["[AB09]", "[CD10]", "[EF11]"] {
        let line = md.lines().find(|l| l.starts_with(label));
        assert!(line.is_some(), "{label} opens a paragraph of its own: {md}");
    }
    assert!(!md.contains("2009. [CD10]") && !md.contains("2010. [EF11]"), "no run-on: {md}");
}

#[test]
fn test_a_citation_that_opens_a_wrapped_line_of_body_text_opens_nothing() {
    let doc = PdfDocument::from_bytes(page(
        &[],
        &[
            "The proof of the second lemma follows the argument given in",
            "[12] and then the same steps as before apply to the whole of",
            "the remaining cases of the statement.",
        ],
    ))
    .expect("open");
    let md = doc
        .to_markdown(0, &ConversionOptions::default())
        .expect("md");
    assert!(md.contains("given in [12] and then"), "one paragraph: {md}");
}

/// The last line of an entry opens with an italic run set a point or two off
/// the hanging indent: it is still the entry's own line.
#[test]
fn test_an_entry_line_opening_with_an_italic_run_off_the_indent_stays_in_its_entry() {
    let mut c = String::new();
    let mut y = 720.0_f32;
    for (label, first, ital, rest) in [
        (
            "[AB09]",
            "Ann Brown and Carl Dean. Coding of words in a long list.",
            "Journal of Lists",
            ", 55(7):2991, 2009.",
        ),
        (
            "[CD10]",
            "Carl Dean and Eve Fox. Decoding of words in a short list.",
            "Journal of Words",
            ", 56(10):5245, 2010.",
        ),
    ] {
        c.push_str(&format!("BT /F1 10 Tf 72 {y} Td ({label}) Tj ET\n"));
        c.push_str(&format!("BT /F1 10 Tf 130 {y} Td ({first}) Tj ET\n"));
        y -= 14.4;
        c.push_str(&format!("BT /F2 10 Tf 128.3 {y} Td ({ital}) Tj ET\n"));
        c.push_str(&format!("BT /F1 10 Tf 215 {y} Td ({rest}) Tj ET\n"));
        y -= 14.4;
    }
    let pdf = build(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
           /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> /Contents 4 0 R >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{c}endstream", c.len()).into_bytes(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_vec(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Oblique /Encoding /WinAnsiEncoding >>"
            .to_vec(),
    ]);
    let doc = PdfDocument::from_bytes(pdf).expect("open");
    let md = doc
        .to_markdown(0, &ConversionOptions::default())
        .expect("md");
    assert!(
        md.contains("a long list. Journal of Lists")
            || md.contains("a long list. *Journal of Lists"),
        "kept in its entry: {md}"
    );
    assert!(
        md.lines().any(|l| l.starts_with("[CD10]")),
        "next entry opens a paragraph: {md}"
    );
}
