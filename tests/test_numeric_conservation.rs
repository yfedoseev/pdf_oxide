//! No surface may invent a number the page does not draw.
//!
//! This is a conservation oracle, not an expected-value test: it needs no
//! ground truth and encodes no answer. It reads the digit runs the page
//! actually draws, reads the digit runs a surface emits, and asserts the
//! second set is contained in the first.
//!
//! It is the only kind of assertion that can catch a **plausible** wrong
//! answer. A cell split and rejoined on whitespace can turn `29` and `341`
//! into `29341`, or `5,25` into `5 25` — both well-formed, and no consumer
//! reading the output can tell either is wrong. Conservation can.
//!
//! ISO 32000-1:2008 §9.4.4 makes the glyph displacement the only thing that
//! moves the pen, so the digits a page draws are fixed by its content stream
//! before any table structure is inferred. Whether a run of them is one number
//! or two is a question about that stream, not about the grid a detector
//! guessed afterwards.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// Every maximal run of digits and the separators that may sit *inside* a
/// number, as drawn. A separator only counts when digits stand on both sides
/// of it, so a trailing comma ends the run.
fn numeric_runs(s: &str) -> Vec<String> {
    let chars: Vec<char> = s.chars().collect();
    let mut runs = Vec::new();
    let mut i = 0usize;
    while i < chars.len() {
        if !chars[i].is_ascii_digit() {
            i += 1;
            continue;
        }
        let start = i;
        // A digit, or a separator with digits on both sides of it, continues
        // the run; anything else ends it.
        while i < chars.len() {
            let inner_separator = matches!(chars[i], ',' | '.' | '\u{202F}' | '\u{00A0}')
                && chars.get(i + 1).is_some_and(char::is_ascii_digit);
            if !chars[i].is_ascii_digit() && !inner_separator {
                break;
            }
            i += 1;
        }
        runs.push(chars[start..i].iter().collect());
    }
    runs
}

fn advance_mille(c: char) -> u32 {
    match c {
        '.' | ',' | ' ' => 278,
        _ => 556,
    }
}

fn text_width(s: &str, size: f32) -> f32 {
    s.chars().map(|c| advance_mille(c) as f32).sum::<f32>() / 1000.0 * size
}

fn widths_array() -> String {
    (32u8..=126)
        .map(|c| advance_mille(c as char).to_string())
        .collect::<Vec<_>>()
        .join(" ")
}

fn build_pdf(content: Vec<u8>) -> Vec<u8> {
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
           /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_vec(),
        [
            format!("<< /Length {} >>\nstream\n", content.len()).into_bytes(),
            content,
            b"\nendstream".to_vec(),
        ]
        .concat(),
        format!(
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica \
             /FirstChar 32 /LastChar 126 /Widths [{}] >>",
            widths_array()
        )
        .into_bytes(),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(body);
        pdf.extend_from_slice(b"\nendobj\n");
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

/// A fully ruled clinical-style table whose value column holds numbers with
/// decimal commas, thousands spaces, and a pair of adjacent cells whose
/// digits would read as one number if the two were ever joined.
fn clinical_table() -> Vec<u8> {
    let rows: [(&str, &str, &str); 4] = [
        ("Garanties", "Montant", "Taux"),
        ("Credit", "21 500", "5,25"),
        ("Duree", "29", "341"),
        ("Total", "1 234,56", "7,5"),
    ];
    let mut c = String::new();
    for y in [710.0f32, 690.0, 670.0, 650.0, 630.0] {
        c.push_str(&format!("0.7 w 95 {y} m 470 {y} l S\n"));
    }
    for x in [95.0f32, 250.0, 360.0, 470.0] {
        c.push_str(&format!("0.7 w {x} 630 m {x} 710 l S\n"));
    }
    c.push_str("BT /F1 9 Tf\n");
    for (i, (a, b, d)) in rows.iter().enumerate() {
        let y = 695.0 - i as f32 * 20.0;
        for (col_x, cell) in [(100.0f32, a), (255.0, b), (365.0, d)] {
            c.push_str(&format!("1 0 0 1 {col_x:.2} {y:.2} Tm ({cell}) Tj\n"));
        }
    }
    c.push_str("ET\n");
    let _ = text_width("", 9.0);
    c.into_bytes()
}

/// The numbers the page draws, read from its own spans.
fn drawn_runs(doc: &PdfDocument) -> Vec<String> {
    doc.extract_spans(0)
        .expect("spans")
        .iter()
        .flat_map(|s| numeric_runs(&s.text))
        .collect()
}

/// Assert every number a surface emits was drawn on the page.
fn assert_conserved(name: &str, drawn: &[String], out: &str) {
    let mut invented = Vec::new();
    for run in numeric_runs(out) {
        if !drawn.contains(&run) {
            invented.push(run);
        }
    }
    assert!(
        invented.is_empty(),
        "{name} emitted numbers the page never draws: {invented:?}\n\
         drawn: {drawn:?}\n--- output ---\n{out}"
    );
}

/// The oracle itself, over every surface.
#[test]
fn test_no_surface_invents_a_number() {
    let pdf = build_pdf(clinical_table());
    let doc = PdfDocument::from_bytes(pdf).expect("open fixture");
    let drawn = drawn_runs(&doc);
    assert!(drawn.contains(&"5,25".to_string()), "the fixture must draw 5,25; got {drawn:?}");
    let opts = ConversionOptions::default();
    assert_conserved("extract_text", &drawn, &doc.extract_text(0).expect("extract_text"));
    assert_conserved("to_markdown", &drawn, &doc.to_markdown(0, &opts).expect("to_markdown"));
    assert_conserved("to_html", &drawn, &doc.to_html(0, &opts).expect("to_html"));
}

/// The named instance: a decimal comma must not become a space. This is what
/// `5,25` → `5 25` looks like, and conservation catches it because `5` and
/// `25` are not runs the page draws.
#[test]
fn test_decimal_comma_does_not_become_a_space() {
    let pdf = build_pdf(clinical_table());
    let doc = PdfDocument::from_bytes(pdf).expect("open fixture");
    let opts = ConversionOptions::default();
    for (name, out) in [
        ("extract_text", doc.extract_text(0).expect("text")),
        ("to_markdown", doc.to_markdown(0, &opts).expect("markdown")),
        ("to_html", doc.to_html(0, &opts).expect("html")),
    ] {
        assert!(out.contains("5,25"), "{name} lost a decimal comma:\n{out}");
        assert!(!out.contains("5 25"), "{name} turned a decimal comma into a space:\n{out}");
    }
}

/// **A known divergence, asserted so it cannot be lost.**
///
/// The table path drops the leading group of a number written with a
/// thousands space. The same page proves it is the table path and nothing
/// else: with its ruling lines removed, so no table is detected, the value
/// survives whole.
///
/// ```text
/// unruled   Total 1 234,56 7,5
/// ruled     Total 234,56 7,5
/// ```
///
/// This is an earlier report's stated mechanism — *"the cells are being split and
/// re-joined on whitespace/position without regard to the numeric token
/// boundaries the page draws"* — and `1 234,56` is one span, 35.03 pt wide,
/// wholly inside one column, before the cell builder touches it.
///
/// The conservation oracle above cannot see this one. An ASCII space between
/// digits is a thousands separator in `1 234,56` and a cell boundary in
/// `21 500 5,25`, and no reader can be right about both, so `numeric_runs`
/// ends a run at one. Reading `1` and `234,56` as separate drawn runs makes
/// the dropped group invisible to conservation — the limit of the oracle,
/// and the reason this case needs its own assertion.
///
/// A space-separated thousands group survives the table path.
///
/// This test used to assert the opposite, and its own doc comment said so:
/// "the assertion is on the divergence itself; when the table path stops
/// dropping the group this test fails, and its removal is the fix's last
/// step." That step is taken here.
///
/// `strip_form_numbering_artifacts` read a leading `digit + space` as a form
/// row number and removed it, which is exactly the shape of a space-grouped
/// number — ISO 31-0 and the SI brochure both give the space as the thousands
/// separator, and it is ordinary in French, Russian and Scandinavian
/// typesetting. So `1 234,56` came out as `234,56`: a well-formed number, off
/// by a factor of a thousand, with nothing in the output to say so.
///
/// The discriminator is the group width — a thousands group is exactly three
/// digits — so `1 12111 - Foo` is still stripped and `1 234,56` is not. The
/// unit cases for that live beside the rule in
/// `spatial_table_detector::tests`.
#[test]
fn test_space_grouped_thousand_survives_the_table_path() {
    let pdf = build_pdf(clinical_table());
    let doc = PdfDocument::from_bytes(pdf).expect("open fixture");
    let drawn = drawn_runs(&doc);
    assert!(
        doc.extract_spans(0)
            .expect("spans")
            .iter()
            .any(|s| s.text.contains("1 234,56")),
        "premise: the page must draw the value whole; got {drawn:?}"
    );

    // The fixture has ruling lines, so this goes through the table path — the
    // one that dropped the group. Without them the value already survived,
    // which is what localised the loss.
    let out = doc.extract_text(0).expect("text");
    assert!(
        out.contains("1 234,56"),
        "the thousands group must survive the table path:\n{out}"
    );
    assert_conserved("extract_text", &drawn, &out);
}

/// The oracle must be able to fail, or it guards nothing. Two adjacent cells
/// holding `29` and `341` joined into `29341` is exactly the corruption it
/// exists for, and this checks the detector — not the pipeline — sees it.
#[test]
fn test_oracle_rejects_an_invented_number() {
    let drawn: Vec<String> = ["29".to_string(), "341".to_string(), "5,25".to_string()].into();
    assert_eq!(numeric_runs("29341"), vec!["29341".to_string()]);
    assert!(
        !drawn.contains(&"29341".to_string()),
        "a joined pair must not be mistaken for a drawn run"
    );
    // And a run that IS drawn passes.
    assert!(drawn.contains(&numeric_runs("value 5,25 here")[0]));
}

/// The reader must not treat a trailing separator as part of the number, or
/// `21 500,` at a sentence end would look invented.
#[test]
fn test_trailing_separator_is_not_part_of_the_number() {
    assert_eq!(numeric_runs("total 341, and"), vec!["341".to_string()]);
    assert_eq!(numeric_runs("5,25."), vec!["5,25".to_string()]);
    assert_eq!(
        numeric_runs("1 234,56 and 29"),
        vec!["1".to_string(), "234,56".to_string(), "29".to_string()]
    );
}
