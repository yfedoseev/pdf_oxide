//! A small fraction set in a line of prose, its numerator drawn in pieces, is
//! read numerator first, then denominator, on every surface.
//!
//! The geometry is a TeX text-style fraction: a 6.97 pt numerator `2-5k`
//! raised 3.92 pt and drawn as four runs, a rule, then a 6.97 pt denominator
//! `2` lowered 3.43 pt and centred under the numerator, so it starts left of
//! the numerator's third run. The first two runs of the numerator stand
//! within an em of the word before the fraction and were moved onto its
//! baseline as its superscript; the last two, too far from it, stayed raised.
//! Split over two baselines, the numerator read `2-` and then `5k` with the
//! denominator between them: `2- 25k`, a different number.

mod common;

use common::one_page;
use common::text_pages::width;
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// Helvetica advances for the glyphs of the formula, in points.
fn adv(text: &str, size: f32) -> f32 {
    text.chars()
        .map(|c| match c {
            '-' => 333.0 * size / 1000.0,
            '|' => 260.0 * size / 1000.0,
            '(' | ')' => 333.0 * size / 1000.0,
            '+' => 584.0 * size / 1000.0,
            _ => width(&c.to_string(), size),
        })
        .sum()
}

fn page() -> Vec<u8> {
    let (body, small) = (9.96_f32, 6.97_f32);
    let (x0, y) = (134.77_f32, 532.84_f32);
    let lead = "and k is small, then the graph has at least";
    let lead_end = x0 + width(lead, body);
    // The numerator, four runs a script's rise over the line.
    let num_y = y + 3.92;
    let mut x = lead_end + 4.76;
    let mut runs = String::new();
    let num_start = x;
    for piece in ["2", "-", "5", "k"] {
        runs.push_str(&format!("BT /F1 {small} Tf 1 0 0 1 {x:.2} {num_y:.2} Tm ({piece}) Tj ET\n"));
        x += adv(piece, small);
    }
    let num_end = x;
    // The rule over the denominator, then the denominator centred under it.
    let den_x = (num_start + num_end) / 2.0 - adv("2", small) / 2.0;
    let den_y = y - 3.43;
    let after = num_end + 1.4;
    let content = format!(
        "BT /F1 {body} Tf 1 0 0 1 {x0} 556.75 Tm (Let the graph be a brace and let n be the number of its) Tj ET\n\
         BT /F1 {body} Tf 1 0 0 1 {x0} 544.80 Tm (cubic vertices, with n equal to k times the number of all) Tj ET\n\
         BT /F1 {body} Tf 1 0 0 1 {x0} {y} Tm ({lead}) Tj ET\n\
         {runs}\
         q 0.398 w {num_start:.2} {rule_y:.2} m {num_end:.2} {rule_y:.2} l S Q\n\
         BT /F1 {small} Tf 1 0 0 1 {den_x:.2} {den_y:.2} Tm (2) Tj ET\n\
         BT /F1 {body} Tf 1 0 0 1 {after:.2} {y} Tm (|V\\(G\\)| + 1 thin edges.) Tj ET\n\
         BT /F1 {body} Tf 1 0 0 1 {x0} 510.00 Tm (The bound is sharp for every planar brace of this kind.) Tj ET\n",
        rule_y = y + 2.49,
    );
    one_page(&content)
}

/// `raw` with spaces and markup removed.
fn plain(raw: &str) -> String {
    let mut plain = String::new();
    let mut in_tag = false;
    for c in raw.chars() {
        match c {
            '<' => in_tag = true,
            '>' => in_tag = false,
            _ if !in_tag && !c.is_whitespace() => plain.push(c),
            _ => {},
        }
    }
    plain
}

#[test]
fn test_a_fraction_in_a_line_reads_its_numerator_before_its_denominator() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let opts = ConversionOptions::default();
    let surfaces = [
        ("text", doc.extract_text(0).expect("text")),
        ("markdown", doc.to_markdown(0, &opts).expect("markdown")),
        ("html", doc.to_html(0, &opts).expect("html")),
    ];
    for (name, out) in &surfaces {
        let pos = |s: &str| {
            out.find(s)
                .unwrap_or_else(|| panic!("{name}: {s:?} lost: {out:?}"))
        };
        let (lead, rest, next) = (pos("at least"), pos("|V"), pos("The bound is sharp"));
        // The numerator is read whole where it stands in the line.
        let formula = plain(&out[lead + "at least".len()..rest]);
        assert!(
            formula.starts_with("2-5k"),
            "{name}: the numerator is read whole: {formula:?} in {out:?}"
        );
        // Its denominator follows it, in the line or after it, before the
        // next line of the page.
        let after = plain(&out[lead + "at least".len()..next]);
        assert!(
            formula == "2-5k2" || after.ends_with("edges.2"),
            "{name}: the denominator follows the numerator: {after:?} in {out:?}"
        );
    }
}
