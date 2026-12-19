//! A one-glyph fraction set in a line of prose is read numerator first,
//! whichever way its denominator's left edge falls.
//!
//! The geometry is a TeX text-style fraction: a 7.97 pt numerator raised
//! 4.3 pt over a 10.91 pt line and a 7.97 pt denominator lowered 4.06 pt,
//! both centred on the fraction's axis, with tight punctuation 1.2 pt after
//! the stack. In the first line the denominator is as wide as the numerator
//! and drawn a hundredth of a point further left (a producer's rounding); in
//! the second it is wider than the numerator and starts left of it. Read by
//! left edge, each denominator came first: `5 3,` and `w1 .`.

mod common;

use common::one_page;
use common::text_pages::width;
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    let (body, small) = (10.91_f32, 7.97_f32);
    let x0 = 69.11_f32;
    let (y1, y2) = (600.0_f32, 587.0_f32);
    let run = |x: f32, y: f32, size: f32, text: &str| {
        format!("BT /F1 {size} Tf 1 0 0 1 {x:.2} {y:.2} Tm ({text}) Tj ET\n")
    };
    let mut content = String::new();
    content.push_str(&run(
        x0,
        y1 + 13.0,
        body,
        "The next lemma fixes the weights of the two halves of the grid so that",
    ));
    // Line one: `3` over `5`, the `5` drawn 0.01 pt left of the `3`.
    let lead = "Lemma 3. With the real part of a set to";
    content.push_str(&run(x0, y1, body, lead));
    let num_x = x0 + width(lead, body) + 4.2;
    content.push_str(&run(num_x, y1 + 4.3, small, "3"));
    content.push_str(&run(num_x - 0.01, y1 - 4.06, small, "5"));
    content.push_str(&run(
        num_x + width("1", small) + 1.2,
        y1,
        body,
        ", the other part is zero and each block",
    ));
    // Line two: `1` over a wider `w` centred under it.
    let lead = "holds the same count, and the ratio is";
    content.push_str(&run(x0, y2, body, lead));
    let num_x = x0 + width(lead, body) + 4.2;
    let (wn, wd) = (width("1", small), width("w", small));
    content.push_str(&run(num_x, y2 + 4.3, small, "1"));
    content.push_str(&run(num_x + (wn - wd) / 2.0, y2 - 4.06, small, "w"));
    content.push_str(&run(
        num_x + wn.max(wd) + 1.2,
        y2,
        body,
        ". The rest of the page follows from this.",
    ));
    content.push_str(&run(
        x0,
        y2 - 13.0,
        body,
        "Every later bound is taken over the same blocks in the same order.",
    ));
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
fn test_a_numerator_over_a_centred_denominator_is_read_first() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let text = doc.extract_text(0).expect("text");
    // Numerator, then denominator, on the line or broken between them.
    let flat = plain(&text);
    assert!(flat.contains("setto35,"), "the first fraction reads 3 then 5: {text:?}");
    assert!(flat.contains("ratiois1w."), "the second fraction reads 1 then w: {text:?}");

    // Markdown and HTML read each numerator where it stands and its
    // denominator after the line, before the next line's text. They did so
    // before this fix as well: this half guards that order, it was not red.
    let opts = ConversionOptions::default();
    for (name, out) in [
        ("markdown", doc.to_markdown(0, &opts).expect("markdown")),
        ("html", doc.to_html(0, &opts).expect("html")),
    ] {
        let flat = plain(&out);
        for (lead, num, den, next) in [
            ("setto", "3", "5", "holdsthesame"),
            ("ratiois", "1", "w", "Everylater"),
        ] {
            let at = flat
                .find(lead)
                .unwrap_or_else(|| panic!("{name}: {lead:?} lost: {out:?}"))
                + lead.len();
            let end = flat
                .find(next)
                .unwrap_or_else(|| panic!("{name}: {next:?} lost: {out:?}"));
            let span = &flat[at..end];
            assert!(span.starts_with(num), "{name}: numerator first after {lead:?}: {span:?}");
            assert!(
                span[num.len()..].starts_with(den) || span.ends_with(den),
                "{name}: the denominator follows it, in the line or after it: {span:?}"
            );
        }
    }
}
