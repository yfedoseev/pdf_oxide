//! Scripts and accents stay on the line of the letters they belong to.
//!
//! ISO 32000-1:2008 §9.4.4 moves glyphs only along the writing direction, so
//! a script, set a fraction of an em off its line by `Td` or a rise (§9.3.7),
//! and an accent drawn as a glyph of its own over its letters are still on
//! the line of the run they sit beside or over. These pages place each piece
//! at the position a mathematics typesetter gives it, in Helvetica (body),
//! Helvetica-Bold and Times-Italic (the letters of a formula):
//!
//! - a subscript list `₁,₁` under a superscript `(0)` stacked over it, drawn
//!   after the rest of the line;
//! - a raised digit after a name whose box runs past its last letter, so the
//!   digit's box reaches into it;
//! - a hat a few ems wide drawn over `QB(Z` before the letters under it.

use pdf_oxide::PdfDocument;

fn page(content: &str) -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R /F2 6 0 R /F3 7 0 R /F4 8 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_string(),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>"
            .to_string(),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Times-Italic /Encoding /WinAnsiEncoding >>"
            .to_string(),
        // Helvetica whose `-` advances as far as a mathematics font's minus.
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding \
         /FirstChar 45 /LastChar 45 /Widths [825] >>"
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

/// One run in font `f` at `size` pt with its origin at (`x`, `y`).
fn run(f: &str, size: f32, x: f32, y: f32, text: &str) -> String {
    let text = text
        .replace('\\', "\\\\")
        .replace('(', "\\(")
        .replace(')', "\\)");
    format!("BT /{f} {size} Tf 1 0 0 1 {x} {y} Tm ({text}) Tj ET\n")
}

fn surfaces(pdf: Vec<u8>) -> [(&'static str, String); 3] {
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let opts = Default::default();
    [
        ("text", doc.extract_text(0).unwrap()),
        ("markdown", doc.to_markdown(0, &opts).unwrap()),
        ("html", doc.to_html(0, &opts).unwrap()),
    ]
}

/// The visible words of `out`, markup and emphasis taken out, one space
/// between words.
fn words(out: &str) -> String {
    let mut plain = String::new();
    let mut in_tag = false;
    for c in out.chars() {
        match c {
            '<' => in_tag = true,
            '>' => {
                in_tag = false;
                plain.push(' ');
            },
            '*' | '_' if !in_tag => {},
            _ if !in_tag => plain.push(c),
            _ => {},
        }
    }
    plain.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// The words of the line or paragraph of `out` that holds `needle`.
fn line_of<'a>(out: &'a str, needle: &str) -> &'a str {
    out.lines().find(|l| l.contains(needle)).unwrap_or_default()
}

/// `₁,₁` under the superscript `(0)` it is stacked with: the subscript list
/// is read after its base, on its line, before the text that follows.
#[test]
fn test_a_subscript_list_under_a_stacked_superscript_stays_beside_its_base() {
    let mut c = String::new();
    c += &run(
        "F1",
        11.96,
        99.36,
        486.5,
        "of the ideal named in the previous section, as stated.",
    );
    c += &run("F1", 11.96, 99.36, 468.91, "The calculation of");
    c += &run("F3", 11.96, 197.6, 468.91, "w");
    c += &run("F1", 7.97, 205.83, 475.02, "(0)");
    c += &run("F1", 11.96, 221.68, 468.91, "is found at once from the formulas");
    c += &run("F1", 7.97, 205.51, 465.98, "1");
    c += &run("F1", 7.97, 209.74, 465.98, ",");
    c += &run("F1", 7.97, 212.09, 465.98, "1");
    c += &run(
        "F1",
        11.96,
        72.0,
        451.34,
        "and the next line of the paragraph follows below it.",
    );
    for (surface, out) in surfaces(page(&c)) {
        let line = words(line_of(&out, "The calculation of"));
        let base = line.find('w').expect("the base");
        let rest = line
            .find("is found")
            .unwrap_or_else(|| panic!("{surface}: {out}"));
        let list = line[base..rest].replace(' ', "");
        assert!(
            list.contains("1,1"),
            "{surface}: the subscript list is read beside its base, before the text after it: {out}"
        );
    }
}

/// A raised digit after a name whose box runs past its last letter keeps
/// its place after that name, and the names keep their order on one line.
#[test]
fn test_a_raised_digit_after_a_name_whose_box_runs_past_it_stays_after_the_name() {
    let mut c = String::new();
    // The digit after the third name is drawn first; that name's box ends
    // 3.3 pt past where the digit begins, as a box that runs on past its
    // last letter does.
    c += &run("F1", 6.97, 347.32, 617.25, "3");
    c += &run("F1", 9.96, 134.81, 613.64, "Ada Placeholder");
    c += &run("F1", 6.97, 207.9, 617.25, "1");
    c += &run("F1", 9.96, 212.3, 613.64, ", Rui Example");
    c += &run("F1", 6.97, 274.3, 617.25, "2");
    c += &run("F1", 9.96, 351.8, 613.64, ", Bea Specimen Sample");
    c += &run("F1", 9.96, 278.7, 613.64, ", Mira Testname");
    c += &run("F1", 9.96, 223.06, 601.68, "Lee");
    c += &run("F1", 6.97, 239.67, 605.29, "4");
    c += &run("F1", 9.96, 244.14, 601.68, ", Jo Sampler");
    for (surface, out) in surfaces(page(&c)) {
        let all = words(&out);
        assert!(
            !out.lines().any(|l| words(l) == "3"),
            "{surface}: the digit is not a line of its own: {out}"
        );
        let names = [
            "Ada Placeholder",
            "Rui Example",
            "Mira Testname",
            "Bea Specimen",
        ];
        let mut from = 0;
        for n in names {
            let at = all[from..]
                .find(n)
                .unwrap_or_else(|| panic!("{surface}: {n} out of order: {out}"));
            from += at + n.len();
        }
        let after = all.find("Testname").map(|i| &all[i + "Testname".len()..]);
        assert!(
            after.is_some_and(|t| t.trim_start().starts_with('3')),
            "{surface}: the digit follows its name: {out}"
        );
    }
}

/// A hat a few ems wide drawn over `QB(Z`, before the letters: the letters
/// stay on their line, under the hat, and the line reads on after them.
#[test]
fn test_letters_under_a_wide_accent_stay_on_their_line() {
    let mut c = String::new();
    c += &run(
        "F1",
        9.96,
        126.72,
        679.0,
        "The first line of the paragraph sets out the claim in words.",
    );
    c += &run("F1", 9.96, 126.72, 665.46, "there is one index for the pair");
    c += &run("F1", 9.96, 255.6, 665.46, "(");
    // A circumflex stretched to the width of the four glyphs under it.
    c += "BT /F1 9.96 Tf 700 Tz 1 0 0 1 262.32 668.34 Tm (\\210) Tj 100 Tz ET\n";
    c += &run("F1", 9.96, 284.64, 665.46, ")");
    c += &run("F1", 9.96, 300.84, 665.46, ". The next words go on here.");
    c += &run("F3", 9.96, 259.44, 665.46, "Q");
    c += &run("F1", 9.96, 273.24, 665.46, "(");
    c += &run("F3", 9.96, 277.08, 665.46, "Z");
    c += &run("F3", 6.97, 267.36, 664.02, "B");
    c += &run("F1", 9.96, 126.72, 651.9, "and the line below goes on as the paragraph does.");
    for (surface, out) in surfaces(page(&c)) {
        let all = words(&out);
        let start = all
            .find("the pair")
            .unwrap_or_else(|| panic!("{surface}: {out}"));
        let next = all
            .find("The next words")
            .unwrap_or_else(|| panic!("{surface}: {out}"));
        assert!(start < next, "{surface}: {out}");
        let between = &all[start..next];
        // In their order, inside the parentheses they are set in.
        let mut from = between
            .find('(')
            .unwrap_or_else(|| panic!("{surface}: {out}"));
        for letter in ['Q', 'Z'] {
            let at = between[from..].find(letter).unwrap_or_else(|| {
                panic!("{surface}: `{letter}` stays on its line, in order, under the accent: {out}")
            });
            from += at + 1;
        }
        assert!(
            between[from..].contains(')'),
            "{surface}: the letters are inside the parentheses: {out}"
        );
    }
}

/// The same list with its comma drawn in a font of its own, so the pieces
/// are separate runs: the text surface reads the whole list after its base,
/// on its line, not the comma and the second index on a line of their own.
#[test]
fn test_the_rest_of_a_subscript_list_stays_with_its_head_on_the_text_surface() {
    let mut c = String::new();
    c += &run(
        "F1",
        11.96,
        99.36,
        486.5,
        "of the ideal named in the previous section, as stated.",
    );
    c += &run("F1", 11.96, 99.36, 468.91, "The calculation of");
    c += &run("F3", 11.96, 197.6, 468.91, "w");
    c += &run("F1", 7.97, 205.83, 475.02, "(0)");
    c += &run("F1", 11.96, 221.68, 468.91, "is found at once from the formulas");
    c += &run("F1", 7.97, 205.51, 465.98, "1");
    c += &run("F3", 7.97, 209.74, 465.98, ",");
    c += &run("F1", 7.97, 212.09, 465.98, "1");
    c += &run(
        "F1",
        11.96,
        72.0,
        451.34,
        "and the next line of the paragraph follows below it.",
    );
    let text = PdfDocument::from_bytes(page(&c))
        .unwrap()
        .extract_text(0)
        .unwrap();
    let line = line_of(&text, "The calculation of");
    assert!(line.contains("is found"), "the line is not broken: {text}");
    let list: String = line
        .chars()
        .filter(|c| !c.is_whitespace())
        .map(|c| match c {
            '\u{2080}'..='\u{2089}' => char::from(b'0' + (c as u32 - 0x2080) as u8),
            _ => c,
        })
        .collect();
    assert!(list.contains("w1,1"), "the list follows its base whole: {text}");
}

/// A stacked fraction `1/10` set after a letter, its two pieces a little
/// apart in x: both stay on the letter's line, before the line below.
#[test]
fn test_an_inline_fraction_after_a_letter_stays_on_its_line() {
    let mut c = String::new();
    c += &run(
        "F1",
        10.0,
        40.0,
        514.0,
        "The line above the formula reads on as plain prose here.",
    );
    c += &run("F1", 10.0, 40.0, 500.0, "Take the value");
    c += &run("F3", 10.0, 100.0, 500.0, "x");
    c += &run("F1", 10.0, 118.0, 500.0, "and continue the line after the ratio.");
    c += &run("F1", 7.0, 107.5, 503.9, "1");
    c += &run("F1", 7.0, 105.8, 496.0, "10");
    c += &run(
        "F1",
        10.0,
        40.0,
        486.0,
        "The line below the formula goes on as the paragraph does.",
    );
    for (surface, out) in surfaces(page(&c)) {
        let all = words(&out);
        let below = all
            .find("The line below")
            .unwrap_or_else(|| panic!("{surface}: {out}"));
        let take = all
            .find("Take the value")
            .unwrap_or_else(|| panic!("{surface}: {out}"));
        let line = &all[take..below];
        let digits: String = line
            .chars()
            .map(|c| match c {
                '\u{2080}'..='\u{2089}' => char::from(b'0' + (c as u32 - 0x2080) as u8),
                '\u{00b9}' => '1',
                _ => c,
            })
            .filter(|c| c.is_ascii_digit())
            .collect();
        assert!(
            digits.contains("10") && digits.matches('1').count() >= 2,
            "{surface}: both pieces of the fraction are read on its line: {out}"
        );
    }
}

/// Two rows of a chart's tick labels, one a little below the other: each
/// label of the lower row (`1000` under `1k`) is wider than an em, at the
/// labels' size and centred under its neighbour, but it is figures, not an
/// accent, so the rows are read apart, not interleaved.
#[test]
fn test_two_rows_of_tick_labels_are_read_apart() {
    let at = |y: f32, fs: f32| y + 0.21 * fs;
    let mut c = run(
        "F1",
        10.0,
        72.0,
        400.0,
        "The chart below plots the time against the size of the input.",
    );
    for (x, y, fs, t) in [
        (131.8, 129.4, 4.7, "5"),
        (149.4, 129.4, 4.7, "10"),
        (168.3, 129.4, 4.7, "15"),
        (187.1, 129.4, 4.7, "20"),
        (205.6, 129.4, 4.7, "25"),
        (224.4, 129.4, 4.7, "30"),
        (243.3, 129.4, 4.7, "35"),
        (378.6, 130.7, 4.6, "100"),
        (407.0, 130.7, 4.6, "1k"),
        (432.3, 130.7, 4.6, "10k"),
        (458.0, 130.7, 4.6, "100k"),
        (485.4, 130.7, 4.6, "1M"),
        (403.8, 129.4, 4.7, "1000"),
        (429.2, 129.4, 4.7, "10000"),
        (454.5, 129.4, 4.7, "100000"),
        (479.8, 129.4, 4.7, "1000000"),
    ] {
        c += &run("F1", fs, x, at(y, fs), t);
    }
    let text = PdfDocument::from_bytes(page(&c))
        .unwrap()
        .extract_text(0)
        .unwrap();
    assert!(
        text.contains("1k 10k 100k 1M") && text.contains("1000 10000 100000 1000000"),
        "each row of labels is read whole: {text}"
    );
}

/// A superscript drawn as two runs, a minus and `1`, the `1` starting where
/// the minus's advance ends, over a subscript `j,i` that starts at the
/// minus's x: the superscript is read whole and the subscript after it, on
/// the base's line, not in between its runs.
#[test]
fn test_a_stacked_superscript_drawn_as_two_runs_is_read_before_its_subscript() {
    let mut c = run(
        "F1",
        10.9,
        126.7,
        494.79,
        "a matrix with entries indexed in pairs is given such that",
    );
    for (f, size, x, y, t) in [
        ("F1", 10.9, 252.5, 473.49, "A"),
        ("F1", 10.9, 258.6, 473.49, "("),
        ("F3", 10.9, 262.8, 473.49, "i, "),
        ("F3", 10.9, 271.3, 473.49, "j"),
        ("F1", 10.9, 276.4, 473.49, ")"),
        ("F1", 10.9, 283.8, 473.49, "in"),
        ("F3", 10.9, 294.1, 473.49, "N"),
        ("F1", 8.0, 302.0, 472.88, "2"),
        ("F3", 8.0, 302.0, 470.18, "n"),
        ("F1", 10.9, 307.7, 473.49, ", "),
        ("F3", 10.9, 312.5, 473.49, "a"),
        ("F3", 8.0, 318.2, 471.28, "i,j"),
        ("F1", 10.9, 330.8, 473.49, "="),
        ("F3", 10.9, 342.4, 473.49, "a"),
        ("F4", 8.0, 348.1, 472.88, "-"),
        ("F1", 8.0, 354.7, 472.88, "1"),
        ("F3", 8.0, 348.1, 469.68, "j,i"),
    ] {
        c += &run(f, size, x, y, t);
    }
    c += &run(
        "F1",
        10.9,
        126.7,
        453.29,
        "(which implies that every diagonal entry is one) We define the operations:",
    );
    for (surface, out) in surfaces(page(&c)) {
        // The words of the whole page: markup splits `N2` on the markdown
        // and HTML surfaces, and the formula is on one line of each.
        let line = words(&out).replace(' ', "");
        assert!(
            line.contains("=a-1j,i"),
            "{surface}: the superscript is read whole, then the subscript: {out}"
        );
    }
}

/// A display line with two sums whose numerators stand above it and whose
/// denominators stand below: the sum glyphs and the numerators, a numerator's
/// subscript among them, are read on the line, not as lines of their own
/// above it.
#[test]
fn test_numerators_beside_sums_stay_on_their_display_line() {
    let mut c = run(
        "F1",
        10.0,
        89.3,
        417.1,
        "maximizing the logarithmic likelihood function of the samples",
    );
    for (size, x, y, t) in [
        (10.0, 321.7, 402.4, "X"),
        (10.0, 368.6, 399.7, "P"),
        (7.0, 375.5, 398.2, "i"),
        (10.0, 400.2, 402.4, "X"),
        (10.0, 432.6, 399.7, "P"),
        (7.0, 439.5, 398.2, "i"),
        (10.0, 147.9, 393.0, "log"),
        (10.0, 162.4, 393.0, "L"),
        (10.0, 172.1, 393.0, "="),
        (10.0, 182.6, 393.0, "N"),
        (10.0, 193.3, 393.0, "(a log b - log G(a)) + (a - 1)"),
        (10.0, 337.8, 393.0, "log log"),
        (10.0, 382.8, 393.0, "-"),
        (10.0, 392.8, 393.0, "b"),
        (10.0, 416.3, 393.0, "log"),
        (10.0, 444.6, 393.0, ","),
        (10.0, 368.0, 386.1, "P"),
        (7.0, 374.9, 384.7, "0"),
        (10.0, 432.0, 386.1, "P"),
        (7.0, 438.9, 384.7, "0"),
        (7.0, 327.5, 381.2, "i"),
        (7.0, 406.0, 381.2, "i"),
    ] {
        c += &run("F1", size, x, y, t);
    }
    c += &run(
        "F1",
        10.0,
        89.3,
        364.8,
        "where the sum runs over all the samples taken at each order.",
    );
    let text = PdfDocument::from_bytes(page(&c))
        .unwrap()
        .extract_text(0)
        .unwrap();
    let line = line_of(&text, "(a - 1)");
    assert!(
        line.contains("X log log") && line.matches("Pi").count() == 2,
        "the sums and numerators are read on their line: {text}"
    );
}

/// An inline fraction whose numerator `n` stands over a wider denominator
/// `a(G_{n,d})`: the numerator is read, then the whole denominator, on the
/// line, not the numerator inside the denominator.
#[test]
fn test_an_inline_fractions_numerator_is_read_before_its_denominator() {
    let mut c = run(
        "F1",
        10.9,
        72.0,
        118.9,
        "For the random regular graph on the vertices with degree d",
    );
    for (size, x, y, t) in [
        (10.9, 72.0, 104.9, "it is known that the number is (1 +"),
        (10.9, 236.5, 104.9, "o"),
        (10.9, 242.6, 104.9, "(1))"),
        (8.0, 270.7, 109.2, "n"),
        (8.0, 260.7, 101.0, "a"),
        (8.0, 265.1, 101.0, "("),
        (8.0, 267.8, 101.0, "G"),
        (6.0, 274.0, 99.6, "n,d"),
        (8.0, 282.3, 101.0, ")"),
        (10.9, 289.0, 104.9, "almost surely, as shown before."),
    ] {
        c += &run("F1", size, x, y, t);
    }
    c += &run(
        "F1",
        10.9,
        72.0,
        90.9,
        "The next line of the paragraph goes on as it did before.",
    );
    let text = PdfDocument::from_bytes(page(&c))
        .unwrap()
        .extract_text(0)
        .unwrap();
    let line = words(line_of(&text, "it is known")).replace(' ', "");
    assert!(
        line.contains("(1))na(Gn,d)almostsurely"),
        "the numerator, then the denominator, on the line: {text}"
    );
}

/// One run in Helvetica at `size` pt with its origin at (`x`, `y`),
/// horizontally scaled by `tz` percent (`Tz`, ISO 32000-1:2008 §9.3.4) so
/// that it spans the width a typesetter's font gave it.
fn scaled_run(size: f32, x: f32, y: f32, tz: f32, text: &str) -> String {
    let text = text
        .replace('\\', "\\\\")
        .replace('(', "\\(")
        .replace(')', "\\)");
    format!("BT /F1 {size} Tf {tz} Tz 1 0 0 1 {x} {y} Tm ({text}) Tj ET\n")
}

fn scaled_page(runs: &[(f32, f32, f32, f32, &str)]) -> Vec<u8> {
    let content: String = runs
        .iter()
        .map(|&(size, x, y, tz, text)| scaled_run(size, x, y, tz, text))
        .collect();
    page(&content)
}

/// An inline fraction in a prose line whose denominator is drawn glyph by
/// glyph under the line and whose numerator is narrower: the denominator is
/// read whole, on the fraction's line, not moved to a line after it.
#[test]
fn test_an_inline_fractions_denominator_drawn_glyph_by_glyph_stays_on_its_line() {
    let runs = [
        (10.91, 56.69, 593.55, 99.8, "the quick line of plain words runs on here and keeps going across the page with more words to fi"),
        (10.91, 56.69, 577.3, 99.29, "the quick line of plain words runs on here and keeps going across the page with more words to fil"),
        (7.97, 79.71, 566.41, 96.13, "p"),
        (7.97, 83.97, 566.41, 123.96, "("),
        (7.97, 87.27, 566.41, 107.64, "x"),
        (7.97, 92.03, 566.41, 123.96, ")"),
        (7.97, 57.89, 557.13, 95.46, "0"),
        (7.97, 62.12, 557.13, 106.06, "."),
        (7.97, 64.47, 557.13, 95.46, "5"),
        (7.97, 68.71, 557.13, 96.13, "p"),
        (7.97, 72.97, 557.13, 123.96, "("),
        (7.97, 76.26, 557.13, 107.64, "x"),
        (7.97, 81.03, 557.13, 120.19, ")+0"),
        (7.97, 95.15, 557.13, 106.06, "."),
        (7.97, 97.5, 557.13, 95.46, "5"),
        (7.97, 101.73, 557.13, 85.3, "q"),
        (7.97, 105.8, 557.13, 123.96, "("),
        (7.97, 109.09, 557.13, 107.64, "x"),
        (7.97, 113.86, 557.13, 123.96, ")"),
        (10.91, 121.38, 561.04, 133.25, "="),
        (7.97, 137.38, 561.04, 95.46, "2"),
        (7.97, 141.62, 566.41, 110.85, "p/q"),
        (7.97, 134.09, 557.13, 110.85, "p/q"),
        (7.97, 146.65, 557.13, 119.09, "+1"),
        (10.91, 158.67, 561.04, 107.5, "the quick line of pl"),
        (10.91, 253.86, 561.04, 131.0, " X"),
        (7.97, 265.79, 559.4, 162.77, "i"),
        (10.91, 272.2, 561.04, 133.25, "="),
        (10.91, 280.68, 561.04, 101.88, " x"),
        (10.91, 289.95, 561.04, 104.92, "the quick line of pla"),
        (10.91, 389.22, 561.04, 115.4, "P"),
        (10.91, 397.74, 561.04, 116.71, ")"),
        (10.91, 402.91, 561.04, 119.85, "U"),
        (10.91, 411.11, 561.04, 95.78, "supp("),
        (10.91, 437.83, 561.04, 142.1, "Q"),
        (10.91, 446.46, 561.04, 100.55, "the quick line of "),
        (10.91, 56.69, 544.78, 98.59, "the quick line of plain words runs on here and"),
        (10.91, 275.52, 544.78, 118.66, " r"),
        (10.91, 283.74, 544.78, 116.71, "("),
        (10.91, 287.98, 544.78, 102.7, "x"),
        (10.91, 294.21, 544.78, 82.08, "the quick"),
        (10.91, 331.05, 544.78, 118.51, " r"),
        (10.91, 339.26, 544.78, 116.71, "("),
        (10.91, 343.5, 544.78, 102.7, "x"),
        (10.91, 349.74, 544.78, 86.74, "the quick line o"),
        (10.91, 413.91, 544.78, 133.64, " X"),
        (7.97, 426.07, 543.14, 162.77, "i"),
        (10.91, 432.43, 544.78, 106.76, "the quick line of pl"),
    ];
    let text = PdfDocument::from_bytes(scaled_page(&runs))
        .unwrap()
        .extract_text(0)
        .unwrap();
    let line = line_of(&text, "= 2").replace(' ', "");
    assert!(
        line.contains("0.5p(x)+0.5q(x)=2"),
        "the denominator, whole, then the rest of its line: {text}"
    );
}

/// A display line whose exponent, an integral with its limits and the
/// integrand set small, stands above the line: the exponent's runs are read
/// together, not torn onto lines of their own.
#[test]
fn test_an_exponent_with_an_integral_is_read_on_one_line() {
    let runs = [
        (9.96, 255.12, 465.84, 105.46, "dt"),
        (9.96, 265.08, 472.68, 162.19, "|"),
        (9.96, 269.28, 472.68, 104.01, "u"),
        (9.96, 275.04, 472.68, 162.19, "|"),
        (6.97, 279.24, 472.68, 102.19, "2"),
        (6.97, 279.24, 470.28, 167.21, "H"),
        (9.96, 289.44, 472.68, 134.1, "<"),
        (9.96, 302.88, 465.84, 86.68, "v"),
        (9.96, 311.16, 472.68, 162.19, "|"),
        (9.96, 315.36, 472.68, 104.01, "u"),
        (9.96, 321.12, 472.68, 162.19, "|"),
        (6.97, 325.32, 472.68, 102.19, "2"),
        (6.97, 325.32, 470.28, 167.21, "H"),
        (9.96, 332.64, 472.68, 162.19, "|"),
        (9.96, 336.84, 472.68, 104.01, "u"),
        (6.97, 342.6, 471.24, 102.19, "2"),
        (9.96, 347.04, 472.68, 162.19, "|"),
        (6.97, 351.24, 472.68, 102.19, "2"),
        (6.97, 351.24, 470.28, 120.76, "V"),
        (9.96, 99.24, 448.08, 103.4, "the quick line of plain words runs"),
        (9.96, 224.4, 423.12, 162.19, "|"),
        (9.96, 228.6, 423.12, 95.35, "upt"),
        (9.96, 241.8, 423.12, 98.93, "q|"),
        (6.97, 249.84, 423.12, 102.19, "2"),
        (6.97, 249.84, 420.72, 167.21, "H"),
        (9.96, 260.04, 423.12, 132.08, "< |"),
        (9.96, 274.8, 423.12, 86.68, "up"),
        (9.96, 284.4, 423.12, 91.01, "0"),
        (9.96, 289.44, 423.12, 98.93, "q|"),
        (6.97, 297.48, 423.12, 102.19, "2"),
        (6.97, 297.48, 420.72, 167.21, "H"),
        (9.96, 304.92, 423.12, 84.51, "e"),
        (4.98, 310.8, 429.96, 117.01, "c"),
        (4.98, 314.04, 432.0, 121.35, "2"),
        (4.98, 312.36, 423.12, 130.02, "v"),
        (6.97, 320.4, 432.96, 83.61, "S"),
        (4.98, 325.08, 430.44, 199.36, "t"),
        (4.98, 323.64, 424.68, 121.35, "0"),
        (6.97, 329.64, 427.32, 185.41, "|"),
        (6.97, 333.0, 427.32, 120.76, "u"),
        (4.98, 337.68, 426.36, 121.35, "2"),
        (6.97, 341.64, 427.32, 99.12, "psq|"),
        (4.98, 354.96, 427.32, 121.35, "2"),
        (4.98, 354.96, 425.28, 147.35, "V"),
        (6.97, 360.96, 427.32, 102.19, "ds"),
        (9.96, 372.12, 423.12, 134.1, "="),
        (9.96, 382.68, 423.12, 91.01, "0"),
    ];
    let text = PdfDocument::from_bytes(scaled_page(&runs))
        .unwrap()
        .extract_text(0)
        .unwrap();
    let line = line_of(&text, "psq").replace(' ', "");
    assert!(line.contains("c2St"), "the exponent is read on one line: {text}");
}
