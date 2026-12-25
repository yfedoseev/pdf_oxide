//! Small print set a little over the line of a larger label beside it is read
//! with that label. Where it stands on the page does not change: words, lines
//! and characters report one baseline for one glyph (ISO 32000-1 §9.4.4, the
//! text matrix places it).

use pdf_oxide::PdfDocument;

fn page(content: &str) -> PdfDocument {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
    ];
    let mut pdf = b"%PDF-1.4\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    pdf.extend_from_slice(b"xref\n0 6\n0000000000 65535 f \n");
    for o in offsets {
        pdf.extend_from_slice(format!("{o:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF").as_bytes(),
    );
    PdfDocument::from_bytes(pdf).expect("a well-formed page")
}

/// `(glyph, baseline)` of every inked character, by place on the line.
fn sorted(mut glyphs: Vec<(char, f32, f32)>) -> Vec<(char, f32)> {
    glyphs.retain(|g| !g.0.is_whitespace());
    glyphs.sort_by(|a, b| a.1.total_cmp(&b.1));
    glyphs.into_iter().map(|g| (g.0, g.2)).collect()
}

fn assert_one_baseline_for_one_glyph(doc: &PdfDocument) {
    let of = |c: &pdf_oxide::layout::TextChar| (c.char, c.bbox.x, c.origin_y);
    let chars = sorted(
        doc.extract_chars(0)
            .expect("chars")
            .iter()
            .map(of)
            .collect(),
    );
    let words = doc.extract_words(0).expect("words");
    let from_words = sorted(words.iter().flat_map(|w| &w.chars).map(of).collect());
    let lines = doc.extract_text_lines(0).expect("lines");
    let from_lines = lines.iter().flat_map(|l| &l.words).flat_map(|w| &w.chars);
    assert_eq!(from_words, chars, "words");
    assert_eq!(sorted(from_lines.map(of).collect()), chars, "lines");
    for word in words {
        for c in &word.chars {
            assert_eq!(c.bbox.y, c.origin_y, "{}", word.text);
            assert!(word.bbox.y <= c.bbox.y, "{}", word.text);
        }
    }
}

#[test]
fn test_small_print_beside_a_label_keeps_its_baseline() {
    let doc = page(
        "BT /F1 10 Tf 72 700 Td (HEADS) Tj ET\n\
         BT /F1 6.5 Tf 108 703.5 Td (fine print) Tj ET\n\
         BT /F1 6.5 Tf 200 703.5 Td (far away) Tj ET",
    );
    assert_one_baseline_for_one_glyph(&doc);
    let words = doc.extract_words(0).expect("words");
    let fine = words.iter().find(|w| w.text == "fine").expect("a word");
    assert_eq!(fine.bbox.y, 703.5);
}

#[test]
fn test_a_superscript_joined_to_its_word_keeps_its_baseline() {
    let doc = page(
        "BT /F1 10 Tf 72 700 Td (area) Tj ET\n\
         BT /F1 6.5 Tf 91.7 703.5 Td (note) Tj ET\n\
         BT /F1 10 Tf 110 700 Td (goes on) Tj ET",
    );
    assert_one_baseline_for_one_glyph(&doc);
}

/// Every glyph of the page's lines with its place along the line, beside the
/// same from `extract_chars`.
fn places(doc: &PdfDocument) -> [Vec<(char, f32)>; 2] {
    let place = |c: &pdf_oxide::layout::TextChar| (c.char, c.origin_x);
    let lines = doc.extract_text_lines(0).expect("lines");
    let from_lines = lines.iter().flat_map(|l| &l.words).flat_map(|w| &w.chars);
    let chars = doc.extract_chars(0).expect("chars");
    [
        from_lines.map(place).collect(),
        chars.iter().map(place).collect(),
    ]
    .map(|glyphs: Vec<_>| glyphs.into_iter().filter(|g| g.0 != ' ').collect())
}

fn assert_places(content: &str, expected: &[(char, f32)]) {
    let doc = page(content);
    for (glyphs, reader) in places(&doc).into_iter().zip(["lines", "characters"]) {
        assert_eq!(glyphs.len(), expected.len(), "{reader}: {glyphs:?}");
        for (glyph, wanted) in glyphs.iter().zip(expected) {
            let same = glyph.0 == wanted.0 && (glyph.1 - wanted.1).abs() < 0.02;
            assert!(same, "{reader}: {glyphs:?}, expected {expected:?}");
        }
    }
}

#[test]
fn test_glyphs_after_a_small_move_of_the_text_matrix_keep_their_places() {
    // Helvetica: a, b, d and e are 5.56 wide at 10 points, c 5, f 2.78. Each
    // move adds two points, less than a word space.
    assert_places(
        "BT /F1 10 Tf 1 0 0 1 72 700 Tm (ab) Tj 1 0 0 1 85.12 700 Tm (cd) Tj \
         1 0 0 1 97.68 700 Tm (ef) Tj ET",
        &[
            ('a', 72.0),
            ('b', 77.56),
            ('c', 85.12),
            ('d', 90.12),
            ('e', 97.68),
            ('f', 103.24),
        ],
    );
}

#[test]
fn test_glyphs_after_a_move_are_placed_with_the_size_in_the_matrix() {
    assert_places(
        "BT /F1 1 Tf 10 0 0 10 72 700 Tm (ab) Tj 10 0 0 10 84.12 700 Tm (cd) Tj ET",
        &[('a', 72.0), ('b', 77.56), ('c', 84.12), ('d', 89.12)],
    );
}

#[test]
fn test_a_run_cut_at_wide_spacing_places_the_glyphs_after_a_move() {
    // `Tc` makes a word space after every glyph but the first two, which a
    // `TJ` number draws together again; the move is inside a later piece.
    assert_places(
        "BT /F1 10 Tf 4 Tc 1 0 0 1 72 700 Tm [(a) 400 (bcd)] TJ 0 Tc \
         1 0 0 1 107.62 700 Tm (e) Tj ET",
        &[
            ('a', 72.0),
            ('b', 77.56),
            ('c', 87.12),
            ('d', 96.12),
            ('e', 107.62),
        ],
    );
}

/// A row of digits set as wide as cells gets spaces between them; a `Tm` after
/// the last digit moves none of those before it.
#[test]
fn test_a_move_after_the_last_of_spaced_digits_moves_none_of_them() {
    let row = "BT /F1 10 Tf 12 Tc 1 0 0 1 72 700 Tm (123) Tj";
    for after in ["", "1 0 0 1 125.68 700 Tm"] {
        let doc = page(&format!("{row} {after} ET"));
        let place = |c: &pdf_oxide::layout::TextChar| (c.char, (c.origin_x * 100.0).round());
        let words = doc.extract_words(0).expect("words");
        let found: Vec<_> = words.iter().flat_map(|w| &w.chars).map(place).collect();
        let found: Vec<_> = found.into_iter().filter(|c| c.0 != ' ').collect();
        assert_eq!(found, [('1', 7200.0), ('2', 8956.0), ('3', 10712.0)], "`{after}`");
    }
}
