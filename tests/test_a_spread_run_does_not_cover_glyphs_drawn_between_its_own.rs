//! A run's glyphs spread apart, by character spacing or by separate show
//! operators, do not make one span that covers the glyphs other runs draw in
//! the gaps.
//!
//! ISO 32000-1:2008 §9.3.2 and §9.4.4: character spacing (`Tc`) is added to
//! every glyph's advance, so a string set with a large `Tc` places each glyph
//! far from the one before, exactly as separate show operators at those
//! positions would. An equation editor sets a formula this way: each font's
//! glyphs as one string, spread to their places, the strings drawn one after
//! another. Reading the formula is then a matter of where the glyphs are, not
//! the order the strings came in. The span builder kept each string (and
//! consecutive same-font strings) whole, so a span ran across the glyphs of
//! the others and the reading order followed the drawing order: `f(a) = f(b)`
//! read `ff () ab =()`.
//!
//! The control draws one glyph per string, left to right; every other way of
//! drawing the same glyphs at the same places must read the same, on every
//! surface, and no span may cover a glyph of another span.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// Advances at 14 pt, in points, of the glyphs used (Helvetica brackets and
/// `=`, Helvetica-Oblique `f`, Times-Italic `a` and `b`).
fn advance(c: char) -> f32 {
    match c {
        'f' => 3.892,
        '(' | ')' => 4.662,
        'a' | 'b' => 7.0,
        '=' => 8.176,
        _ => unreachable!(),
    }
}

/// One show string per font, spread to its glyphs' places by `Tc`, in the
/// order an equation editor draws them: (font, string, x, Tc).
fn spread() -> Vec<(&'static str, &'static str, f32, f32)> {
    vec![
        ("F1", "()", 104.0, 115.7 - 104.0 - advance('(')),
        ("F3", "ab", 108.7, 40.0 - advance('a')),
        ("F2", "ff", 100.0, 40.0 - advance('f')),
        ("F1", "=", 124.0, 0.0),
        ("F1", "()", 144.0, 115.7 - 104.0 - advance('(')),
    ]
}

/// Each glyph of `runs` as a string of its own, at the same place.
fn one_glyph_each(
    runs: &[(&'static str, &'static str, f32, f32)],
) -> Vec<(&'static str, String, f32, f32)> {
    let mut out = Vec::new();
    for &(font, text, x0, tc) in runs {
        let mut x = x0;
        for c in text.chars() {
            out.push((font, c.to_string(), x, 0.0));
            x += advance(c) + tc;
        }
    }
    out
}

fn pdf(runs: &[(&str, String, f32, f32)]) -> Vec<u8> {
    let ops: Vec<String> = runs
        .iter()
        .map(|(font, text, x, tc)| {
            let text = text.replace('(', "\\(").replace(')', "\\)");
            format!("/{font} 14 Tf {tc:.3} Tc 1 0 0 1 {x:.3} 700 Tm ({text}) Tj")
        })
        .collect();
    page(&format!("BT {} ET", ops.join(" ")))
}

/// A one-page document drawing `content` with the three fonts.
fn page(content: &str) -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R /F2 6 0 R /F3 7 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Oblique >>".to_string(),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Times-Italic >>".to_string(),
    ];
    let mut out = b"%PDF-1.4\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend(format!("{} 0 obj\n{body}\nendobj\n", i + 1).bytes());
    }
    let xref = out.len();
    out.extend(format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1).bytes());
    for o in offsets {
        out.extend(format!("{o:010} 00000 n \n").bytes());
    }
    out.extend(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            objects.len() + 1
        )
        .bytes(),
    );
    out
}

/// The three drawings of the same glyphs at the same places.
fn rows() -> Vec<(&'static str, Vec<u8>)> {
    let spread_runs: Vec<_> = spread()
        .into_iter()
        .map(|(f, t, x, tc)| (f, t.to_string(), x, tc))
        .collect();
    let mut control = one_glyph_each(&spread());
    control.sort_by(|a, b| a.2.total_cmp(&b.2));
    vec![
        ("one glyph per string, left to right", pdf(&control)),
        ("one glyph per string, font by font", pdf(&one_glyph_each(&spread()))),
        ("one string per font, spread by Tc", pdf(&spread_runs)),
    ]
}

fn squeeze(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// No span's box covers the middle of a glyph that belongs to another span.
#[test]
fn test_no_span_covers_a_glyph_of_another_span() {
    for (label, bytes) in rows() {
        let doc = PdfDocument::from_bytes(bytes).expect("open");
        let spans = doc.extract_spans(0).expect("spans");
        let chars = doc.extract_chars(0).expect("chars");
        for c in &chars {
            let mid = c.bbox.x + c.bbox.width / 2.0;
            let owners: Vec<&str> = spans
                .iter()
                .filter(|s| s.bbox.x < mid && mid < s.bbox.x + s.bbox.width)
                .map(|s| s.text.as_str())
                .collect();
            assert!(
                owners.len() <= 1,
                "{label}: the glyph {:?} at x {mid:.1} lies inside the spans {owners:?}",
                c.char
            );
        }
    }
}

/// Every drawing reads as the control does, on text, markdown and HTML.
#[test]
fn test_every_drawing_order_reads_as_the_glyphs_are_placed() {
    let read = |bytes: Vec<u8>| {
        let doc = PdfDocument::from_bytes(bytes).expect("open");
        let opts = ConversionOptions::default();
        let html = doc.to_html(0, &opts).expect("html");
        let html_text: String = {
            let mut out = String::new();
            let mut in_tag = false;
            for ch in html.chars() {
                match ch {
                    '<' => in_tag = true,
                    '>' => {
                        in_tag = false;
                        out.push(' ');
                    },
                    _ if !in_tag => out.push(ch),
                    _ => {},
                }
            }
            out
        };
        let no_space = |s: &str| s.chars().filter(|c| !c.is_whitespace()).collect::<String>();
        (
            no_space(&squeeze(&doc.extract_text(0).expect("text"))),
            no_space(&squeeze(&doc.to_markdown(0, &opts).expect("markdown"))),
            no_space(&squeeze(&html_text)),
        )
    };
    let mut rows = rows().into_iter();
    let (control_label, control) = rows.next().expect("control");
    let want = read(control);
    assert_eq!(want.0, "f(a)=f(b)", "{control_label}: text");
    for (label, bytes) in rows {
        let got = read(bytes);
        assert_eq!(got.0, want.0, "{label}: text");
        assert_eq!(got.1, want.1, "{label}: markdown");
        assert_eq!(got.2, want.2, "{label}: html");
    }
}

/// Every drawing reads, spaces included, as the glyphs are placed: the word
/// gap before and after `=` and none inside `f(a)` or `f(b)`.
#[test]
fn test_every_drawing_order_reads_the_spaced_formula() {
    for (label, bytes) in rows() {
        let doc = PdfDocument::from_bytes(bytes).expect("open");
        let text = squeeze(&doc.extract_text(0).expect("text"));
        assert_eq!(text, "f(a) = f(b)", "{label}");
    }
}

/// The texts of the page's spans.
fn span_texts(bytes: Vec<u8>) -> Vec<String> {
    let doc = PdfDocument::from_bytes(bytes).expect("open");
    let spans = doc.extract_spans(0).expect("spans");
    spans.into_iter().map(|s| s.text).collect()
}

/// Invisible text (rendering mode 3, ISO 32000-1:2008 §9.3.6) is a word a
/// recogniser laid over a scan, fitted to the word's box by its spacing
/// (here 0.26 em after each glyph: past the bar a spread run is judged by,
/// a quarter em, and short of the 0.278 em space glyph that marks a word).
/// Another recognised word overlapping it, here in another font so that it
/// is a run of its own, is the recogniser's noise, not a glyph set in a gap:
/// both words stay whole, in their order.
#[test]
fn test_overlapping_invisible_words_read_whole() {
    let texts = span_texts(page(
        "BT 3 Tr /F1 10 Tf 2.6 Tc 1 0 0 1 72 700 Tm (word) Tj \
         /F2 10 Tf 0 Tc 1 0 0 1 77.5 700 Tm (next) Tj ET",
    ));
    let word = texts.iter().position(|t| t.contains("word"));
    let next = texts.iter().position(|t| t.contains("next"));
    assert!(word.is_some() && next.is_some(), "{texts:?}");
    assert!(word < next, "{texts:?}");
    // The same words drawn visibly: the glyph in the gap cuts the spread run.
    let texts = span_texts(page(
        "BT /F1 10 Tf 2.6 Tc 1 0 0 1 72 700 Tm (word) Tj \
         /F2 10 Tf 0 Tc 1 0 0 1 77.5 700 Tm (next) Tj ET",
    ));
    assert!(texts.iter().all(|t| !t.contains("word")), "{texts:?}");
}

/// A space glyph a run draws is a word space the run already reads: a
/// symbol of another font drawn inside it, as a justified line sets an
/// inline operator, leaves the run whole.
#[test]
fn test_a_symbol_drawn_in_a_word_space_leaves_the_run_whole() {
    let texts = span_texts(page(
        "BT /F1 10 Tf 0 Tc 30 Tw 1 0 0 1 72 700 Tm (ab cd) Tj \
         /F2 10 Tf 0 Tw 1 0 0 1 98 700 Tm (x) Tj ET",
    ));
    assert!(texts.iter().any(|t| t.trim() == "ab cd"), "{texts:?}");
}

/// The last piece of a cut spread run keeps the spacing after its last glyph
/// when nothing is drawn over it: its box ends where its advances end, as
/// the whole run's did. Only where that spacing reaches over the box of a run
/// drawn after it does the piece end at its last glyph's ink (the spaced
/// formula above).
#[test]
fn test_a_cut_runs_last_piece_keeps_spacing_nothing_is_drawn_over() {
    let doc = PdfDocument::from_bytes(page(
        "BT /F1 10 Tf 20 Tc 1 0 0 1 72 700 Tm (AB) Tj \
         /F2 10 Tf 0 Tc 1 0 0 1 85 700 Tm (x) Tj ET",
    ))
    .expect("open");
    let spans = doc.extract_spans(0).expect("spans");
    let b = spans
        .iter()
        .find(|s| s.text.trim() == "B")
        .unwrap_or_else(|| {
            panic!("a piece B: {:?}", spans.iter().map(|s| &s.text).collect::<Vec<_>>())
        });
    // Helvetica A and B are 0.667 em: B starts after A and its spacing, and
    // its advance ends one spacing past its ink.
    let end = 72.0 + 2.0 * (6.67 + 20.0);
    let got = b.bbox.x + b.bbox.width;
    assert!((got - end).abs() <= 0.5, "B ends at {got}, its advance at {end}");
}
