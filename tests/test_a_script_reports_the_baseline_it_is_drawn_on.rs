//! A superscript or subscript is reported where it is drawn: its span box
//! keeps the painted baseline (ISO 32000-1 §9.3.7 text rise, §9.4.4 the text
//! rendering matrix), so `extract_spans` and `extract_chars` agree on it. Which
//! line it reads on is decided separately, from the base it is attached to.

use pdf_oxide::PdfDocument;

/// One text run: text, x, baseline y, size, and a text rise (0 for none).
struct Run<'a>(&'a str, f32, f32, f32, f32);

/// A one-page PDF painting each run in its own text object with Helvetica,
/// plus extra content (paths) drawn after them.
fn page(runs: &[Run], extra: &str) -> Vec<u8> {
    let mut content = String::new();
    for Run(text, x, y, size, rise) in runs {
        let escaped = text
            .replace('\\', "\\\\")
            .replace('(', "\\(")
            .replace(')', "\\)");
        content.push_str(&format!(
            "BT /F1 {size} Tf {rise} Ts 1 0 0 1 {x} {y} Tm ({escaped}) Tj ET\n"
        ));
    }
    content.push_str(extra);
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
    ];
    let mut out = b"%PDF-1.4\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = out.len();
    out.extend_from_slice(
        format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1).as_bytes(),
    );
    for o in offsets {
        out.extend_from_slice(format!("{o:010} 00000 n \n").as_bytes());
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

/// The character drawn for a script character the text writes in place of
/// a digit or sign (`₂` for a lowered `2`, `³` for a raised `3`).
fn drawn_char(c: char) -> char {
    match c {
        '\u{2080}'..='\u{2089}' => char::from_digit(c as u32 - 0x2080, 10).unwrap_or(c),
        '\u{2070}' => '0',
        '\u{00B9}' => '1',
        '\u{00B2}' => '2',
        '\u{00B3}' => '3',
        '\u{2074}'..='\u{2079}' => char::from_digit(c as u32 - 0x2070, 10).unwrap_or(c),
        '\u{208A}' | '\u{207A}' => '+',
        '\u{208B}' | '\u{207B}' => '-',
        _ => c,
    }
}

/// Every span's y equals the drawn y `extract_chars` gives its first glyph,
/// and each named run is at its expected drawn y.
fn assert_drawn(pdf: Vec<u8>, expected: &[(&str, f32)]) -> PdfDocument {
    let doc = PdfDocument::from_bytes(pdf).expect("parse");
    let spans = doc.extract_spans(0).expect("spans");
    let chars = doc.extract_chars(0).expect("chars");
    for span in &spans {
        // A span's text may write a script digit as its subscript or
        // superscript character (the text surfaces' rewrite); the glyph
        // `extract_chars` reports is the digit drawn.
        let first = span.text.trim_start().chars().next().map(drawn_char);
        let Some(first) = first else { continue };
        let drawn = chars
            .iter()
            .filter(|c| c.char == first)
            .min_by(|a, b| {
                let da = (a.bbox.x - span.bbox.x).abs() + (a.bbox.y - span.bbox.y).abs();
                let db = (b.bbox.x - span.bbox.x).abs() + (b.bbox.y - span.bbox.y).abs();
                da.total_cmp(&db)
            })
            .expect("a char for the span");
        assert!(
            (span.bbox.y - drawn.bbox.y).abs() < 0.01,
            "span {:?} at y {} but its glyph is drawn at {}",
            span.text,
            span.bbox.y,
            drawn.bbox.y
        );
    }
    let drawn_text = |t: &str| t.chars().map(drawn_char).collect::<String>();
    for (text, y) in expected {
        let found = spans
            .iter()
            .filter(|s| drawn_text(&s.text).contains(text))
            .any(|s| (s.bbox.y - y).abs() < 0.01);
        let at: Vec<_> = spans
            .iter()
            .filter(|s| drawn_text(&s.text).contains(text))
            .map(|s| s.bbox.y)
            .collect();
        assert!(found, "run {text:?} expected at {y}, spans at {at:?}");
    }
    doc
}

fn text(doc: &PdfDocument) -> String {
    doc.extract_text(0).expect("text").trim().to_string()
}

const BAR: &str = "163.7 703.4 10.68 0.84 re f\n";

fn fraction(q_size: f32) -> Vec<Run<'static>> {
    vec![
        Run("AP", 120.0, 700.0, 12.96, 0.0),
        Run("=", 150.38, 700.0, 12.96, 0.0),
        Run("Q", 163.7, 707.7, q_size, 0.0),
        Run("3", 169.46, 705.9, 7.56, 0.0),
        Run("L", 164.18, 693.4, 9.0, 0.0),
        Run("3", 169.1, 691.6, 7.56, 0.0),
    ]
}

#[test]
fn test_a_numerators_subscript_reports_where_it_is_drawn_beside_a_relation() {
    let doc = assert_drawn(page(&fraction(9.0), BAR), &[("3", 705.9), ("3", 691.6)]);
    let control = PdfDocument::from_bytes(page(
        &fraction(9.0)
            .into_iter()
            .filter(|r| r.0 != "=")
            .collect::<Vec<_>>(),
        BAR,
    ))
    .unwrap();
    let lines: Vec<String> = text(&doc).lines().map(|l| l.trim().to_string()).collect();
    // The text reads as it did before: only the subscript's span box moved.
    // This reading is the known wrong one: the numerator's subscript, taken
    // by the relation's line, reads on a line of its own instead of after its
    // numerator; a fix for which line a script reads on changes it. The
    // denominator's subscript, set on its base, reads lowered (`L₃`), as it
    // does on the control page without the relation.
    assert_eq!(
        lines,
        vec!["AP = Q", "3", "L\u{2083}"],
        "text {:?}; control {:?}",
        text(&doc),
        text(&control)
    );
}

#[test]
fn test_a_numerator_close_in_size_to_its_script_keeps_the_script_drawn() {
    assert_drawn(page(&fraction(8.0), BAR), &[("3", 705.9)]);
}

#[test]
fn test_a_display_size_numerator_keeps_its_script_drawn() {
    assert_drawn(page(&fraction(12.96), BAR), &[("3", 705.9)]);
}

#[test]
fn test_a_small_numerator_beside_a_relation_reports_where_it_is_drawn() {
    let runs = [
        Run("x", 100.0, 700.0, 12.0, 0.0),
        Run("=", 110.0, 700.0, 12.0, 0.0),
        Run("a", 120.0, 705.5, 8.0, 0.0),
        Run("b", 120.0, 694.0, 8.0, 0.0),
    ];
    assert_drawn(page(&runs, "120 703 m 125 703 l S\n"), &[("a", 705.5), ("b", 694.0)]);
}

#[test]
fn test_a_script_of_a_script_reports_where_it_is_drawn() {
    let sub_of_sup = [
        Run("e", 100.0, 700.0, 10.0, 0.0),
        Run("x", 105.8, 704.5, 7.0, 0.0),
        Run("1", 109.4, 703.4, 5.0, 0.0),
    ];
    let doc = assert_drawn(page(&sub_of_sup, ""), &[("x", 704.5), ("1", 703.4)]);
    assert_eq!(text(&doc).lines().count(), 1, "{:?}", text(&doc));
    let sup_of_sup = [
        Run("x", 100.0, 700.0, 10.0, 0.0),
        Run("a", 105.2, 704.0, 7.0, 0.0),
        Run("b", 109.2, 707.0, 5.0, 0.0),
    ];
    let doc = assert_drawn(page(&sup_of_sup, ""), &[("a", 704.0), ("b", 707.0)]);
    assert_eq!(text(&doc).lines().count(), 1, "{:?}", text(&doc));
}

#[test]
fn test_text_after_a_tall_delimiter_keeps_its_baseline() {
    let runs = [
        Run("f", 90.0, 700.0, 10.0, 0.0),
        Run("(", 100.0, 697.0, 16.0, 0.0),
        Run("x + y", 105.5, 700.0, 10.0, 0.0),
        Run(")", 127.0, 697.0, 16.0, 0.0),
        Run(" = 1", 132.5, 700.0, 10.0, 0.0),
    ];
    let doc = assert_drawn(page(&runs, ""), &[("x + y", 700.0), ("= 1", 700.0)]);
    assert_eq!(text(&doc).lines().count(), 1, "{:?}", text(&doc));
}

#[test]
fn test_a_table_cell_beside_a_larger_label_keeps_its_baseline() {
    let runs = [
        Run("Total", 100.0, 500.0, 12.0, 0.0),
        // Each number starts 6 pt past the end of the longer label (about
        // 32 pt of 12 pt "Count").
        Run("42", 138.0, 504.0, 9.0, 0.0),
        Run("Count", 100.0, 485.0, 12.0, 0.0),
        Run("7", 138.0, 489.0, 9.0, 0.0),
    ];
    let doc = assert_drawn(page(&runs, ""), &[("42", 504.0), ("7", 489.0)]);
    let lines: Vec<String> = text(&doc)
        .lines()
        .map(|l| l.split_whitespace().collect::<Vec<_>>().join(" "))
        .collect();
    assert_eq!(lines, vec!["Total 42", "Count 7"], "{:?}", text(&doc));
}

#[test]
fn test_an_affiliation_marker_reports_where_it_is_drawn_and_reads_with_its_name() {
    let runs = [
        Run("Author", 100.0, 700.0, 10.0, 0.0),
        Run("1", 129.6, 703.6, 6.0, 0.0),
        Run(", Second", 133.0, 700.0, 10.0, 0.0),
        Run("2", 170.3, 703.6, 6.0, 0.0),
    ];
    let doc = assert_drawn(page(&runs, ""), &[("1", 703.6), ("2", 703.6)]);
    assert_eq!(text(&doc).lines().count(), 1, "{:?}", text(&doc));
}

#[test]
fn test_a_limit_beside_a_low_set_operator_reports_where_it_is_drawn() {
    let runs = [
        Run("|", 100.0, 694.0, 16.0, 0.0),
        Run("0", 106.0, 696.5, 7.0, 0.0),
        Run("f", 112.0, 700.0, 10.0, 0.0),
    ];
    assert_drawn(page(&runs, ""), &[("0", 696.5)]);
}

#[test]
fn test_a_superscript_over_a_subscript_on_one_base_reports_where_it_is_drawn() {
    // Formula line: base 10.91, scripts 7.97 lowered 2.37 and raised 4.54,
    // the superscript 2.35 pt right of the subscript. Both draw orders.
    let base_end = 100.0 + 0.722 * 10.91 + 0.556 * 10.91 + 0.778 * 10.91; // "HCO"
    for sub_first in [true, false] {
        let mut runs = vec![Run("HCO", 100.0, 700.0, 10.91, 0.0)];
        let sub = Run("3", base_end, 700.0 - 2.37, 7.97, 0.0);
        let sup = Run("-", base_end + 2.35, 700.0 + 4.54, 7.97, 0.0);
        if sub_first {
            runs.push(sub);
            runs.push(sup);
        } else {
            runs.push(sup);
            runs.push(sub);
        }
        let doc = assert_drawn(page(&runs, ""), &[("3", 700.0 - 2.37), ("-", 700.0 + 4.54)]);
        assert_eq!(text(&doc).lines().count(), 1, "{:?}", text(&doc));
    }
}

#[test]
fn test_a_charge_after_a_bracket_reports_where_it_is_drawn() {
    let runs = [
        Run("[CH", 100.0, 700.0, 10.91, 0.0),
        Run("2", 121.6, 697.63, 7.97, 0.0),
        Run("]", 126.1, 700.0, 10.91, 0.0),
        Run("-", 129.2, 704.54, 7.97, 0.0),
    ];
    let doc = assert_drawn(page(&runs, ""), &[("2", 697.63), ("-", 704.54)]);
    assert_eq!(text(&doc).lines().count(), 1, "{:?}", text(&doc));
}

#[test]
fn test_a_superscript_raised_by_text_rise_reports_the_raised_baseline() {
    let runs = [
        Run("H", 100.0, 700.0, 12.0, 0.0),
        Run("2", 108.7, 700.0, 7.0, 7.0),
        Run("O", 112.6, 700.0, 12.0, 0.0),
    ];
    let doc = assert_drawn(page(&runs, ""), &[("2", 707.0)]);
    assert_eq!(text(&doc).lines().count(), 1, "{:?}", text(&doc));
}

/// A one-page PDF from raw content-stream text, with Helvetica as /F1.
fn page_with_content(content: &str) -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
    ];
    let mut out = b"%PDF-1.4\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = out.len();
    out.extend_from_slice(
        format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1).as_bytes(),
    );
    for o in offsets {
        out.extend_from_slice(format!("{o:010} 00000 n \n").as_bytes());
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

/// A slanted label drawn one glyph at a time, as chart tick labels often
/// are, is one span: nothing in it was moved off where it is drawn.
#[test]
fn test_a_slanted_label_drawn_glyph_by_glyph_stays_one_span() {
    let (c, s) = (30f32.to_radians().cos(), 30f32.to_radians().sin());
    let mut content = String::new();
    let mut x = 200.0f32;
    let mut y = 400.0f32;
    for glyph in ["S", "e", "p", " ", "1", "0"] {
        content.push_str(&format!("BT /F1 10 Tf {c} {s} {} {c} {x} {y} Tm ({glyph}) Tj ET\n", -s));
        // Helvetica advances, about half an em, along the slant.
        x += 5.5 * c;
        y += 5.5 * s;
    }
    let doc = PdfDocument::from_bytes(page_with_content(&content)).expect("parse");
    let spans = doc.extract_spans(0).expect("spans");
    let label: Vec<_> = spans.iter().filter(|s| !s.text.trim().is_empty()).collect();
    assert_eq!(label.len(), 1, "{:?}", label.iter().map(|s| &s.text).collect::<Vec<_>>());
}

/// Two runs on one line whose baselines differ by a fraction of a point (as
/// text layers often set each word) come back as the same spans as on one
/// exact baseline: nothing in them was moved off where it is drawn.
#[test]
fn test_runs_a_fraction_of_a_point_apart_on_one_line_keep_their_spans() {
    let spans_at = |second_y: f32| -> Vec<String> {
        let content = format!(
            "BT /F1 10 Tf 1 0 0 1 100 700 Tm (Hello) Tj ET\n\
             BT /F1 10 Tf 1 0 0 1 125.6 {second_y} Tm (world) Tj ET\n"
        );
        let doc = PdfDocument::from_bytes(page_with_content(&content)).expect("parse");
        doc.extract_spans(0)
            .expect("spans")
            .into_iter()
            .map(|s| s.text)
            .collect()
    };
    assert_eq!(spans_at(700.04), spans_at(700.0));
}
