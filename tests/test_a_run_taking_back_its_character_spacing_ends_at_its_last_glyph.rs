//! A run that takes back its character spacing after every glyph ends at
//! its last glyph.
//!
//! ISO 32000-1:2008 §9.3.2 and §9.4.4: character spacing (`Tc`) is added to
//! the advance of every glyph, the last one too, and a `TJ` number moves the
//! pen back by its value in thousandths of the font size. A producer that
//! sets a large `Tc` and takes it back with a `TJ` number after each glyph
//! draws the glyphs at their natural advance; the spacing after the last
//! glyph, which no number follows, draws nothing. The run's box reached past
//! its last glyph by that spacing, more than the width of the run itself.
//!
//! The same glyphs shown with the spacing standing (one string, no numbers)
//! are spread across the line, and the run keeps that spread.

use pdf_oxide::PdfDocument;

/// Advances, at 5.76 pt, of the Helvetica glyphs used.
const DIGIT: f32 = 0.556 * 5.76;
const COMMA: f32 = 0.278 * 5.76;

fn pdf(tc: f32, show: &str) -> Vec<u8> {
    let content = format!("BT {tc} Tc 5.76 0 0 5.76 952 462.19 Tm /F1 1 Tf {show} ET");
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 1224 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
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

/// The page's spans as `text@x+width`, and the left and right edges of the
/// boxes of its spans and of its chars.
fn edges(bytes: Vec<u8>) -> (String, (f32, f32), (f32, f32)) {
    let doc = PdfDocument::from_bytes(bytes).expect("open");
    let spans = doc.extract_spans(0).expect("spans");
    let chars = doc.extract_chars(0).expect("chars");
    let text: String = spans
        .iter()
        .map(|s| format!("{}@{:.2}+{:.2}", s.text, s.bbox.x, s.bbox.width))
        .collect::<Vec<_>>()
        .join(" ");
    let extent = |boxes: Vec<(f32, f32)>| {
        boxes
            .iter()
            .fold((f32::MAX, f32::MIN), |(lo, hi), &(x0, x1)| (lo.min(x0), hi.max(x1)))
    };
    let span_edges = extent(
        spans
            .iter()
            .map(|s| (s.bbox.x, s.bbox.x + s.bbox.width))
            .collect(),
    );
    let char_edges = extent(
        chars
            .iter()
            .map(|c| (c.bbox.x, c.bbox.x + c.bbox.width))
            .collect(),
    );
    (text, span_edges, char_edges)
}

/// A figure drawn the way a report table sets its numbers: a large `Tc`,
/// taken back after each glyph by a `TJ` number a little larger than it.
#[test]
fn test_a_run_taking_back_its_spacing_ends_at_its_last_glyph() {
    for (tc, show, want, backs) in [
        (
            3.3607f32,
            "[(4) 3375 (,) 3348 (5) 3375 (3) 3375 (2)] TJ",
            "4,532",
            [3375.0f32, 3348.0, 3375.0, 3375.0],
        ),
        (
            4.1107,
            "[(1) 4125 (,) 4098 (2) 4125 (5) 4125 (2)] TJ",
            "1,252",
            [4125.0, 4098.0, 4125.0, 4125.0],
        ),
    ] {
        let (text, span, chars) = edges(pdf(tc, show));
        let read: String = text
            .split(' ')
            .filter_map(|p| p.split('@').next())
            .collect();
        assert_eq!(read, want, "{text}");
        // Each number moves the pen back by a little more than the spacing
        // after its glyph: the next glyph stands at the natural advance.
        let moved: f32 = backs.iter().map(|n| (tc - n / 1000.0) * 5.76).sum();
        let last_x = 952.0 + 3.0 * DIGIT + COMMA + moved;
        let ink_end = last_x + DIGIT;
        for (what, (x0, x1)) in [("spans", span), ("chars", chars)] {
            assert!((x0 - 952.0).abs() <= 0.5, "{want}: {what} start at {x0}, not 952: {text}");
            assert!(
                (x1 - ink_end).abs() <= 0.5,
                "{want}: {what} end at {x1}, the last glyph at {ink_end}: {text}"
            );
        }
    }
}

/// The same glyphs shown with the spacing standing are spread across the
/// line, and the run keeps that spread.
#[test]
fn test_a_run_whose_spacing_stands_keeps_its_spread() {
    let tc = 3.3607f32;
    let (_, span, chars) = edges(pdf(tc, "(4,532) Tj"));
    let ink_end = 952.0 + 4.0 * DIGIT + COMMA + 4.0 * tc * 5.76;
    assert!(span.1 >= ink_end - 0.5, "spans end at {}, the last glyph at {ink_end}", span.1);
    assert!(
        (chars.1 - ink_end).abs() <= 0.5,
        "chars end at {}, the last glyph at {ink_end}",
        chars.1
    );
}
