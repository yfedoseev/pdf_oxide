//! An OCR'd form's text layer: every glyph set in the grey its scan sampled,
//! near-blacks a tenth apart (`0.016 g`, `0.145 g`, `0.078 g`). Splitting
//! runs at every change of fill colour cut the words into a run per glyph,
//! and on a full page the fragments were read apart (a label's first
//! letters on one line, its rest many lines later). Greys the eye reads as
//! one black are one ink; a word set in red among black words is still a run
//! of its own, and greys stepping away from black glyph by glyph do not
//! drift into one run.
//!
//! The text is invented.

use pdf_oxide::document::PdfDocument;

/// Grey levels a scan samples for one black, cycled glyph by glyph.
const GREYS: [&str; 3] = ["0.0157", "0.1451", "0.0784"];

fn page() -> Vec<u8> {
    let mut c = String::from("BT /F1 9 Tf\n");
    let line = |c: &mut String, x: f32, y: f32, text: &str| {
        c.push_str(&format!("1 0 0 1 {x} {y} Tm\n"));
        for (i, ch) in text.chars().enumerate() {
            let ch = match ch {
                '(' | ')' | '\\' => format!("\\{ch}"),
                _ => ch.to_string(),
            };
            c.push_str(&format!("{} g ({ch}) Tj\n", GREYS[i % 3]));
        }
    };
    line(&mut c, 72.0, 700.0, "Parcel Mark: ________");
    line(&mut c, 72.0, 680.0, "Gate Code: ________");
    line(&mut c, 72.0, 660.0, "Shelf Row: ________");
    c.push_str(
        "0 g 1 0 0 1 72 640 Tm (Mark the box if ) Tj 1 0 0 rg (urgent) Tj 0 g ( and sign.) Tj\n",
    );
    // The same greys set one glyph per `TJ`, merged after the fact.
    c.push_str("1 0 0 1 72 620 Tm\n");
    for (i, ch) in "Bin Label:".chars().enumerate() {
        c.push_str(&format!("{} g [({ch})] TJ\n", GREYS[i % 3]));
    }
    // Process black in CMYK beside black in grey: one ink.
    c.push_str("1 0 0 1 72 600 Tm 0 0 0 1 k (Lot ) Tj 0 g (Number) Tj\n");
    // A grey stepping a sixth further from black at every glyph: the run
    // compares with the ink it began in, so it ends once that is too far.
    c.push_str("1 0 0 1 72 580 Tm\n");
    for (i, ch) in "abcdef".chars().enumerate() {
        c.push_str(&format!("{:.3} g ({ch}) Tj\n", i as f32 * 0.16));
    }
    c.push_str("ET\n");
    pdf(&c)
}

/// An invisible text layer alone on its page, as an OCR'd scan's is, each
/// piece in its own sampled grey: the second piece drawn back over the
/// first one's trailing space from `x`.
fn invisible_page(x: f32) -> Vec<u8> {
    let mut c = String::from("BT /F1 9 Tf 3 Tr\n");
    c.push_str("1 0 0 1 72 700 Tm 0.0157 g (Notes ) Tj 0.0784 g (on ) Tj 0.0157 g (the ) Tj\n");
    c.push_str("1 0 0 1 72 560 Tm 0.0157 g (Fe ) Tj\n");
    c.push_str(&format!("1 0 0 1 {x} 560 Tm 0.0784 g (rn ) Tj\n"));
    c.push_str("1 0 0 1 91.83 560 Tm 0.0157 g (Valley) Tj 0 Tr\n");
    c.push_str("ET\n");
    pdf(&c)
}

fn pdf(c: &str) -> Vec<u8> {
    let objs = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>".to_string(),
        format!("<< /Length {} >>\nstream\n{c}endstream", c.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Times-Roman /Encoding /WinAnsiEncoding >>"
            .to_string(),
    ];
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offs = Vec::new();
    for (i, body) in objs.iter().enumerate() {
        offs.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = out.len();
    out.extend_from_slice(format!("xref\n0 {}\n0000000000 65535 f \n", objs.len() + 1).as_bytes());
    for off in &offs {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            objs.len() + 1
        )
        .as_bytes(),
    );
    out
}

#[test]
fn test_words_in_near_black_greys_are_one_span() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let spans = doc.extract_spans(0).expect("spans");
    let texts: Vec<String> = spans.iter().map(|s| s.text.clone()).collect();
    for label in ["Parcel Mark:", "Gate Code:", "Shelf Row:"] {
        assert!(
            texts.iter().any(|t| t.contains(label)),
            "{label} is one run, not a run per grey glyph: {texts:?}"
        );
    }
}

/// Guard: the text surface reads the labels whole.
#[test]
fn test_words_in_near_black_greys_are_read_whole() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let text = doc.extract_text(0).expect("text");
    for label in ["Parcel Mark:", "Gate Code:", "Shelf Row:"] {
        assert!(text.contains(label), "{label} read whole:\n{text}");
    }
}

/// Guard: a word set in red among black words is a run of its own.
#[test]
fn test_a_red_word_among_black_ones_is_a_span_of_its_own() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let spans = doc.extract_spans(0).expect("spans");
    assert!(
        spans.iter().any(|s| s.text.trim() == "urgent"),
        "{:?}",
        spans.iter().map(|s| s.text.clone()).collect::<Vec<_>>()
    );
}

/// Glyphs set one per `TJ` in near-black greys merge into one run too.
#[test]
fn test_near_black_glyphs_set_one_per_tj_are_one_span() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let spans = doc.extract_spans(0).expect("spans");
    let texts: Vec<String> = spans.iter().map(|s| s.text.clone()).collect();
    assert!(texts.iter().any(|t| t.contains("Bin Label:")), "{texts:?}");
}

/// Process black in CMYK and black in grey are one ink.
#[test]
fn test_cmyk_black_beside_grey_black_is_one_span() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let spans = doc.extract_spans(0).expect("spans");
    let texts: Vec<String> = spans.iter().map(|s| s.text.clone()).collect();
    assert!(texts.iter().any(|t| t.contains("Lot Number")), "{texts:?}");
}

/// Greys stepping away from black glyph by glyph do not chain into one
/// run: a run is compared with the ink it began in.
#[test]
fn test_a_grey_ramp_does_not_drift_into_one_span() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let spans = doc.extract_spans(0).expect("spans");
    let texts: Vec<String> = spans.iter().map(|s| s.text.clone()).collect();
    assert!(!texts.iter().any(|t| t.contains("abcdef")), "{texts:?}");
    assert!(texts.iter().any(|t| t.contains("ab")), "{texts:?}");
}

/// Invisible text draws no ink: an OCR layer's pieces still part at each
/// change of shade, and a piece drawn back into the last letter before it
/// joins that word.
#[test]
fn test_an_invisible_layers_piece_drawn_into_a_letter_joins_its_word() {
    let doc = PdfDocument::from_bytes(invisible_page(80.47)).expect("open");
    let text = doc.extract_text(0).expect("text");
    assert!(text.contains("Fern Valley"), "{text}");
}

/// A piece starting just past the last letter's ink, over the space the
/// layer wrote after it, follows that space: a scanner's layer that starts
/// every word a little early over the space before it keeps its words apart.
#[test]
fn test_an_invisible_layers_piece_past_the_ink_keeps_the_space() {
    let doc = PdfDocument::from_bytes(invisible_page(81.32)).expect("open");
    let text = doc.extract_text(0).expect("text");
    assert!(text.contains("Fe rn Valley"), "{text}");
    // Times at 8 pt: each word starts under a point past the last word's
    // ink, over the two-point space the layer wrote after it.
    let mut c = String::from("BT /F1 8 Tf 3 Tr\n");
    for (x, w) in [
        (72.0, "pens "),
        (87.4, "they "),
        (101.9, "wrote "),
        (120.9, "for "),
        (131.0, "us"),
    ] {
        c.push_str(&format!("1 0 0 1 {x} 500 Tm 0.0157 g ({w}) Tj\n"));
    }
    c.push_str("0 Tr ET\n");
    let doc = PdfDocument::from_bytes(pdf(&c)).expect("open");
    let text = doc.extract_text(0).expect("text");
    let flat = text.split_whitespace().collect::<Vec<_>>().join(" ");
    assert!(flat.contains("pens they wrote for us"), "{text}");
}
