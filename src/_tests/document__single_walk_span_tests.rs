use super::*;

fn build_pdf(bodies: &[String]) -> Vec<u8> {
    let mut buf: Vec<u8> = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in bodies.iter().enumerate() {
        offsets.push(buf.len());
        buf.extend_from_slice(format!("{} 0 obj\n{}\nendobj\n", i + 1, body).as_bytes());
    }
    let xref = buf.len();
    buf.extend_from_slice(
        format!("xref\n0 {}\n0000000000 65535 f \n", bodies.len() + 1).as_bytes(),
    );
    for off in &offsets {
        buf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    buf.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            bodies.len() + 1
        )
        .as_bytes(),
    );
    buf
}

fn stream(content: &str) -> String {
    format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len())
}

/// One page drawing `content` with `/F1`, a font given by `font`.
fn one_page(content: &str, font: &str, extra: &[String]) -> Vec<u8> {
    let mut bodies = vec![
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 400 200] /Contents 4 0 R \
             /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        stream(content),
        font.to_string(),
    ];
    bodies.extend_from_slice(extra);
    build_pdf(&bodies)
}

const HELVETICA: &str = "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica \
                             /Encoding /WinAnsiEncoding >>";

/// Each non-space glyph of the spans with the x its span reports for it
/// (`TextSpan::to_chars`), in reading order.
fn span_glyph_origins(spans: &[crate::layout::TextSpan]) -> Vec<(char, f32)> {
    spans
        .iter()
        .flat_map(|s| s.to_chars())
        .filter(|c| !c.char.is_whitespace())
        .map(|c| (c.char, c.origin_x))
        .collect()
}

#[test]
fn test_extracting_spans_reads_the_page_without_a_separate_character_walk() {
    let pdf = one_page("BT /F1 12 Tf 20 100 Td (Text on a page) Tj ET", HELVETICA, &[]);
    let doc = PdfDocument::from_bytes(pdf).expect("parse");
    let spans = doc.extract_spans(0).expect("spans");
    assert!(spans.iter().any(|s| s.text.contains("page")), "{spans:?}");
    assert!(
        spans
            .iter()
            .all(|s| s.char_x_offsets.len() == s.text.chars().count()),
        "the glyph origins are stamped: {spans:?}"
    );
    assert_eq!(
        doc.page_chars_cache.lock_or_recover().len(),
        0,
        "span extraction walked the page a second time in character mode"
    );
    let walks = |n: &std::sync::atomic::AtomicUsize| n.load(std::sync::atomic::Ordering::Relaxed);
    assert_eq!(walks(&doc.char_walks), 0, "character-mode walks");
    assert_eq!(walks(&doc.raw_span_extractions), 1, "span walks");
}

/// `Tc` adds to every glyph's advance and `Tw` to the space's (ISO 32000-1
/// §9.4.4), and a `TJ` number moves the pen back by its thousandths of an
/// em (§9.4.3), none of which the nominal glyph widths carry.
#[test]
fn test_span_glyph_origins_follow_char_and_word_spacing_in_a_tj_run() {
    let pdf = one_page(
        "BT /F1 12 Tf 1.5 Tc 4 Tw 20 100 Td [(ab c) -250 (de) 120 (fg)] TJ ET",
        HELVETICA,
        &[],
    );
    let doc = PdfDocument::from_bytes(pdf).expect("parse");
    let spans = doc.extract_spans(0).expect("spans");
    let from_spans = span_glyph_origins(&spans);
    let chars: Vec<(char, f32)> = doc
        .extract_chars(0)
        .expect("chars")
        .iter()
        .filter(|c| !c.char.is_whitespace())
        .map(|c| (c.char, c.origin_x))
        .collect();
    assert_eq!(from_spans.iter().map(|g| g.0).collect::<String>(), "abcdefg", "{spans:?}");
    assert_eq!(from_spans, chars, "{spans:?}");
    // §9.4.4 by hand for `g`: the Helvetica advances of `ab cdef`
    // (556 556 278 500 556 556 278, in thousandths of 12 pt) put it at
    // 59.36 without the text state; seven `Tc`, one `Tw` and the two
    // array numbers move it to 75.42.
    let g = from_spans.last().map(|g| g.1).expect("g");
    assert!((g - 75.42).abs() < 0.01, "g at {g}: {spans:?}");
}

/// A Bengali consonant sequence (no word) whose virama has no advance, and
/// a vowel sign drawn as a run of its own with no advance over the last
/// consonant: the sign goes on that consonant, by the drawn origins.
#[test]
fn test_overlaid_vowel_sign_after_a_zero_advance_virama_keeps_its_base() {
    // Codes A-D: consonant, virama, consonant, consonant; E: vowel sign.
    let cmap = "/CIDInit /ProcSet findresource begin 12 dict begin begincmap \
                    /CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def \
                    /CMapName /Synthetic-UCS def /CMapType 2 def \
                    1 begincodespacerange <00> <FF> endcodespacerange \
                    5 beginbfchar <41> <0995> <42> <09CD> <43> <0996> <44> <0997> <45> <09C1> \
                    endbfchar endcmap CMapName currentdict /CMap defineresource pop end end";
    let font = "<< /Type /Font /Subtype /Type1 /BaseFont /SyntheticBengali \
                    /FirstChar 65 /LastChar 69 /Widths [600 0 500 600 0] /ToUnicode 6 0 R >>";
    let pdf = one_page(
        "BT /F1 20 Tf 1 Tc 50 100 Td (ABCD) Tj ET BT /F1 20 Tf 0 Tc 75.2 100 Td (E) Tj ET",
        font,
        &[stream(cmap)],
    );
    let doc = PdfDocument::from_bytes(pdf).expect("parse");
    let spans = doc.extract_spans(0).expect("spans");
    let text: String = spans.iter().map(|s| s.text.as_str()).collect();
    assert_eq!(text, "\u{0995}\u{09CD}\u{0996}\u{0997}\u{09C1}", "{spans:?}");
    let chars: Vec<(char, f32)> = doc
        .extract_chars(0)
        .expect("chars")
        .iter()
        .filter(|c| c.char != '\u{09C1}')
        .map(|c| (c.char, c.origin_x))
        .collect();
    let base = spans.iter().find(|s| !s.text.is_empty()).expect("base");
    let glyphs: Vec<(char, f32)> = base
        .to_chars()
        .iter()
        .filter(|c| c.char != '\u{09C1}')
        .map(|c| (c.char, c.origin_x))
        .collect();
    assert_eq!(glyphs, chars, "{spans:?}");
    // The sign stands at its own drawn x, after the consonant under it.
    let sign = base.to_chars().into_iter().find(|c| c.char == '\u{09C1}');
    assert_eq!(sign.map(|c| c.origin_x), Some(75.2), "{spans:?}");
}

/// A document with a layer hidden by default (ISO 32000-1:2008 §8.11.4.3)
/// reads every page under that layer filter. A form drawn by three pages
/// at one place is replayed from the form-span cache as on a document
/// without layers (the cache keeps spans apart for each filter set), and
/// each page's spans are the spans a fresh document reads for it.
#[test]
fn test_a_form_is_replayed_on_the_pages_of_a_document_with_a_hidden_layer() {
    let page_content = "q 1 0 0 1 0 0 cm /Fm1 Do Q BT /F1 11 Tf 72 700 Td (Page line) Tj ET";
    let form = "BT /F2 10 Tf 72 500 Td (Form line) Tj (, drawn on every page) Tj ET";
    let page = "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 6 0 R \
             /Resources << /Font << /F1 7 0 R >> /XObject << /Fm1 8 0 R >> >> >>"
        .to_string();
    let pdf = build_pdf(&[
        "<< /Type /Catalog /Pages 2 0 R \
             /OCProperties << /OCGs [9 0 R] /D << /OFF [9 0 R] >> >> >>"
            .to_string(),
        "<< /Type /Pages /Kids [3 0 R 4 0 R 5 0 R] /Count 3 >>".to_string(),
        page.clone(),
        page.clone(),
        page,
        stream(page_content),
        HELVETICA.to_string(),
        format!(
            "<< /Type /XObject /Subtype /Form /BBox [0 0 612 792] \
                 /Resources << /Font << /F2 7 0 R >> >> /Length {} >>\nstream\n{form}\nendstream",
            form.len()
        ),
        "<< /Type /OCG /Name (Hidden notes) >>".to_string(),
    ]);
    let of = |spans: &[crate::layout::TextSpan]| -> Vec<(String, [u32; 4])> {
        spans
            .iter()
            .map(|s| {
                let b = s.bbox;
                (s.text.clone(), [b.x, b.y, b.width, b.height].map(f32::to_bits))
            })
            .collect()
    };
    crate::extractors::text::form_replay_probe::take();
    let doc = PdfDocument::from_bytes(pdf.clone()).expect("parse");
    let mut read = Vec::new();
    for page in [0, 0, 1, 2] {
        read.push((
            page,
            of(&doc
                .extract_spans_raw_with_default_layers(page)
                .expect("spans")),
        ));
    }
    assert!(
        crate::extractors::text::form_replay_probe::take() >= 1,
        "the form is replayed under the document's layer filter"
    );
    for (page, spans) in read {
        let fresh = PdfDocument::from_bytes(pdf.clone()).expect("parse");
        let fresh = of(&fresh
            .extract_spans_raw_with_default_layers(page)
            .expect("spans"));
        assert_eq!(spans, fresh, "page {page}");
        assert!(spans.iter().any(|(t, _)| t.contains("Form line")), "page {page}: {spans:?}");
    }
}

/// A form whose own EMC closes a marked-content sequence the page opened
/// around it reads differently in different surroundings, and under a
/// layer filter its spans are not kept for replay.
#[test]
fn test_a_form_closing_its_callers_marked_content_is_not_replayed_under_a_layer_filter() {
    let page_content = "/P <</MCID 0>> BDC q /Fm1 Do Q BT /F1 11 Tf 72 700 Td (Page line) Tj ET";
    let form = "EMC BT /F2 10 Tf 72 500 Td (Form line) Tj ET";
    let page = "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 6 0 R \
             /Resources << /Font << /F1 7 0 R >> /XObject << /Fm1 8 0 R >> >> >>"
        .to_string();
    let pdf = build_pdf(&[
        "<< /Type /Catalog /Pages 2 0 R \
             /OCProperties << /OCGs [9 0 R] /D << /OFF [9 0 R] >> >> >>"
            .to_string(),
        "<< /Type /Pages /Kids [3 0 R 4 0 R 5 0 R] /Count 3 >>".to_string(),
        page.clone(),
        page.clone(),
        page,
        stream(page_content),
        HELVETICA.to_string(),
        format!(
            "<< /Type /XObject /Subtype /Form /BBox [0 0 612 792] \
                 /Resources << /Font << /F2 7 0 R >> >> /Length {} >>\nstream\n{form}\nendstream",
            form.len()
        ),
        "<< /Type /OCG /Name (Hidden notes) >>".to_string(),
    ]);
    crate::extractors::text::form_replay_probe::take();
    let doc = PdfDocument::from_bytes(pdf).expect("parse");
    for page in [0, 0, 1, 2] {
        let spans = doc
            .extract_spans_raw_with_default_layers(page)
            .expect("spans");
        assert!(spans.iter().any(|s| s.text.contains("Form line")), "page {page}");
    }
    assert_eq!(
        crate::extractors::text::form_replay_probe::take(),
        0,
        "a form that closed its caller's sequence was replayed"
    );
}

/// The pages of a document with a hidden layer, each drawing `contents`
/// (page `i` draws `contents[i]`) and a form `Fm1` of `form` with its own
/// font and the hidden layer as its property `/MC0`, `bbox` its box.
fn layered_form_pages(contents: &[&str], form: &str, bbox: &str) -> Vec<u8> {
    let n = contents.len();
    let mut bodies = vec![
        "<< /Type /Catalog /Pages 2 0 R \
             /OCProperties << /OCGs [5 0 R] /D << /OFF [5 0 R] >> >> >>"
            .to_string(),
        format!(
            "<< /Type /Pages /Kids [{}] /Count {n} >>",
            (0..n)
                .map(|i| format!("{} 0 R", 6 + 2 * i))
                .collect::<Vec<_>>()
                .join(" ")
        ),
        HELVETICA.to_string(),
        format!(
            "<< /Type /XObject /Subtype /Form /BBox [{bbox}] \
                 /Resources << /Font << /F2 3 0 R >> /Properties << /MC0 5 0 R >> >> \
                 /Length {} >>\nstream\n{form}\nendstream",
            form.len()
        ),
        "<< /Type /OCG /Name (Hidden notes) >>".to_string(),
    ];
    for (i, c) in contents.iter().enumerate() {
        bodies.push(format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {} 0 R \
                 /Resources << /Font << /F1 3 0 R >> /XObject << /Fm1 4 0 R >> >> >>",
            7 + 2 * i
        ));
        bodies.push(stream(c));
    }
    build_pdf(&bodies)
}

/// A form that opens the hidden layer's sequence and leaves it open hides
/// what its page draws after it; a page drawing it under the layer filter
/// reads as a fresh document reads it, not from a replay that reopens
/// nothing.
#[test]
fn test_a_form_leaving_a_hidden_layer_open_reads_as_a_fresh_walk_under_a_layer_filter() {
    let page = "q 1 0 0 1 0 0 cm /Fm1 Do Q BT /F1 11 Tf 72 700 Td (Page line) Tj ET";
    let pdf = layered_form_pages(
        &[page, page, page],
        "/OC /MC0 BDC BT /F2 10 Tf 72 500 Td (Form line) Tj ET",
        "0 0 612 792",
    );
    let texts = |doc: &PdfDocument, page: usize| -> Vec<String> {
        doc.extract_spans_raw_with_default_layers(page)
            .expect("spans")
            .iter()
            .map(|s| s.text.clone())
            .collect()
    };
    let doc = PdfDocument::from_bytes(pdf.clone()).expect("parse");
    for page in [0, 0, 1, 2] {
        let fresh = PdfDocument::from_bytes(pdf.clone()).expect("parse");
        assert_eq!(texts(&doc, page), texts(&fresh, page), "page {page}");
    }
}

/// A form whose text runs outside its /BBox is warned of once per page.
/// Drawn twice on each page, under the layer filter, the page that draws
/// it once more reports what a fresh document reports for it.
#[test]
fn test_a_form_hiding_text_outside_its_box_warns_on_every_page_under_a_layer_filter() {
    let twice = "q 1 0 0 1 0 0 cm /Fm1 Do Q q 1 0 0 1 0 50 cm /Fm1 Do Q \
             BT /F1 11 Tf 72 700 Td (Page line) Tj ET";
    let once = "q 1 0 0 1 0 50 cm /Fm1 Do Q BT /F1 11 Tf 72 700 Td (Page line) Tj ET";
    let pdf = layered_form_pages(
        &[twice, twice, twice, once],
        "BT /F2 10 Tf 72 80 Td (Inside the box) Tj 0 -200 Td (Outside the box) Tj ET",
        "0 0 400 120",
    );
    let layout = |doc: &PdfDocument, page: usize| -> Vec<String> {
        doc.take_structured_warnings()
            .into_iter()
            .filter(|w| w.page == Some(page))
            .map(|w| format!("{:?} {}", w.category, w.message))
            .collect()
    };
    let doc = PdfDocument::from_bytes(pdf.clone()).expect("parse");
    for page in [0, 0, 1, 2] {
        doc.extract_spans_raw_with_default_layers(page)
            .expect("spans");
        let _ = layout(&doc, page);
    }
    doc.extract_spans_raw_with_default_layers(3).expect("spans");
    let seen = layout(&doc, 3);
    let fresh = PdfDocument::from_bytes(pdf).expect("parse");
    fresh
        .extract_spans_raw_with_default_layers(3)
        .expect("spans");
    let fresh = layout(&fresh, 3);
    assert!(!fresh.is_empty(), "the page warns of the text outside the box");
    assert_eq!(seen, fresh, "the last page's warnings");
}

/// Two pages drawing one form with its own resources at the same place,
/// a line of several `Tj` with a `q`/`Q` between two of them, and an
/// `/ActualText` scope. Each page's span glyph origins, stamped from the
/// glyphs its span walk recorded, are the origins a separate character
/// walk of a fresh document returns; the second page's form is replayed
/// from the span cache, and no page is walked in character mode.
#[test]
fn test_span_glyph_origins_match_char_walk_across_pages_with_a_shared_form() {
    let page_content = "q 1 0 0 1 0 0 cm /Fm1 Do Q \
             BT /F1 11 Tf 72 700 Td (First) Tj ( second) Tj 0.5 Tc ( third) Tj \
             q 0.2 g Q ( fourth) Tj 0 Tc ET \
             /Span << /ActualText (Swapped) >> BDC BT /F1 11 Tf 72 650 Td (xyz) Tj ET EMC";
    let form = "BT /F2 10 Tf 72 500 Td (Form line) Tj (, drawn twice) Tj ET";
    let pdf = build_pdf(&[
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 5 0 R \
             /Resources << /Font << /F1 6 0 R >> /XObject << /Fm1 7 0 R >> >> >>"
            .to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 5 0 R \
             /Resources << /Font << /F1 6 0 R >> /XObject << /Fm1 7 0 R >> >> >>"
            .to_string(),
        stream(page_content),
        HELVETICA.to_string(),
        format!(
            "<< /Type /XObject /Subtype /Form /BBox [0 0 612 792] \
                 /Resources << /Font << /F2 6 0 R >> >> /Length {} >>\nstream\n{form}\nendstream",
            form.len()
        ),
    ]);
    crate::extractors::text::form_replay_probe::take();
    let doc = PdfDocument::from_bytes(pdf.clone()).expect("parse");
    // A form is recorded for replay on its second draw: page 1 is walked
    // twice, so the form page 2 draws comes from the cache.
    for page in [0, 0, 1] {
        // The page's own walk, as `extract_spans` reads a page the
        // running-head pass did not keep.
        let raw = doc
            .extract_spans_raw_with_default_layers(page)
            .expect("walk");
        let spans = doc.postprocess_spans(page, raw).expect("spans");
        let from_spans: Vec<(char, f32)> = spans
            .iter()
            .filter(|s| !s.char_x_offsets.is_empty())
            .flat_map(|s| s.to_chars())
            .filter(|c| !c.char.is_whitespace())
            .map(|c| (c.char, c.origin_x))
            .collect();
        let fresh = PdfDocument::from_bytes(pdf.clone()).expect("parse");
        let chars: Vec<(char, f32)> = fresh
            .extract_chars(page)
            .expect("chars")
            .iter()
            .filter(|c| !c.char.is_whitespace())
            .map(|c| (c.char, c.origin_x))
            .collect();
        let text: String = spans.iter().map(|s| s.text.as_str()).collect();
        assert!(text.contains("Swapped") && text.contains("Form"), "{text:?}");
        // Every glyph a span places stands where the page draws one of it.
        for (c, x) in &from_spans {
            assert!(
                chars.iter().any(|(d, y)| d == c && (x - y).abs() <= 0.01),
                "page {page}: {c:?} at {x} is drawn nowhere: {spans:?}"
            );
        }
        assert!(!from_spans.is_empty(), "page {page}: no span carries origins");
    }
    assert!(
        crate::extractors::text::form_replay_probe::take() >= 1,
        "the second page's form came from the span cache"
    );
    assert_eq!(doc.char_walks.load(std::sync::atomic::Ordering::Relaxed), 0);
}

/// Three pages each draw one form with its own resources at the same
/// place. The first draw is only noted, the second records the form, and
/// the third replays it: a form drawn once is never copied for a replay
/// that cannot come.
#[test]
fn test_a_form_is_recorded_on_its_second_draw_and_replayed_from_the_third() {
    let page = "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 6 0 R \
             /Resources << /Font << /F1 7 0 R >> /XObject << /Fm1 8 0 R >> >> >>"
        .to_string();
    let form = "BT /F2 10 Tf 72 500 Td (Form line) Tj ET";
    let pdf = build_pdf(&[
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R 4 0 R 5 0 R] /Count 3 >>".to_string(),
        page.clone(),
        page.clone(),
        page,
        stream("q 1 0 0 1 0 0 cm /Fm1 Do Q"),
        HELVETICA.to_string(),
        format!(
            "<< /Type /XObject /Subtype /Form /BBox [0 0 612 792] \
                 /Resources << /Font << /F2 7 0 R >> >> /Length {} >>\nstream\n{form}\nendstream",
            form.len()
        ),
    ]);
    let doc = PdfDocument::from_bytes(pdf).expect("parse");
    crate::extractors::text::form_replay_probe::take();
    let replays: Vec<usize> = (0..3)
        .map(|page| {
            let raw = doc
                .extract_spans_raw_with_default_layers(page)
                .expect("walk");
            assert!(raw.iter().any(|s| s.text.contains("Form line")), "page {page}: {raw:?}");
            crate::extractors::text::form_replay_probe::take()
        })
        .collect();
    assert_eq!(replays, vec![0, 0, 1]);
}

/// A form replayed from the span cache names its runs for the form's own
/// fonts. Three pages give `/F1` three different fonts and draw, at one
/// place, a form whose own `/F1` is Times-Roman: the third page's form
/// comes from the cache, and on every page the form's run is Times-Roman
/// and the page's run is the page's font.
#[test]
fn test_a_form_replayed_from_the_span_cache_keeps_the_form_s_own_fonts() {
    let page = |font: u32| {
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 6 0 R \
                 /Resources << /Font << /F1 {font} 0 R >> /XObject << /Fm1 10 0 R >> >> >>"
        )
    };
    let form = "BT /F1 10 Tf 72 500 Td (Form line) Tj ET";
    let font = |base: &str| format!("<< /Type /Font /Subtype /Type1 /BaseFont /{base} >>");
    let pdf = build_pdf(&[
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R 4 0 R 5 0 R] /Count 3 >>".to_string(),
        page(7),
        page(8),
        page(9),
        stream("q 1 0 0 1 0 0 cm /Fm1 Do Q BT /F1 12 Tf 72 700 Td (Page line) Tj ET"),
        font("Helvetica"),
        font("Courier"),
        font("Helvetica-Oblique"),
        format!(
            "<< /Type /XObject /Subtype /Form /BBox [0 0 612 792] \
                 /Resources << /Font << /F1 11 0 R >> >> /Length {} >>\nstream\n{form}\nendstream",
            form.len()
        ),
        font("Times-Roman"),
    ]);
    let doc = PdfDocument::from_bytes(pdf).expect("parse");
    crate::extractors::text::form_replay_probe::take();
    for (page, page_font) in [(0, "Helvetica"), (1, "Courier"), (2, "Helvetica-Oblique")] {
        let spans = doc.extract_spans(page).expect("spans");
        let font_of = |text: &str| {
            spans
                .iter()
                .find(|s| s.text.contains(text))
                .map(|s| s.font_name.clone())
        };
        assert_eq!(font_of("Form line").as_deref(), Some("Times-Roman"), "page {page}: {spans:?}");
        assert_eq!(font_of("Page line").as_deref(), Some(page_font), "page {page}: {spans:?}");
    }
    assert!(
        crate::extractors::text::form_replay_probe::take() >= 1,
        "the third page's form came from the span cache"
    );
}

/// Reading a page's text does not classify the page: the check of a
/// short page for a scan wrote only a debug line, and runs only when
/// that line is written.
#[cfg(feature = "ocr")]
#[test]
fn test_reading_a_short_page_s_text_does_not_classify_the_page() {
    let pdf = build_pdf(&[
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
             /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        stream("BT /F1 12 Tf 72 700 Td (Hi) Tj ET"),
        HELVETICA.to_string(),
    ]);
    let doc = PdfDocument::from_bytes(pdf).expect("parse");
    let text = doc.extract_text(0).expect("text");
    assert!(text.contains("Hi"), "{text:?}");
    // The library's tests install no logger: debug lines are not
    // written, and the check behind one must not run.
    assert!(!log::log_enabled!(log::Level::Debug), "a debug logger is installed");
    assert_eq!(
        doc.page_classifications
            .load(std::sync::atomic::Ordering::Relaxed),
        0,
        "the page was classified for a debug line no one reads"
    );
}

/// A page with no glyphs is told apart without classifying it in full:
/// whether it warns of a missing text layer is decided by its images and
/// paths alone. A blank page warns of nothing; a page that is half an
/// image warns, as the full classification would have it.
#[test]
fn test_a_page_with_no_glyphs_is_judged_by_its_images_and_paths_alone() {
    let no_text_layer = |w: &[crate::extractors::warnings::Warning]| {
        w.iter()
            .any(|w| w.category == crate::extractors::warnings::WarningCategory::NoTextLayer)
    };
    let blank = build_pdf(&[
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R >>".to_string(),
        stream(""),
    ]);
    let half_picture = build_pdf(&[
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
             /Resources << /XObject << /Im0 5 0 R >> >> >>"
            .to_string(),
        stream("q 306 0 0 792 0 0 cm /Im0 Do Q"),
        "<< /Type /XObject /Subtype /Image /Width 1 /Height 1 /ColorSpace /DeviceGray \
             /BitsPerComponent 8 /Length 1 >>\nstream\nA\nendstream"
            .to_string(),
    ]);
    for (name, pdf, warns) in [
        ("blank", blank, false),
        ("half a picture", half_picture, true),
    ] {
        let doc = PdfDocument::from_bytes(pdf).expect("parse");
        assert_eq!(doc.extract_text(0).expect("text").trim(), "", "{name}");
        let warnings = doc.take_structured_warnings();
        assert_eq!(no_text_layer(&warnings), warns, "{name}: {warnings:?}");
        assert_eq!(
            doc.page_classifications
                .load(std::sync::atomic::Ordering::Relaxed),
            0,
            "{name}: the page was classified in full to decide one warning"
        );
    }
}

/// The shared read of a page's spans is the cache's own list, not a copy.
#[test]
fn test_the_shared_read_of_a_page_s_spans_is_the_cached_list() {
    let pdf = build_pdf(&[
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
             /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        stream("BT /F1 12 Tf 72 700 Td (One line) Tj ET"),
        HELVETICA.to_string(),
    ]);
    let doc = PdfDocument::from_bytes(pdf).expect("parse");
    let cached = doc.page_spans(0).expect("spans");
    let shared = doc.visible_spans_shared(0).expect("spans");
    assert!(std::sync::Arc::ptr_eq(&cached, &shared));
}

/// Assembling a page from the spans the cache shares gives the text an
/// owned copy of them gives, with tables off (the layout tables then read
/// the shared list) and with a region filter (which makes its own list).
#[test]
fn test_assembling_from_shared_spans_reads_as_assembling_from_a_copy() {
    let content = "BT /F1 12 Tf 72 700 Td (A first line of text) Tj ET \
             BT /F1 12 Tf 72 680 Td (and a second one) Tj ET \
             BT /F1 12 Tf 320 700 Td (Col 2 row 1) Tj ET BT /F1 12 Tf 320 680 Td (Col 2 row 2) Tj ET \
             BT /F1 12 Tf 72 100 Td (excluded foot) Tj ET";
    let pdf = build_pdf(&[
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
             /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        stream(content),
        HELVETICA.to_string(),
    ]);
    let doc = PdfDocument::from_bytes(pdf).expect("parse");
    let spans = doc.page_spans(0).expect("spans");
    let plain = crate::converters::ConversionOptions {
        extract_tables: false,
        ..Default::default()
    };
    let filtered = crate::converters::ConversionOptions {
        exclude_regions: vec![crate::geometry::Rect::new(0.0, 0.0, 612.0, 150.0)],
        ..plain.clone()
    };
    for options in [plain, filtered] {
        let shared = doc
            .assemble_text_from_shared_spans(0, std::sync::Arc::clone(&spans), &options)
            .expect("shared");
        let owned = doc
            .assemble_text_from_spans(0, (*spans).clone(), &options)
            .expect("owned");
        assert_eq!(shared, owned);
        assert!(shared.contains("second one"), "{shared:?}");
        assert_eq!(
            shared.contains("excluded foot"),
            options.exclude_regions.is_empty(),
            "{shared:?}"
        );
    }
}
