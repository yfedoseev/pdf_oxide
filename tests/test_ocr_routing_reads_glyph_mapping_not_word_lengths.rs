//! Whether a page's text layer is usable is decided by whether its codes map
//! to Unicode (ISO 32000-1:2008 §9.10.2), not by how long its words are.
//!
//! A page whose every code maps through its font's encoding is the text the
//! file says it is, whatever its words look like: a list of short words, a
//! table of codes, or text in a language whose words are one or two letters.
//! A page whose codes have no Unicode value is unusable, and goes to OCR.

use pdf_oxide::extractors::auto::{PageKind, ReasonCode};
use pdf_oxide::page_read_options::{PageReadOptions, RunningArtifacts};
use pdf_oxide::PdfDocument;

/// A one-page document whose page shows `content` with font object 5,
/// `font`, plus `extra` objects numbered from 6.
fn document(content: &str, font: &str, extra: &[String]) -> Vec<u8> {
    let mut objects: Vec<String> = vec![
        "<< /Type /Catalog /Pages 2 0 R >>".into(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".into(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .into(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        font.into(),
    ];
    objects.extend(extra.iter().cloned());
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

const HELVETICA: &str =
    "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>";

/// Lines of `words`, one line per entry, set in Helvetica down the page.
fn lines_of(lines: &[&str]) -> String {
    let mut content = String::new();
    for (i, line) in lines.iter().enumerate() {
        let y = 740 - 16 * i as i32;
        content.push_str(&format!("BT /F1 11 Tf 72 {y} Td ({line}) Tj ET\n"));
    }
    content
}

fn classify(pdf: Vec<u8>) -> (PageKind, ReasonCode, String) {
    let doc = PdfDocument::from_bytes(pdf).expect("open");
    let c = doc.classify_page(0).expect("classify");
    let text = doc.extract_text(0).expect("text");
    (c.kind, c.reason, text)
}

#[test]
fn test_a_fully_mapped_page_of_short_words_keeps_its_text_layer() {
    // Every token is one or two letters, as in a language of short words or
    // a list of particles; every code maps through WinAnsiEncoding.
    let line = "a an to be is it of on at by in up so no we he me us do go";
    let lines = [line; 12];
    let (kind, reason, text) = classify(document(&lines_of(&lines), HELVETICA, &[]));
    assert!(text.contains("of on at by"), "{text:?}");
    assert_eq!(kind, PageKind::TextLayer, "reason {reason:?}: {text:?}");
}

#[test]
fn test_a_fully_mapped_table_of_short_codes_keeps_its_text_layer() {
    // A table of two-letter codes, each repeated down its column: short
    // tokens and adjacent repeats, all mapped.
    let lines = [
        "AB AB AB CD CD CD EF EF EF GH GH GH",
        "IJ IJ IJ KL KL KL MN MN MN OP OP OP",
        "QR QR QR ST ST ST UV UV UV WX WX WX",
        "AB AB AB CD CD CD EF EF EF GH GH GH",
        "IJ IJ IJ KL KL KL MN MN MN OP OP OP",
        "QR QR QR ST ST ST UV UV UV WX WX WX",
        "AB AB AB CD CD CD EF EF EF GH GH GH",
        "IJ IJ IJ KL KL KL MN MN MN OP OP OP",
    ];
    let (kind, reason, text) = classify(document(&lines_of(&lines), HELVETICA, &[]));
    assert!(text.contains("KL KL KL"), "{text:?}");
    assert_eq!(kind, PageKind::TextLayer, "reason {reason:?}: {text:?}");
}

/// A ToUnicode CMap mapping codes 0x41 and 0x42 only.
const TWO_CODE_TOUNICODE: &str = "/CIDInit /ProcSet findresource begin 12 dict begin begincmap \
     1 begincodespacerange <0000> <FFFF> endcodespacerange \
     2 beginbfchar <0041> <0041> <0042> <0042> endbfchar endcmap";

#[test]
fn test_a_page_whose_codes_have_no_unicode_value_goes_to_ocr() {
    // A composite font whose ToUnicode maps two codes, on a page that shows
    // long runs of codes it leaves unmapped (§9.10.2: no method applies).
    let font = "<< /Type /Font /Subtype /Type0 /BaseFont /Sample /Encoding /Identity-H \
                /DescendantFonts [6 0 R] /ToUnicode 7 0 R >>";
    let extra = vec![
        "<< /Type /Font /Subtype /CIDFontType2 /BaseFont /Sample \
         /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> \
         /CIDToGIDMap /Identity /DW 500 >>"
            .to_string(),
        format!(
            "<< /Length {} >>\nstream\n{TWO_CODE_TOUNICODE}\nendstream",
            TWO_CODE_TOUNICODE.len()
        ),
    ];
    let mut content = String::new();
    for i in 0..12 {
        let y = 740 - 16 * i;
        // One mapped code, then a long run of unmapped ones.
        content.push_str(&format!(
            "BT /F1 11 Tf 72 {y} Td <0041004300440045004600470048004900500051005200530054> Tj ET\n"
        ));
    }
    let (kind, reason, text) = classify(document(&content, font, &extra));
    assert_ne!(kind, PageKind::TextLayer, "reason {reason:?}: {text:?}");
    assert_eq!(reason, ReasonCode::GlyphMappingMissing, "{text:?}");
}

/// A ToUnicode CMap mapping the space and the capitals A to Z to themselves,
/// and nothing else.
const CAPITALS_TOUNICODE: &str = "/CIDInit /ProcSet findresource begin 12 dict begin begincmap \
     1 begincodespacerange <0000> <FFFF> endcodespacerange \
     2 beginbfrange <0020> <0020> <0020> <0041> <005A> <0041> endbfrange endcmap";

/// A composite Identity-H font whose ToUnicode is `cmap`.
fn composite(cmap: &str) -> (String, Vec<String>) {
    let font = "<< /Type /Font /Subtype /Type0 /BaseFont /Sample /Encoding /Identity-H \
                /DescendantFonts [6 0 R] /ToUnicode 7 0 R >>"
        .to_string();
    let extra = vec![
        "<< /Type /Font /Subtype /CIDFontType2 /BaseFont /Sample \
         /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> \
         /CIDToGIDMap /Identity /DW 500 >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{cmap}\nendstream", cmap.len()),
    ];
    (font, extra)
}

/// `word` as two-byte codes, followed by one code (0x0001) the CMap leaves
/// unmapped: one code in seven has no Unicode value.
fn word_with_one_unmapped_code(word: &str) -> String {
    let mut hex: String = word.bytes().map(|b| format!("{b:04X}")).collect();
    hex.push_str("0001");
    hex
}

const WORDS: [&str; 6] = ["HOUSES", "GARDEN", "RIVERS", "WINDOW", "MARKET", "BRIDGE"];

#[test]
fn test_a_page_with_a_few_unmapped_codes_routes_alike_whether_shown_by_tj_or_tj_arrays() {
    let (font, extra) = composite(CAPITALS_TOUNICODE);
    // The same words on the same lines, once as one string each (Tj) and
    // once inside an array (TJ): the codes shown are the same, so is the
    // share of them with no Unicode value, and so is the verdict.
    let mut tj = String::new();
    let mut tj_array = String::new();
    for i in 0..12 {
        let y = 740 - 16 * i;
        let line: String = WORDS
            .iter()
            .map(|w| word_with_one_unmapped_code(w) + "0020")
            .collect();
        tj.push_str(&format!("BT /F1 11 Tf 72 {y} Td <{line}> Tj ET\n"));
        tj_array.push_str(&format!("BT /F1 11 Tf 72 {y} Td [<{line}>] TJ ET\n"));
    }
    let (kind_tj, reason_tj, text) = classify(document(&tj, &font, &extra));
    assert!(text.contains("GARDEN"), "{text:?}");
    let (kind_array, reason_array, _) = classify(document(&tj_array, &font, &extra));
    assert_eq!(
        (kind_array, reason_array),
        (kind_tj, reason_tj),
        "a code is counted once however it is shown"
    );
    assert_eq!(kind_tj, PageKind::TextLayer, "one code in seven unmapped: {reason_tj:?}");
}

/// A two-page document whose pages each draw the form object 8, which shows
/// `form_content` in font object 5 (`font`, with `extra` from object 6).
fn two_pages_drawing_one_form(form_content: &str, font: &str, extra: &[String]) -> Vec<u8> {
    let page = |contents: usize| {
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {contents} 0 R \
             /Resources << /XObject << /Fm1 8 0 R >> >> >>"
        )
    };
    let draw = "q /Fm1 Do Q";
    let mut objects: Vec<String> = vec![
        "<< /Type /Catalog /Pages 2 0 R >>".into(),
        "<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 >>".into(),
        page(9),
        page(10),
        font.into(),
    ];
    objects.extend(extra.iter().cloned());
    // Pad to object 8 when `extra` holds fewer than two objects.
    while objects.len() < 7 {
        objects.push("<< >>".into());
    }
    objects.push(format!(
        "<< /Type /XObject /Subtype /Form /BBox [0 0 612 792] \
         /Resources << /Font << /F1 5 0 R >> >> /Length {} >>\nstream\n{form_content}\nendstream",
        form_content.len()
    ));
    for _ in 0..2 {
        objects.push(format!("<< /Length {} >>\nstream\n{draw}\nendstream", draw.len()));
    }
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

#[test]
fn test_every_page_drawing_a_form_of_unmapped_codes_goes_to_ocr() {
    let (font, extra) = composite(TWO_CODE_TOUNICODE);
    let mut content = String::new();
    for i in 0..12 {
        let y = 740 - 16 * i;
        content.push_str(&format!(
            "BT /F1 11 Tf 72 {y} Td <0041004300440045004600470048004900500051005200530054> Tj ET\n"
        ));
    }
    let doc =
        PdfDocument::from_bytes(two_pages_drawing_one_form(&content, &font, &extra)).expect("open");
    for page in 0..2 {
        let c = doc.classify_page(page).expect("classify");
        assert_eq!(c.reason, ReasonCode::GlyphMappingMissing, "page {page}: {:?}", c.kind);
    }
}

#[test]
fn test_a_filtered_read_of_a_page_does_not_change_how_the_page_routes() {
    // The unmapped text sits in an optional content group; a read that
    // leaves the group out sees none of it, but the page itself still shows
    // it, and the page's verdict is about what it shows.
    let (font, mut extra) = composite(TWO_CODE_TOUNICODE);
    let mut content = String::from("/OC /L1 BDC\n");
    for i in 0..12 {
        let y = 740 - 16 * i;
        content.push_str(&format!(
            "BT /F1 11 Tf 72 {y} Td <0041004300440045004600470048004900500051005200530054> Tj ET\n"
        ));
    }
    content.push_str("EMC\n");
    extra.push("<< /Type /OCG /Name (Hidden) >>".into());
    let mut pdf = document(&content, &font, &extra);
    // Give the page the group as /L1 and the catalog its optional content.
    let pdf_text = String::from_utf8_lossy(&pdf).into_owned();
    let patched = pdf_text
        .replacen(
            "/Resources << /Font << /F1 5 0 R >> >>",
            "/Resources << /Font << /F1 5 0 R >> /Properties << /L1 8 0 R >> >>",
            1,
        )
        .replacen(
            "<< /Type /Catalog /Pages 2 0 R >>",
            "<< /Type /Catalog /Pages 2 0 R /OCProperties << /OCGs [8 0 R] /D << /ON [8 0 R] >> >> >>",
            1,
        );
    // The xref offsets move with the patch: let the parser recover them.
    pdf = patched.into_bytes();
    let doc = PdfDocument::from_bytes(pdf).expect("open");
    let _ = doc.extract_text(0).expect("text");
    let hidden: std::collections::HashSet<String> = ["Hidden".to_string()].into();
    let _ = doc
        .extract_text_filtered(0, hidden, Default::default())
        .expect("filtered");
    let c = doc.classify_page(0).expect("classify");
    assert_eq!(c.reason, ReasonCode::GlyphMappingMissing, "{:?}", c.kind);
}

#[test]
fn test_a_simple_font_page_whose_glyph_names_have_no_unicode_value_is_judged_by_its_text() {
    // A simple font, not embedded and not a standard one, whose encoding
    // names glyphs no Unicode value is known for and which has no ToUnicode:
    // §9.10.2 gives its codes no Unicode value, and the characters the base
    // encoding leaves in their place are a guess. Its codes are not evidence
    // that the text is the page's, so the text alone decides: here, runs of
    // fragments that read as a broken layer.
    let font = "<< /Type /Font /Subtype /Type1 /BaseFont /PrivateGlyphs \
                /Encoding << /Type /Encoding /Differences [65 /g01 /g02 /g03 /g04 /g05 /g06 /g07 /g08] >> \
                /FirstChar 65 /LastChar 72 /Widths [500 500 500 500 500 500 500 500] >>";
    let line = "A B C D E F G H AB CD EF GH A B C D E F G H AB CD";
    let lines = [line; 12];
    let (kind, reason, text) = classify(document(&lines_of(&lines), font, &[]));
    assert_ne!(kind, PageKind::TextLayer, "reason {reason:?}: {text:?}");
}

/// Bytes of a PDF whose objects are `objects` in order, numbered from 1.
fn pdf_of(objects: &[String]) -> Vec<u8> {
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

#[test]
fn test_a_form_drawn_inside_another_counts_on_every_page_that_draws_the_outer_one() {
    // Form B shows codes its font leaves unmapped; form A draws B. The first
    // page draws B and then A, so A is read with B already cached; the
    // second page draws A alone, and still shows B's codes.
    let (font, extra) = composite(TWO_CODE_TOUNICODE);
    let mut b_content = String::new();
    for i in 0..12 {
        let y = 740 - 16 * i;
        b_content.push_str(&format!(
            "BT /F1 11 Tf 72 {y} Td <0041004300440045004600470048004900500051005200530054> Tj ET\n"
        ));
    }
    let a_content = "q /FmB Do Q";
    let form = |content: &str, resources: &str| {
        format!(
            "<< /Type /XObject /Subtype /Form /BBox [0 0 612 792] /Resources {resources} \
             /Length {} >>\nstream\n{content}\nendstream",
            content.len()
        )
    };
    let page = |contents: usize| {
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {contents} 0 R \
             /Resources << /XObject << /FmA 8 0 R /FmB 9 0 R >> >> >>"
        )
    };
    let stream = |s: &str| format!("<< /Length {} >>\nstream\n{s}\nendstream", s.len());
    let mut objects: Vec<String> = vec![
        "<< /Type /Catalog /Pages 2 0 R >>".into(),
        "<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 >>".into(),
        page(10),
        page(11),
        font,
    ];
    objects.extend(extra);
    objects.push(form(a_content, "<< /XObject << /FmB 9 0 R >> >>"));
    objects.push(form(&b_content, "<< /Font << /F1 5 0 R >> >>"));
    objects.push(stream("q /FmB Do Q q /FmA Do Q"));
    objects.push(stream("q /FmA Do Q"));
    // The two pages show the same lines at the same places, which the
    // search for running heads and feet would take for a repeated head; it
    // is turned off so each page is read as it is.
    let mut doc = PdfDocument::from_bytes(pdf_of(&objects)).expect("open");
    doc.set_page_read_options(
        PageReadOptions::default().with_running_artifacts(RunningArtifacts::Off),
    );
    for page in 0..2 {
        let text = doc.extract_text(page).expect("text");
        assert!(text.contains('A'), "page {page} shows the nested form's text: {text:?}");
        let c = doc.classify_page(page).expect("classify");
        assert_eq!(c.reason, ReasonCode::GlyphMappingMissing, "page {page}: {:?}", c.kind);
    }
}

#[test]
fn test_codes_a_symbolic_font_maps_by_no_method_but_shows_as_themselves_are_a_guess() {
    // A symbolic simple font whose /Differences names only codes the page
    // does not show: the letters it shows have no Unicode value by any
    // method (§9.10.2), and are shown as the code points they are. That is
    // a guess, not evidence the page's text is unusable: the page is judged
    // by its text, here long words, and keeps its text layer.
    let font = "<< /Type /Font /Subtype /Type1 /BaseFont /PrivateSymbols \
                /Encoding << /Type /Encoding /Differences [200 /g01] >> \
                /FirstChar 32 /LastChar 122 /Widths [] /FontDescriptor 6 0 R >>";
    let descriptor = "<< /Type /FontDescriptor /FontName /PrivateSymbols /Flags 4 \
                      /FontBBox [0 0 1000 1000] /ItalicAngle 0 /Ascent 800 /Descent -200 \
                      /CapHeight 700 /StemV 80 >>"
        .to_string();
    let line = "Houses Gardens Rivers Windows Markets Bridges Mountains";
    let lines = [line; 12];
    let (kind, reason, text) = classify(document(&lines_of(&lines), font, &[descriptor]));
    assert!(text.contains("Gardens"), "{text:?}");
    assert_eq!(kind, PageKind::TextLayer, "reason {reason:?}: {text:?}");
}
