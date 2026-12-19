//! A table cell is split into words where the producer drew a space glyph,
//! whatever that glyph's advance, also when the font's `/ToUnicode` gives the
//! space code no usable character. Two value cells, one set in a font with a
//! narrow space (0.25 em) and one with a wide space (0.6 em), each read as two
//! words, not as one word glued across the space's advance:
//!
//! * a `/ToUnicode` entry that maps the space code to U+0000 names no character
//!   (§9.10.2); the font's encoding names the glyph `space`, and that is the
//!   character (the glyph-name route of §9.10.2);
//! * an entry that maps it to U+200B ZERO WIDTH SPACE names a word break, which
//!   is where the words part.

use pdf_oxide::document::PdfDocument;

/// A ToUnicode CMap mapping the codes 0x41..0x7A to themselves and the space
/// code 0x20 to `space_to` (a CMap destination string such as `<0000>`).
fn to_unicode(space_to: &str) -> String {
    let mut ranges = String::new();
    ranges.push_str("1 beginbfrange\n<41> <7A> <0041>\nendbfrange\n");
    ranges.push_str(&format!("1 beginbfchar\n<20> {space_to}\nendbfchar\n"));
    format!(
        "/CIDInit /ProcSet findresource begin 12 dict begin begincmap\n\
         /CMapName /Adobe-Identity-UCS def /CMapType 2 def\n\
         1 begincodespacerange\n<00> <FF>\nendcodespacerange\n{ranges}\
         endcmap CMapName currentdict /CMap defineresource pop end end"
    )
}

/// A ruled grid, 3 rows x 2 columns: header, the two cells under test (left in
/// /F1 with a 250-unit space, right in /F2 with a 600-unit space), a last row.
fn page(space_to: &str) -> Vec<u8> {
    page_with(space_to, 250, "(Head) Tj", "(Alpha Beta) Tj")
}

/// The grid of [`page`], with /F1's space advance `f1_space` and its header
/// and value cells drawn by `head` and `value`.
fn page_with(space_to: &str, f1_space: u32, head: &str, value: &str) -> Vec<u8> {
    let mut content = String::new();
    for y in [710.0f32, 690.0, 670.0, 650.0] {
        content.push_str(&format!("0.7 w 95 {y} m 420 {y} l S\n"));
    }
    for x in [95.0f32, 260.0, 420.0] {
        content.push_str(&format!("0.7 w {x} 650 m {x} 710 l S\n"));
    }
    content.push_str("BT /F1 10 Tf\n");
    content
        .push_str(&format!("1 0 0 1 100 695 Tm {head} /F2 10 Tf 1 0 0 1 265 695 Tm (Name) Tj\n"));
    content.push_str(&format!("/F1 10 Tf 1 0 0 1 100 675 Tm {value}\n"));
    content.push_str("/F2 10 Tf 1 0 0 1 265 675 Tm (Gamma Delta) Tj\n");
    content
        .push_str("/F1 10 Tf 1 0 0 1 100 655 Tm (Last) Tj /F2 10 Tf 1 0 0 1 265 655 Tm (Row) Tj\n");
    content.push_str("ET");
    let cmap = to_unicode(space_to);
    let font = |space: u32, cmap_id: u32| {
        let mut widths = vec![500u32; 91];
        widths[0] = space;
        let widths: Vec<String> = widths.iter().map(u32::to_string).collect();
        format!(
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /FirstChar 32 /LastChar 122 \
             /Widths [{}] /Encoding /WinAnsiEncoding /ToUnicode {cmap_id} 0 R >>",
            widths.join(" ")
        )
    };
    let objects: Vec<String> = vec![
        "<< /Type /Catalog /Pages 2 0 R >>".into(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".into(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R /F2 6 0 R /F3 8 0 R >> >> >>"
            .into(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        font(f1_space, 7),
        font(600, 7),
        format!("<< /Length {} >>\nstream\n{cmap}\nendstream", cmap.len()),
        // /F3: /F1's face under another name, so a run in it is a run of its
        // own.
        font(f1_space, 7).replace("/Helvetica", "/Helvetica-Second"),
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

fn cell_texts(space_to: &str) -> Vec<String> {
    let doc = PdfDocument::from_bytes(page(space_to)).expect("open");
    doc.extract_tables(0)
        .expect("tables")
        .iter()
        .flat_map(|t| &t.rows)
        .flat_map(|r| &r.cells)
        .map(|c| c.text.clone())
        .collect()
}

#[test]
fn test_a_space_mapped_to_nul_parts_the_words_of_a_cell_in_a_narrow_or_wide_space_font() {
    let cells = cell_texts("<0000>");
    assert!(!cells.is_empty(), "the ruled grid is detected as a table");
    assert!(cells.iter().any(|c| c == "Alpha Beta"), "narrow space: {cells:?}");
    assert!(cells.iter().any(|c| c == "Gamma Delta"), "wide space: {cells:?}");
}

#[test]
fn test_a_space_mapped_to_zero_width_space_parts_the_words_of_a_cell() {
    let cells = cell_texts("<200B>");
    assert!(cells.iter().any(|c| c == "Alpha Beta"), "narrow space: {cells:?}");
    assert!(cells.iter().any(|c| c == "Gamma Delta"), "wide space: {cells:?}");
}

/// Guard: a space with no ToUnicode entry at all (an empty destination) falls
/// to the encoding, as it always did.
#[test]
fn test_a_space_mapped_to_nothing_still_reads_as_a_space() {
    let cells = cell_texts("<>");
    assert!(
        cells.iter().any(|c| c == "Alpha Beta") && cells.iter().any(|c| c == "Gamma Delta"),
        "{cells:?}"
    );
}

/// The words of a cell set as two runs (the second in another font of the
/// same metrics) and parted by positioning alone, by the advance of the first
/// font's own narrow space (0.12 em, below a generic em-based word gap),
/// which that font shows elsewhere in a drawn space: the cell still reads as
/// two words.
#[test]
fn test_a_positioned_gap_of_the_fonts_own_narrow_space_parts_the_words_of_a_cell() {
    let doc = PdfDocument::from_bytes(page_with(
        "<0020>",
        120,
        "(Head Key) Tj",
        "(Alpha) Tj /F3 10 Tf 1 0 0 1 126.2 675 Tm (Beta) Tj",
    ))
    .expect("open");
    let cells: Vec<String> = doc
        .extract_tables(0)
        .expect("tables")
        .iter()
        .flat_map(|t| &t.rows)
        .flat_map(|r| &r.cells)
        .map(|c| c.text.clone())
        .collect();
    assert!(cells.iter().any(|c| c == "Alpha Beta"), "{cells:?}");
}

/// Two runs of Han ideographs (in two fonts of one face) a space's advance
/// apart, in a font that shows its space elsewhere on the page. Han is written
/// without spaces between words: the gap is spacing, and no space is read.
#[test]
fn test_a_space_wide_gap_between_han_runs_is_not_a_word_space() {
    let cmap = "/CIDInit /ProcSet findresource begin 12 dict begin begincmap\n\
                1 begincodespacerange <00> <FF> endcodespacerange\n\
                3 beginbfchar <41> <4E00> <42> <4E8C> <20> <0020> endbfchar\n\
                endcmap CMapName currentdict /CMap defineresource pop end end";
    // The ideographs advance a full em, the space 0.12 em (1.44 pt at 12 pt):
    // a 1.5 pt gap is a space's advance, well under the generic glyph-width
    // word gap.
    let content = "BT /F1 12 Tf 1 0 0 1 72 720 Tm (A B) Tj\n\
                   1 0 0 1 72 700 Tm (AA) Tj /F2 12 Tf 1 0 0 1 97.5 700 Tm (BB) Tj ET";
    let font = |name: &str| {
        format!(
            "<< /Type /Font /Subtype /Type1 /BaseFont /{name} /Encoding /WinAnsiEncoding \
             /FirstChar 32 /LastChar 66 /Widths [120 {}1000 1000] /ToUnicode 7 0 R >>",
            "0 ".repeat(32)
        )
    };
    let objects: Vec<String> = vec![
        "<< /Type /Catalog /Pages 2 0 R >>".into(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".into(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> >>"
            .into(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        font("Helvetica"),
        font("Helvetica-Second"),
        format!("<< /Length {} >>\nstream\n{cmap}\nendstream", cmap.len()),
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
    let doc = PdfDocument::from_bytes(pdf).expect("open");
    let words: Vec<String> = doc
        .extract_words(0)
        .unwrap()
        .into_iter()
        .map(|w| w.text)
        .collect();
    assert!(
        words
            .iter()
            .any(|w| w == "\u{4E00}\u{4E00}\u{4E8C}\u{4E8C}"),
        "{words:?}"
    );
}

/// A space glyph mapped to no character, with the next run set back over it
/// (a break opportunity a producer puts inside a URL): no space shows on the
/// page, and none is read.
#[test]
fn test_a_broken_space_the_next_run_is_set_back_over_is_no_space() {
    // /F1 sets its glyphs 0.5 em and the space 0.25 em at 10 pt: "www.iso"
    // ends at 135, its space at 137.5; ".org", a run of its own (in another
    // marked-content sequence, as a tagged producer sets it), starts back at
    // 135.
    let pdf = page_with(
        "<0000>",
        250,
        "(Head) Tj",
        "/Span <</MCID 0>> BDC (www.iso ) Tj EMC /Span <</MCID 1>> BDC 1 0 0 1 135 675 Tm (.org) Tj EMC",
    );
    let text = PdfDocument::from_bytes(pdf)
        .expect("open")
        .extract_text(0)
        .unwrap();
    assert!(text.contains("www.iso.org"), "{text:?}");
}

/// The same, with the two runs merged into one (no marked content between
/// them): the run's box falls short of its advances by the space's advance.
#[test]
fn test_a_broken_space_inside_a_merged_run_is_no_space() {
    let pdf = page_with("<0000>", 250, "(Head) Tj", "(www.iso ) Tj 1 0 0 1 135 675 Tm (.org) Tj");
    let text = PdfDocument::from_bytes(pdf)
        .expect("open")
        .extract_text(0)
        .unwrap();
    assert!(text.contains("www.iso.org"), "{text:?}");
}
