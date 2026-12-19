//! A tagged table cell in a right-to-left script joins its runs right to
//! left, as the tagged text path reads the same sequence.
//!
//! The cell assembler joined a cell's runs left to right by position, whatever
//! the script, so a Hebrew cell drawn as two words read them in visual order:
//! `extract_text` gave `שלום עולם` and the table in markdown and HTML
//! `עולם שלום`. A number in a Hebrew cell was placed the same wrong way. Both
//! assemblers now share one rule: a cell of right-to-left letters reads right
//! to left, one mixing them with Latin keeps content order.

use pdf_oxide::PdfDocument;

/// Codes `A`–`F` are Hebrew letters through the font's ToUnicode CMap.
const HEBREW: [(char, u32); 6] = [
    ('A', 0x05E9),
    ('B', 0x05DC),
    ('C', 0x05D5),
    ('D', 0x05DE),
    ('E', 0x05E2),
    ('F', 0x05DD),
];

/// One tagged row of three cells. Each cell is a list of (x, show string)
/// runs, drawn in the order given, the glyphs of each run left to right.
fn page(cells: &[&[(u32, &str)]]) -> Vec<u8> {
    let mut cmap = String::from(
        "/CIDInit /ProcSet findresource begin 12 dict begin begincmap /CMapName /X def \
         1 begincodespacerange <00> <FF> endcodespacerange 6 beginbfchar\n",
    );
    for (code, uni) in HEBREW {
        cmap.push_str(&format!("<{:02X}> <{uni:04X}>\n", code as u32));
    }
    cmap.push_str("endbfchar endcmap CMapName currentdict /CMap defineresource pop end end");
    let mut content = String::new();
    for (mcid, runs) in cells.iter().enumerate() {
        content.push_str(&format!("/TD << /MCID {mcid} >> BDC\n"));
        for (x, text) in runs.iter() {
            content.push_str(&format!("BT /F1 12 Tf {x} 700 Td ({text}) Tj ET\n"));
        }
        content.push_str("EMC\n");
    }
    let cell_refs: Vec<String> = (0..cells.len())
        .map(|i| format!("{} 0 R", 10 + i))
        .collect();
    let mut objects = vec![
        "<< /Type /Catalog /Pages 2 0 R /MarkInfo << /Marked true >> /StructTreeRoot 7 0 R >>"
            .to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /StructParents 0 /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}endstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /ToUnicode 6 0 R >>".to_string(),
        format!("<< /Length {} >>\nstream\n{cmap}\nendstream", cmap.len()),
        "<< /Type /StructTreeRoot /K 8 0 R /ParentTree 9 0 R >>".to_string(),
        format!("<< /Type /StructElem /S /Table /P 7 0 R /K {} 0 R >>", 10 + cells.len()),
        format!("<< /Nums [0 [{}]] >>", cell_refs.join(" ")),
    ];
    for mcid in 0..cells.len() {
        objects.push(format!(
            "<< /Type /StructElem /S /TD /P {} 0 R /Pg 3 0 R /K {mcid} >>",
            10 + cells.len()
        ));
    }
    objects.push(format!("<< /Type /StructElem /S /TR /P 8 0 R /K [{}] >>", cell_refs.join(" ")));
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

/// The page's markdown and HTML, bidi controls removed.
fn surfaces() -> [String; 2] {
    // שלום (ABCF) and עולם (ECBF), each drawn glyph by glyph left to right:
    // the first word on the right and drawn first.
    let words: &[(u32, &str)] = &[(120, "FCBA"), (60, "FBCE")];
    let number: &[(u32, &str)] = &[(320, "FCBA"), (260, "\\(2024\\)")];
    let latin: &[(u32, &str)] = &[(500, "world"), (460, "hello")];
    let doc = PdfDocument::from_bytes(page(&[words, number, latin])).unwrap();
    let opts = Default::default();
    let clean = |s: String| {
        s.chars()
            .filter(|c| !matches!(c, '\u{2066}'..='\u{2069}' | '\u{200E}' | '\u{200F}'))
            .collect()
    };
    [
        clean(doc.to_markdown(0, &opts).unwrap()),
        clean(doc.to_html(0, &opts).unwrap()),
    ]
}

#[test]
fn test_a_hebrew_cell_reads_its_words_right_to_left() {
    for out in surfaces() {
        assert!(out.contains("שלום עולם"), "{out}");
    }
}

#[test]
fn test_a_number_in_a_hebrew_cell_follows_the_hebrew() {
    for out in surfaces() {
        assert!(out.contains("שלום (2024)"), "{out}");
    }
}

#[test]
fn test_a_latin_cell_still_reads_left_to_right() {
    for out in surfaces() {
        assert!(out.contains("hello world"), "{out}");
    }
}

/// A cell whose words are separated by a run that is itself a space reads
/// with one space between them, not two.
#[test]
fn test_a_space_run_between_hebrew_words_is_the_only_space() {
    let spaced: &[(u32, &str)] = &[(120, "FCBA"), (106, " "), (60, "FBCE")];
    let doc = PdfDocument::from_bytes(page(&[spaced])).unwrap();
    let md = doc.to_markdown(0, &Default::default()).unwrap();
    assert!(md.contains("שלום עולם") && !md.contains("שלום  עולם"), "{md}");
}
