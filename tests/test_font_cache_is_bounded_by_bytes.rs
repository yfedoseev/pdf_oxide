//! The cross-document font cache is bounded by the bytes it retains, not
//! only by how many fonts it holds.
//!
//! Every parsed font keeps its embedded program (`FontInfo::embedded_font_data`)
//! alive for as long as the cache holds it, and the cache held up to 1,024
//! fonts regardless of size. A run over mixed documents therefore retained
//! the heaviest programs it had met — CJK fonts run to tens of megabytes
//! each — and one process reached 4.15 GB resident after 250 documents while
//! any single document peaked at 51 MB. An entry count is
//! size-blind; a cache that is meant to bound memory has to count bytes.
//!
//! The four fixture fonts (two DejaVu Sans faces, DejaVu Sans Mono and the
//! Standard Symbols CFF) are embedded in one page as four fonts. Under a
//! budget smaller than their sum the cache must let the oldest go and report
//! a retained size within the budget; under the default budget all four stay.
//!
//! The global cache is process-wide, so this file holds the only tests of it
//! in this binary.

use pdf_oxide::fonts::global_cache::{
    clear_global_font_cache, global_font_cache_byte_stats, global_font_cache_stats,
    set_global_font_cache_byte_budget,
};
use pdf_oxide::PdfDocument;

const FONTS: [&[u8]; 4] = [
    include_bytes!("fixtures/fonts/DejaVuSans.ttf"),
    include_bytes!("fixtures/fonts/DejaVuSans-Bold.ttf"),
    include_bytes!("fixtures/fonts/DejaVuSansMono.ttf"),
    include_bytes!("fixtures/fonts/StandardSymbolsPS.otf"),
];

/// One page using four embedded fonts, one word each.
fn four_font_page() -> Vec<u8> {
    let mut content = String::new();
    for i in 0..4 {
        content.push_str(&format!("BT /F{i} 12 Tf 72 {} Td (Word) Tj ET\n", 700 - 20 * i));
    }
    let content = content.into_bytes();
    let mut objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
           /Resources << /Font << /F0 5 0 R /F1 8 0 R /F2 11 0 R /F3 14 0 R >> >> >>"
            .to_vec(),
        [
            format!("<< /Length {} >>\nstream\n", content.len()).into_bytes(),
            content,
            b"\nendstream".to_vec(),
        ]
        .concat(),
    ];
    for (i, program) in FONTS.iter().enumerate() {
        let font_obj = 5 + 3 * i;
        let desc_obj = font_obj + 1;
        let file_obj = font_obj + 2;
        let (subtype, file_key, file_dict) = if i == 3 {
            ("Type1", "FontFile3", "/Subtype /OpenType ")
        } else {
            ("TrueType", "FontFile2", "")
        };
        objects.push(
            format!(
                "<< /Type /Font /Subtype /{subtype} /BaseFont /Fixture{i} /FirstChar 32 \
                 /LastChar 126 /Encoding /WinAnsiEncoding /FontDescriptor {desc_obj} 0 R >>"
            )
            .into_bytes(),
        );
        objects.push(
            format!(
                "<< /Type /FontDescriptor /FontName /Fixture{i} /Flags 32 \
                 /FontBBox [-100 -250 1000 900] /ItalicAngle 0 /Ascent 900 /Descent -220 \
                 /CapHeight 700 /StemV 80 /{file_key} {file_obj} 0 R >>"
            )
            .into_bytes(),
        );
        objects.push(
            [
                format!("<< {file_dict}/Length {} >>\nstream\n", program.len()).into_bytes(),
                program.to_vec(),
                b"\nendstream".to_vec(),
            ]
            .concat(),
        );
    }
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(body);
        pdf.extend_from_slice(b"\nendobj\n");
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

fn load_fonts() {
    let doc = PdfDocument::from_bytes(four_font_page()).expect("fixture parses");
    let text = doc.extract_text(0).expect("extracts");
    assert!(text.contains("Word"), "{text:?}");
}

#[test]
fn test_the_cache_keeps_within_its_byte_budget_and_reports_it() {
    let total: usize = FONTS.iter().map(|f| f.len()).sum();
    let budget = total / 2;

    // Under the default budget the four fonts all fit.
    clear_global_font_cache();
    load_fonts();
    let (entries, _) = global_font_cache_stats();
    let (bytes, max_bytes) = global_font_cache_byte_stats();
    assert_eq!(entries, 4, "four distinct programs, four entries");
    assert!(bytes >= total, "the retained size counts the programs: {bytes} < {total}");
    assert!(max_bytes >= total, "the default budget holds this page: {max_bytes}");

    // Under half their size the oldest go, and what stays fits the budget.
    clear_global_font_cache();
    set_global_font_cache_byte_budget(budget);
    load_fonts();
    let (entries, _) = global_font_cache_stats();
    let (bytes, max_bytes) = global_font_cache_byte_stats();
    assert_eq!(max_bytes, budget);
    assert!(bytes <= budget, "retained {bytes} bytes over a budget of {budget}");
    assert!((1..4).contains(&entries), "some fonts were let go, not all: {entries}");

    // Lowering the budget below what is held evicts at once.
    set_global_font_cache_byte_budget(1);
    let (bytes, _) = global_font_cache_byte_stats();
    assert!(bytes <= 1, "a budget cut evicts immediately: {bytes}");
    assert_eq!(global_font_cache_stats().0, 0);

    set_global_font_cache_byte_budget(usize::MAX);
    clear_global_font_cache();
}
