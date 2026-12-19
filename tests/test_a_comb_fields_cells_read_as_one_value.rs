//! A comb field's characters, one to a cell, read as one value.
//!
//! ISO 32000-1:2008 Table 228: a text field with the Comb flag (bit 25 of
//! `/Ff`) and a `/MaxLen` "shall be automatically divided into as many
//! equally spaced positions, or combs, as the value of MaxLen, and the text is
//! laid out into those combs". The space between two cells is the layout of
//! the field, not a space in its value, yet the text read from the widget's
//! appearance put a word break between every cell: a five-digit number came
//! out as five words.

use pdf_oxide::extractors::forms::FormExtractor;
use pdf_oxide::PdfDocument;

/// Ff bit 25.
const COMB: u32 = 1 << 24;

/// A page with one text widget over a 100 x 20 box, drawn by an appearance
/// that shows `cells` one per 20-unit cell, and the field entries `field`.
fn comb_page(field: &str, cells: &str) -> Vec<u8> {
    let mut content = String::from("/Tx BMC\nq BT /Helv 12 Tf 0 g\n");
    for (i, c) in cells.chars().enumerate() {
        if c != ' ' {
            content.push_str(&format!("1 0 0 1 {} 5 Tm ({c}) Tj\n", 7 + 20 * i));
        }
    }
    content.push_str("ET Q\nEMC\n");
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [4 0 R] \
         /DR << /Font << /Helv 6 0 R >> >> >> >>"
            .to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 100] /Annots [4 0 R] >>".to_string(),
        format!(
            "<< /Type /Annot /Subtype /Widget /FT /Tx /T (code) {field} \
             /DA (/Helv 12 Tf 0 g) /Rect [50 40 150 60] /AP << /N 5 0 R >> >>"
        ),
        format!(
            "<< /Type /XObject /Subtype /Form /BBox [0 0 100 20] \
             /Resources << /Font << /Helv 6 0 R >> >> /Length {} >>\nstream\n{content}endstream",
            content.len()
        ),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_string(),
    ];
    let mut pdf: Vec<u8> = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    pdf.extend_from_slice(
        format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1).as_bytes(),
    );
    for off in offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            objects.len() + 1
        )
        .as_bytes(),
    );
    pdf
}

fn page_text(pdf: Vec<u8>) -> String {
    PdfDocument::from_bytes(pdf)
        .expect("open")
        .extract_text(0)
        .expect("text")
}

#[test]
fn test_comb_field_value_reads_as_one_word() {
    let text = page_text(comb_page(&format!("/Ff {COMB} /MaxLen 5 /V (40721)"), "40721"));
    assert!(text.contains("40721"), "the cells are one value: {text:?}");
}

#[test]
fn test_comb_field_without_a_value_reads_its_cells_as_one_word() {
    let text = page_text(comb_page(&format!("/Ff {COMB} /MaxLen 5"), "40721"));
    assert!(text.contains("40721"), "the cells are one value: {text:?}");
}

#[test]
fn test_comb_field_with_an_empty_cell_keeps_the_gap() {
    // The value's own space is an empty cell, and stays a space.
    let text = page_text(comb_page(&format!("/Ff {COMB} /MaxLen 5"), "40 21"));
    assert!(text.contains("40 21"), "the empty cell is the value's space: {text:?}");
}

#[test]
fn test_comb_field_reports_its_cell_count() {
    let doc = PdfDocument::from_bytes(comb_page(&format!("/Ff {COMB} /MaxLen 5"), "1")).unwrap();
    let fields = FormExtractor::extract_fields(&doc).expect("fields");
    assert_eq!(fields[0].comb_cells(), Some(5));
}

#[test]
fn test_field_without_the_comb_flag_has_no_cells() {
    let doc = PdfDocument::from_bytes(comb_page("/MaxLen 5", "1")).unwrap();
    let fields = FormExtractor::extract_fields(&doc).expect("fields");
    assert_eq!(fields[0].comb_cells(), None);
    // Nor does a comb flag on a multiline field (Table 228: Comb is
    // meaningful only when Multiline, Password and FileSelect are clear).
    let multiline = (1 << 12) | COMB;
    let doc =
        PdfDocument::from_bytes(comb_page(&format!("/Ff {multiline} /MaxLen 5"), "1")).unwrap();
    let fields = FormExtractor::extract_fields(&doc).expect("fields");
    assert_eq!(fields[0].comb_cells(), None);
}

#[test]
fn test_comb_field_with_an_enormous_max_len_is_read_by_its_drawn_characters() {
    // /MaxLen is the file's own number; the cells read are only those drawn.
    let text = page_text(comb_page(&format!("/Ff {COMB} /MaxLen 2000000000"), "40721"));
    for digit in ['4', '0', '7', '2', '1'] {
        assert!(text.contains(digit), "{text:?}");
    }
}
