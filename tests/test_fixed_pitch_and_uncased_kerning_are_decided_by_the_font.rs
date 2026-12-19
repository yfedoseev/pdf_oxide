//! A letter-spaced line is read by its own spacing, and a kern inside a
//! word is the same kern in every script.
//!
//! A code listing is shown one glyph per string at a fixed pitch, wider
//! than the glyphs, so the room after each glyph is wider than a
//! proportional face's would be; it is not a word gap. That was decided
//! from a list of Latin family names, so a face of any other name read
//! `add(a,b)` as `add (a , b )`. And a small kern between two letters was
//! kept inside a word only for lowercase Latin letters: the same kern
//! between Arabic letters, which have no case, became a space.

use pdf_oxide::PdfDocument;

/// Bytes `a`..`d` map to four Arabic letters.
const TO_UNICODE: &str = "/CIDInit /ProcSet findresource begin\n12 dict begin begincmap\n\
/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def\n\
/CMapName /Synthetic-UCS def\n/CMapType 2 def\n\
1 begincodespacerange <00> <FF> endcodespacerange\n\
4 beginbfchar\n<61> <0643> <62> <062A> <63> <0627> <64> <0628>\nendbfchar\n\
endcmap CMapName currentdict /CMap defineresource pop end end";

fn page(content: &str) -> Vec<u8> {
    let widths = vec!["600"; 95].join(" ");
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R /F2 7 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}endstream", content.len()),
        format!(
            "<< /Type /Font /Subtype /Type1 /BaseFont /SynthCode-Regular /FirstChar 32 \
             /LastChar 126 /Widths [{widths}] /FontDescriptor 6 0 R >>"
        ),
        "<< /Type /FontDescriptor /FontName /SynthCode-Regular /Flags 33 \
         /FontBBox [0 -200 600 800] /ItalicAngle 0 /Ascent 800 /Descent -200 \
         /CapHeight 700 /StemV 80 /MissingWidth 600 >>"
            .to_string(),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /ToUnicode 8 0 R >>".to_string(),
        format!("<< /Length {} >>\nstream\n{TO_UNICODE}\nendstream", TO_UNICODE.len()),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    pdf.extend_from_slice(b"xref\n0 9\n0000000000 65535 f \n");
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size 9 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

/// `add(a,b)` one glyph per show in a 12 pt fixed-pitch face whose name is
/// on no list, each glyph 0.95 em after the last: 0.35 em of room after
/// every 0.6 em glyph.
#[test]
fn test_a_fixed_pitch_face_of_any_name_reads_code_without_spaces() {
    let mut content = String::new();
    for (k, c) in "add(a,b)".chars().enumerate() {
        // `(` and `)` are escaped in a string literal (§7.3.4.2).
        let glyph = if matches!(c, '(' | ')') {
            format!("\\{c}")
        } else {
            c.to_string()
        };
        content.push_str(&format!(
            "BT /F1 12 Tf {:.1} 700 Td ({glyph}) Tj ET\n",
            72.0 + 11.4 * k as f32
        ));
    }
    let text = PdfDocument::from_bytes(page(&content))
        .expect("open")
        .extract_text(0)
        .expect("text");
    assert!(text.contains("add(a,b)"), "{text:?}");
}

/// The same listing with a word gap of one cell more: `int x`.
#[test]
fn test_a_fixed_pitch_face_keeps_a_word_gap_of_one_cell() {
    let mut content = String::new();
    for (k, c) in ["i", "n", "t", "", "x"].iter().enumerate() {
        if !c.is_empty() {
            content.push_str(&format!(
                "BT /F1 12 Tf {:.1} 700 Td ({c}) Tj ET\n",
                72.0 + 11.4 * k as f32
            ));
        }
    }
    let text = PdfDocument::from_bytes(page(&content))
        .expect("open")
        .extract_text(0)
        .expect("text");
    assert!(text.contains("int x"), "{text:?}");
}

/// Two words of Arabic letters, each set as two runs with a small kern
/// between them, then a word space: the kern stays inside the word.
#[test]
fn test_a_kern_between_uncased_letters_stays_inside_the_word() {
    // Helvetica at 12 pt: space 3.34 pt; a 1.5 pt kern is below 0.75 of it.
    let content = "BT /F2 12 Tf 300 700 Td (ab) Tj ET\n\
                   BT /F2 12 Tf 315.0 700 Td (cd) Tj ET\n";
    let text = PdfDocument::from_bytes(page(content))
        .expect("open")
        .extract_text(0)
        .expect("text");
    assert!(!text.contains(' '), "a kern became a space: {text:?}");
}
