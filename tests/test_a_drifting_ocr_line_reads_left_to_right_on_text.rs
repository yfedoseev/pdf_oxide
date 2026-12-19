//! An unmarked OCR line whose word baselines drift across a row-band
//! boundary reads left to right on `.text` in a tagged document.
//!
//! A scanned book's producer tags each page's image as a `/Figure` and
//! leaves the OCR text layer unmarked. The OCR layer sets each word on its
//! own fitted baseline; on one line of an officer roster the words rise
//! 1.9 pt from left to right (299.8 … 301.7) across the 3 pt band boundary
//! at y = 300. The structure-order assembler appends unmarked spans in
//! row-band order, keying each span on its *own* quantised baseline, so the
//! first words fell in band 100 and the last in band 101 and the line was
//! emitted tail first: `E. BUMSIDE. Maj.-Gen. G. B. McCLELLAN, Maj.-Gen.
//! A.`. The untagged path keys its rows on `snap_baselines_to_rows` — the
//! baseline of the row a span is printed on, not its own — and reads the
//! line in order; the structure-order assembler now does the same for the
//! spans no structure element claims — and a page none of whose text the
//! tree names is now assembled geometrically in the first place.
//! ISO 32000-1:2008 §9.4.4: a horizontal run does not move along the
//! vertical axis as it is painted, so words a producer set on one line
//! belong to one row however their OCR baselines were fitted.

use pdf_oxide::PdfDocument;

const WORDS: [&str; 6] = [
    "Colonel",
    "Fifth",
    "Regiment",
    "Infantry",
    "Commanding",
    "Brigade",
];
/// Helvetica advance widths (AFM, 1000/em) for the letters the words use.
fn advance(s: &str, size: f32) -> f32 {
    s.chars()
        .map(|c| match c {
            'i' | 'l' | 'f' | 't' | 'I' => 250.0,
            'r' => 333.0,
            'a' | 'e' | 'g' | 'n' | 'o' | 'd' | 'y' | 'B' | 'R' | 'F' => 600.0,
            'm' | 'C' => 830.0,
            _ => 556.0,
        })
        .map(|w| w / 1000.0 * size)
        .sum()
}

/// Row `row`'s words: the six, rotated so no two rows read alike.
fn row_words(row: usize) -> Vec<&'static str> {
    WORDS
        .iter()
        .cycle()
        .skip(row % 6)
        .take(6)
        .copied()
        .collect()
}

fn page() -> Vec<u8> {
    let mut c = String::new();
    // Twelve rows of a roster at 20 pt on a 42 pt leading, landscape, each
    // word a word space after the one before it. Every row's baseline is one
    // point above a multiple of three, and the OCR layer's word baselines
    // rise 0.4 pt per word from left to right, so the row's first three
    // words quantise to one 3 pt band and its last three to the next. A 7 pt
    // word from a smaller run ends the row a few points below the baseline —
    // the shape of the page that showed this.
    for row in 0..12 {
        let base = 619.0 - 42.0 * row as f32;
        let mut x = 30.0;
        for (k, w) in row_words(row).iter().enumerate() {
            let y = base + 0.4 * k as f32;
            c.push_str(&format!("BT /F1 20 Tf 1 0 0 1 {x:.2} {y:.2} Tm ({w}) Tj ET\n"));
            x += advance(w, 20.0) + 6.0;
        }
        c.push_str(&format!(
            "BT /F1 7 Tf 1 0 0 1 {:.2} {:.2} Tm (AND) Tj ET\n",
            x + 8.0,
            base - 4.1
        ));
    }
    build_page(&c)
}

/// A tagged document whose structure tree holds one `/Figure` for the page
/// scan, marked-content id 0; the OCR text layer is not marked.
fn build_page(content: &str) -> Vec<u8> {
    let content = content.as_bytes().to_vec();
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R /MarkInfo << /Marked true >> /StructTreeRoot 6 0 R >>"
            .to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 850 792] /Contents 4 0 R \
           /StructParents 0 /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_vec(),
        [
            format!("<< /Length {} >>\nstream\n", content.len()).into_bytes(),
            content,
            b"\nendstream".to_vec(),
        ]
        .concat(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_vec(),
        b"<< /Type /StructTreeRoot /K [7 0 R] /ParentTree << /Nums [0 [7 0 R]] >> >>".to_vec(),
        b"<< /Type /StructElem /S /Figure /P 6 0 R /Pg 3 0 R /K 0 >>".to_vec(),
    ];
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

#[test]
fn test_every_row_reads_left_to_right() {
    let doc = PdfDocument::from_bytes(page()).expect("opens");
    let text = doc.extract_text(0).expect("text");
    for row in 0..12 {
        let line = row_words(row).join(" ");
        assert!(text.contains(&line), "row {row} must read {line:?} left to right; got:\n{text}");
    }
}
