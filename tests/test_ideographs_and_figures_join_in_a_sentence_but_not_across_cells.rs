//! A sentence of ideographs with figures set in it, each word drawn as its
//! own run with a space after it (as a recognised-text layer writes it),
//! reads in text with no space between an ideograph and a figure, while the
//! cells of a ruled table — one of ideographs, the next opening with a
//! figure — stay apart, and so do a label and its value set two em apart.

use pdf_oxide::document::PdfDocument;

/// Bytes `A`..`J` map to ten ideographs through the font's ToUnicode map.
const TO_UNICODE: &str = "/CIDInit /ProcSet findresource begin\n12 dict begin begincmap\n\
/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def\n\
/CMapName /Synthetic-UCS def\n/CMapType 2 def\n\
1 begincodespacerange <00> <FF> endcodespacerange\n\
10 beginbfchar\n\
<41> <5E74> <42> <4EFD> <43> <6536> <44> <5165> <45> <652F> <46> <51FA> <47> <5229> <48> <6DA6> <49> <5730> <4A> <533A>\n\
endbfchar\nendcmap CMapName currentdict /CMap defineresource pop end end";

const IDEOGRAPHS: [char; 10] = ['年', '份', '收', '入', '支', '出', '利', '润', '地', '区'];

fn unicode(s: &str) -> String {
    s.chars()
        .map(|c| IDEOGRAPHS[(c as u8 - b'A') as usize])
        .collect()
}

/// One line of prose, word by word: ideograph runs and figure runs, each run
/// ending in a space, the next run set on less than an em after it.
const WORDS: [(&str, bool); 5] = [
    ("ABCDE", true),
    ("2015", false),
    ("AB", true),
    ("11", false),
    ("CD", true),
];

/// The rows of a ruled table of three columns; the second row's first cell is
/// ideographs and its second cell a figure.
const ROWS: [[(&str, bool); 3]; 2] = [
    [("ABC", true), ("DEF", true), ("GHI", true)],
    [("GHIJ", true), ("1133.60", false), ("JA", true)],
];

/// A label of ideographs and its figure set two em apart on one line, with
/// no rules: a column gap, not a space in a sentence.
const LABEL_AND_VALUE: (&str, &str) = ("HIJ", "4649.24");

fn page() -> Vec<u8> {
    let mut c = String::new();
    c.push_str(&format!(
        "BT /F3 10.5 Tf 72 650 Td ({}) Tj ET\nBT /F1 10.5 Tf 120 650 Td ({}) Tj ET\n",
        LABEL_AND_VALUE.0, LABEL_AND_VALUE.1
    ));
    let mut x = 72.0f32;
    for (w, ideographs) in WORDS {
        let font = if ideographs { "F3" } else { "F1" };
        c.push_str(&format!("BT /{font} 10.5 Tf {x} 700 Td ({w} ) Tj ET\n"));
        x += w.len() as f32 * 7.0 + 5.0;
    }
    c.push_str("0.5 w\n");
    for y in [550, 570, 590] {
        c.push_str(&format!("100 {y} m 460 {y} l S\n"));
    }
    for x in [100, 220, 340, 460] {
        c.push_str(&format!("{x} 550 m {x} 590 l S\n"));
    }
    for (row, y) in ROWS.iter().zip([576, 556]) {
        for ((w, ideographs), x) in row.iter().zip([110, 230, 350]) {
            let font = if *ideographs { "F3" } else { "F1" };
            c.push_str(&format!("BT /{font} 10.5 Tf {x} {y} Td ({w}) Tj ET\n"));
        }
    }
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R /F3 6 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{c}endstream", c.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_string(),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding \
         /ToUnicode 7 0 R >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{TO_UNICODE}\nendstream", TO_UNICODE.len()),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    pdf.extend_from_slice(
        format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1).as_bytes(),
    );
    for off in &offsets {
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

#[test]
fn test_a_sentence_of_ideographs_and_figures_reads_with_no_space_between_them() {
    let text = PdfDocument::from_bytes(page())
        .expect("open")
        .extract_text(0)
        .expect("text");
    let sentence: String = WORDS
        .iter()
        .map(|(w, ideographs)| {
            if *ideographs {
                unicode(w)
            } else {
                w.to_string()
            }
        })
        .collect();
    assert!(
        text.lines().any(|l| l.trim() == sentence),
        "the sentence reads {sentence:?}: {text}"
    );
}

#[test]
fn test_a_ruled_cell_of_ideographs_stays_apart_from_the_figure_cell_after_it() {
    let text = PdfDocument::from_bytes(page())
        .expect("open")
        .extract_text(0)
        .expect("text");
    let tokens: Vec<&str> = text.split_whitespace().collect();
    let cell = unicode(ROWS[1][0].0);
    assert!(tokens.contains(&cell.as_str()), "{cell} is a cell of its own: {text}");
    assert!(tokens.contains(&ROWS[1][1].0), "{} is a cell of its own: {text}", ROWS[1][1].0);
}

#[test]
fn test_a_label_of_ideographs_and_its_value_two_em_apart_stay_two_words() {
    let text = PdfDocument::from_bytes(page())
        .expect("open")
        .extract_text(0)
        .expect("text");
    let tokens: Vec<&str> = text.split_whitespace().collect();
    let label = unicode(LABEL_AND_VALUE.0);
    assert!(tokens.contains(&label.as_str()), "{label} is a word of its own: {text}");
    assert!(
        tokens.contains(&LABEL_AND_VALUE.1),
        "{} is a word of its own: {text}",
        LABEL_AND_VALUE.1
    );
}
