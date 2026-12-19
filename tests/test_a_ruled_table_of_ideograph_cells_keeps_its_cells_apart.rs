//! A ruled table of three columns whose one body row holds a list of lines
//! of ideographs in each cell keeps its cells apart in text: no line of the
//! output runs one cell's text into the next cell's without a space — a
//! cell of ideographs before a cell that opens with a figure included — and in Markdown the
//! paragraph set under the table, below its rules, is no row of it.

use pdf_oxide::converters::ConversionOptions;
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

/// Each column: its x, then its lines as (item number, ideograph bytes).
fn columns() -> Vec<(f32, Vec<(Option<&'static str>, &'static str)>)> {
    vec![
        (
            105.0,
            vec![
                (Some("1."), "ABCDEFG"),
                (None, "HIJABC"),
                (Some("2."), "CDEFGH"),
                (None, "IJABCD"),
                (Some("3."), "EFGHIJABCDE"),
                (None, "FGHIJA"),
                (None, "BCDEFGHIJ"),
                (None, "ACEGIBDFHJ"),
            ],
        ),
        (
            250.0,
            vec![
                (Some("1."), "DEFG"),
                (None, "HIJA"),
                (None, "BCDEFGHIJA"),
                (None, "BC"),
                (Some("2."), "DE"),
                (None, "FGHIJ"),
                (None, "ABCDEFGHIJ"),
                (None, "CDEFGH"),
            ],
        ),
        (
            385.0,
            vec![
                (Some("1."), "GHIJABCDE"),
                (None, "FGHIJ"),
                (Some("2."), "ABCDEFGH"),
                (None, "IJABCDEFG"),
                (None, "HIJABCDEF"),
                (None, "GHI"),
            ],
        ),
    ]
}

const BELOW: [&str; 2] = ["BDFHJACEGI", "JIHGFEDCBA"];

fn page() -> Vec<u8> {
    let mut c = String::from("0.5 w\n100 770 m 520 770 l S\n100 748 m 520 748 l S\n");
    for x in [100, 245, 380, 520] {
        c.push_str(&format!("{x} 640 m {x} 770 l S\n"));
    }
    for (x, head) in [(110, "ABCDE"), (255, "FGHIJ"), (390, "CDEFGHI")] {
        c.push_str(&format!("BT /F3 10.5 Tf {x} 756 Td ({head}) Tj ET\n"));
    }
    for (x, lines) in columns() {
        for (k, (number, text)) in lines.iter().enumerate() {
            let y = 735.0 - 13.0 * k as f32;
            if let Some(n) = number {
                c.push_str(&format!("BT /F1 10.5 Tf {x} {y} Td ({n}) Tj ET\n"));
            }
            c.push_str(&format!("BT /F3 10.5 Tf {} {y} Td ({text}) Tj ET\n", x + 16.0));
        }
    }
    for (k, text) in BELOW.iter().enumerate() {
        c.push_str(&format!("BT /F3 10.5 Tf 72 {} Td ({text}) Tj ET\n", 610 - 14 * k));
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
fn test_text_never_runs_one_ideograph_cell_into_the_next() {
    let text = PdfDocument::from_bytes(page())
        .expect("open")
        .extract_text(0)
        .expect("text");
    // Each cell's line opens with its item number or its ideographs; the
    // cell before it on the row ends in ideographs. Run together, an
    // ideograph meets the next cell's figure with no space between.
    for token in text.split_whitespace() {
        let chars: Vec<char> = token.chars().collect();
        assert!(
            !chars
                .windows(2)
                .any(|w| IDEOGRAPHS.contains(&w[0]) && w[1].is_ascii_digit()),
            "a cell's text runs into the next cell's: {token:?}\n{text}"
        );
    }
    let tokens: Vec<&str> = text.split_whitespace().collect();
    for (_, lines) in columns() {
        for (_, t) in lines {
            let u = unicode(t);
            assert!(tokens.contains(&u.as_str()), "{u} is a word of its own: {text}");
        }
    }
}

#[test]
fn test_the_paragraph_under_a_ruled_table_of_ideographs_is_no_row_of_it() {
    let md = PdfDocument::from_bytes(page())
        .expect("open")
        .to_markdown(0, &ConversionOptions::default())
        .expect("markdown");
    for below in BELOW {
        let u = unicode(below);
        assert!(md.contains(&u), "{u} is kept: {md}");
        assert!(
            !md.lines().any(|l| l.starts_with('|') && l.contains(&u)),
            "{u} is under the table: {md}"
        );
    }
    assert!(md.lines().any(|l| l.starts_with('|')), "the table is kept: {md}");
}
