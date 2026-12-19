//! A scanned contents page whose leaders were left mostly undrawn: each
//! entry's title, one small dot far along the line, and the page number at
//! the right text edge, set larger than the body text under them. The
//! entries are lines of the contents, not headings. Invented text.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

const ENTRIES: [(&str, &str, &str); 4] = [
    ("2.8.5", "Mooring for the upper locks", "105"),
    ("2.9", "Summary of the gates .", "105"),
    ("3.1", "The keeper and his signals", "109"),
    ("3.2", "Sluices at the old mill", "115"),
];

fn page() -> Vec<u8> {
    let mut c = String::new();
    let mut y = 700.0f32;
    for (n, t, p) in ENTRIES {
        c.push_str(&format!("BT /F1 11.8 Tf 1 0 0 1 132 {y:.1} Tm ({n} {t}) Tj ET\n"));
        c.push_str(&format!("BT /F1 2.9 Tf 1 0 0 1 436.5 {:.1} Tm (.) Tj ET\n", y + 1.9));
        c.push_str(&format!("BT /F1 11.8 Tf 1 0 0 1 443.2 {:.1} Tm ({p}) Tj ET\n", y + 1.9));
        y -= 12.3;
    }
    for k in 0..8 {
        c.push_str(&format!(
            "BT /F1 10.2 Tf 1 0 0 1 117.5 {:.1} Tm (the keeper walks along the lock at dusk and the river bends past) Tj ET\n",
            600.0 - 12.0 * k as f32
        ));
    }
    let objs = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
         /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{c}\nendstream", c.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Times-Roman /Encoding /WinAnsiEncoding >>"
            .to_string(),
    ];
    let mut buf: Vec<u8> = b"%PDF-1.7\n".to_vec();
    let mut off = Vec::new();
    for (i, body) in objs.iter().enumerate() {
        off.push(buf.len());
        buf.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = buf.len();
    buf.extend_from_slice(format!("xref\n0 {}\n0000000000 65535 f \n", objs.len() + 1).as_bytes());
    for o in off {
        buf.extend_from_slice(format!("{o:010} 00000 n \n").as_bytes());
    }
    buf.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            objs.len() + 1
        )
        .as_bytes(),
    );
    buf
}

#[test]
fn test_contents_entries_with_sparse_leaders_are_no_headings() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let md = doc
        .to_markdown(0, &ConversionOptions::default())
        .expect("md");
    for (_, t, _) in ENTRIES {
        let line = md
            .lines()
            .find(|l| l.contains(t.trim_end_matches(" .")))
            .unwrap_or("");
        assert!(!line.trim_start().starts_with('#'), "an entry is no heading: {line:?}\n{md}");
    }
}
