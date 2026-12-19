//! A cell whose word opens on a kerned pair keeps the whole word.
//!
//! A price list draws `Tomatos` as `[(T) 110 (omatos)] TJ`: the kerning
//! pulls the `o` under the `T`'s overhang. The kerned gap was read as a
//! cell boundary on the Markdown path: the cell held `T`, and the rest of
//! the word was written after the table.
//! Two pages: the price list with rules around its cells, and without.
//! Expected: `Tomatos` and `Tofu` whole in their cells, once each, in
//! Markdown and HTML.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

fn price_list(ruled: bool) -> Vec<u8> {
    let rows = [
        ["60001", "[(T) 110 (omatos)] TJ", "kg", "5,30", "7,99"],
        ["60002", "(Carrots) Tj", "kg", "3,30", "4,99"],
        ["60003", "(Onions) Tj", "kg", "2,10", "3,49"],
        ["60004", "(Garlic) Tj", "kg", "9,90", "12,99"],
        ["60005", "[(T) 110 (ofu)] TJ", "kg", "3,49", "5,49"],
        ["60006", "(Lentils) Tj", "kg", "2,80", "4,29"],
    ];
    let xs = [72, 146, 260, 320, 400];
    let top = 560;
    let mut c = String::from("0.5 w\n");
    for (k, row) in rows.iter().enumerate() {
        let y = top - 16 * k as i32;
        for (i, (x, t)) in xs.iter().zip(row).enumerate() {
            let show = if i == 1 {
                t.to_string()
            } else {
                format!("({t}) Tj")
            };
            c.push_str(&format!("BT /F1 10 Tf {x} {y} Td {show} ET\n"));
        }
        if ruled {
            c.push_str(&format!("68 {} m 470 {} l S\n", y - 4, y - 4));
        }
    }
    if ruled {
        let bottom = top - 16 * rows.len() as i32 + 12;
        c.push_str(&format!("68 {} m 470 {} l S\n", top + 12, top + 12));
        for x in [68, 142, 256, 316, 396, 470] {
            c.push_str(&format!("{x} {bottom} m {x} {} l S\n", top + 12));
        }
    }
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{c}endstream", c.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_string(),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    pdf.extend_from_slice(b"xref\n0 6\n0000000000 65535 f \n");
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

#[test]
fn test_a_kerned_first_letter_stays_in_its_cell() {
    for ruled in [true, false] {
        let doc = PdfDocument::from_bytes(price_list(ruled)).expect("open");
        let opts = ConversionOptions::default();
        let md = doc.to_markdown(0, &opts).expect("markdown");
        for (id, word) in [("60001", "Tomatos"), ("60005", "Tofu")] {
            let row = md.lines().find(|l| l.contains(id)).unwrap_or_default();
            assert!(row.contains(&format!("| {word} |")), "ruled {ruled}: {md}");
        }
        let html = doc.to_html(0, &opts).expect("html");
        for out in [&md, &html] {
            for frag in ["Tomatos", "Tofu", "omatos", "ofu"] {
                assert_eq!(out.matches(frag).count(), 1, "ruled {ruled}: `{frag}`: {out}");
            }
        }
    }
}
