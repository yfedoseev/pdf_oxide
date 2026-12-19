//! A heading's length is counted in characters, so the same heading is a
//! heading in every script and on every surface.
//!
//! A heading must be short. Counted in UTF-8 bytes, a Chinese heading of 50
//! characters (150 bytes) or a Russian one of 70 (about 130) was too long
//! for HTML's 120-byte bound while a Latin heading of the same length
//! passed, and Markdown, which counts characters, disagreed with HTML on
//! the same page. The page has both headings set large over a Latin body
//! paragraph. Expected: Markdown and HTML both make each a heading.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// Bytes `A`..`J` map to ten ideographs, `a`..`j` to ten capital Cyrillic letters.
const TO_UNICODE: &str = "/CIDInit /ProcSet findresource begin\n12 dict begin begincmap\n\
/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def\n\
/CMapName /Synthetic-UCS def\n/CMapType 2 def\n\
1 begincodespacerange <00> <FF> endcodespacerange\n\
21 beginbfchar\n\
<41> <4E2D> <42> <6587> <43> <5B57> <44> <7B26> <45> <8BBE> <46> <8BA1> <47> <6807> <48> <9898> <49> <5185> <4A> <5BB9>\n\
<61> <0410> <62> <0411> <63> <0412> <64> <0413> <65> <0414> <66> <0415> <67> <0416> <68> <0417> <69> <0418> <6A> <041A>\n\
<20> <0020>\nendbfchar\n\
endcmap CMapName currentdict /CMap defineresource pop end end";

fn page() -> Vec<u8> {
    // 50 ideographs; ten Cyrillic words of six letters, 69 characters.
    let cjk = "ABCDEFGHIJ".repeat(5);
    let cyrillic = ["abcdef", "ghijab", "cdefgh"]
        .iter()
        .cycle()
        .take(10)
        .cloned()
        .collect::<Vec<_>>()
        .join(" ");
    let body = "This is the body of the page, set in an ordinary size so that the two \
                large lines above it stand out as headings over it.";
    let content = format!(
        "BT /F2 22 Tf 72 720 Td ({cjk}) Tj ET\n\
         BT /F1 10 Tf 72 690 Td ({body}) Tj ET\n\
         BT /F1 10 Tf 72 676 Td ({body}) Tj ET\n\
         BT /F2 22 Tf 72 640 Td ({cyrillic}) Tj ET\n\
         BT /F1 10 Tf 72 610 Td ({body}) Tj ET\n\
         BT /F1 10 Tf 72 596 Td ({body}) Tj ET\n"
    );
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 1400 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}endstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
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
    pdf.extend_from_slice(b"xref\n0 8\n0000000000 65535 f \n");
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size 8 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

#[test]
fn test_long_headings_in_any_script_are_headings_on_every_surface() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let opts = ConversionOptions::default();
    let md = doc.to_markdown(0, &opts).expect("markdown");
    let html = doc.to_html(0, &opts).expect("html");
    let cjk_start = "\u{4E2D}\u{6587}\u{5B57}";
    let cyr_start = "\u{0410}\u{0411}\u{0412}";
    for start in [cjk_start, cyr_start] {
        let in_md = md.lines().any(|l| l.starts_with('#') && l.contains(start));
        let in_html = html.split("<h").skip(1).any(|h| {
            h.starts_with(|c: char| c.is_ascii_digit())
                && h.split("</h").next().is_some_and(|t| t.contains(start))
        });
        assert!(in_md, "markdown: {start:?} is no heading: {md}");
        assert!(in_html, "html: {start:?} is no heading: {html}");
    }
}
