//! A word hyphenated on the last body line of one page and finished on the
//! first body line of the next is one word in whole-document output.
//!
//! Each page is assembled and closed on its own, so the wrap that closes
//! within a page stayed open at a page break: `govern-` / `ment` came out
//! broken from every whole-document writer. The running header over the
//! continuation and the page number under the broken line are not body text
//! and do not stand between the halves.

use pdf_oxide::PdfDocument;

/// Three pages, each with the running header `Quarterly Review` and its page
/// number in the footer. Page 1's body ends `govern-`; page 2's begins with
/// `opening`, which is `ment …` or, for the control, a heading.
fn document(opening: &str) -> Vec<u8> {
    let header = |n: usize| {
        format!(
            "BT /F1 9 Tf 72 760 Td (Quarterly Review) Tj ET \
             BT /F1 9 Tf 300 30 Td ({n}) Tj ET "
        )
    };
    let page1 = format!(
        "{}BT /F1 11 Tf 72 700 Td (Every reader of this note knows the old) Tj \
         0 -13 Td (account of how the city was run and the rule of govern-) Tj ET",
        header(1)
    );
    let page2 = format!(
        "{}{opening} BT /F1 11 Tf 72 660 Td (The second part goes on from there.) Tj ET",
        header(2)
    );
    let page3 = format!(
        "{}BT /F1 11 Tf 72 700 Td (A last page closes the review of the matter.) Tj ET",
        header(3)
    );
    let mut objects = vec![
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R 4 0 R 5 0 R] /Count 3 >>".to_string(),
    ];
    for content in 6..=8 {
        objects.push(format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {content} 0 R \
             /Resources << /Font << /F1 9 0 R >> >> >>"
        ));
    }
    for page in [&page1, &page2, &page3] {
        objects.push(format!("<< /Length {} >>\nstream\n{page}\nendstream", page.len()));
    }
    objects.push("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string());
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

fn flat(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn surfaces(opening: &str) -> Vec<(&'static str, String)> {
    let doc = PdfDocument::from_bytes(document(opening)).unwrap();
    let opts = Default::default();
    vec![
        ("text", flat(&doc.extract_all_text().unwrap())),
        ("plain", flat(&doc.to_plain_text_all(&opts).unwrap())),
        ("markdown", flat(&doc.to_markdown_all(&opts).unwrap())),
        ("html", flat(&doc.to_html_all(&opts).unwrap())),
    ]
}

const CONTINUATION: &str =
    "BT /F1 11 Tf 72 700 Td (ment held for as long as anyone could recall.) Tj ET";

#[test]
fn test_a_word_broken_at_a_page_break_is_one_word_on_every_surface() {
    for (surface, out) in surfaces(CONTINUATION) {
        assert!(out.contains("rule of government"), "{surface}: {out}");
        assert!(!out.contains("govern-"), "{surface}: {out}");
        assert!(out.contains("held for as long"), "{surface}: {out}");
    }
}

#[test]
fn test_the_running_lines_stay_on_their_own_pages() {
    for (surface, out) in surfaces(CONTINUATION) {
        assert_eq!(out.matches("Quarterly Review").count(), 3, "{surface}: {out}");
    }
}

#[test]
fn test_a_page_opening_on_a_heading_keeps_the_hyphen() {
    let heading = "BT /F1 18 Tf 72 700 Td (Methods) Tj ET";
    for (surface, out) in surfaces(heading) {
        assert!(out.contains("govern-"), "{surface}: {out}");
        assert!(out.contains("Methods"), "{surface}: {out}");
        assert!(!out.contains("governMethods"), "{surface}: {out}");
    }
}
