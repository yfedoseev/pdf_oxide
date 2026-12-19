//! A link to a named destination is resolved without scanning the document's
//! whole name tree again.
//!
//! Each link of a page read to HTML resolves its named destination (§12.3.2.3)
//! through the catalog's `/Names` → `/Dests` name tree (§7.9.6). The lookup
//! walked the tree and copied and scanned its whole leaf for every link, so a
//! page of K links into a tree of D names cost K × D. A tree eight times larger
//! under the same links then cost about eight times as much.
//!
//! The work is counted, not timed: the name-tree entries read. Read once per
//! document, a tree of D names costs D entries and each link one lookup;
//! scanned per link, it cost about K × D / 2 for K links.

#![cfg(feature = "test-support")]

mod common;

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

const LINKS: usize = 100;

/// Two pages: the first draws `LINKS` lines, a linked word and then plain
/// words, each link to a named destination; the second is the destinations'
/// target. The name tree is one leaf of `names` keys, `d00000` upward, all to
/// page 2. The plain words keep each link apart from the next, which goes to
/// the same page.
fn linked_page(names: usize) -> Vec<u8> {
    let mut content = String::new();
    let mut annots = String::new();
    let mut bodies: Vec<String> = Vec::new();
    // 1 catalog, 2 pages, 3 page one, 4 page two, 5 content, 6 font, 7.. links
    for i in 0..LINKS {
        let y = 770.0 - 7.5 * i as f64;
        content.push_str(&format!("BT /F1 6 Tf 72 {y} Td (word{i} and plain words) Tj ET\n"));
        let key = (i * names / LINKS).min(names - 1);
        bodies.push(format!(
            "<< /Type /Annot /Subtype /Link /Rect [71 {} 92 {}] /Border [0 0 0] /Dest (d{key:05}) >>",
            y - 1.0,
            y + 5.0
        ));
        annots.push_str(&format!("{} 0 R ", 7 + i));
    }
    let leaf: String = (0..names)
        .map(|k| format!("(d{k:05}) [4 0 R /Fit] "))
        .collect();
    let mut objects = vec![
        format!("<< /Type /Catalog /Pages 2 0 R /Names << /Dests << /Names [{leaf}] >> >> >>"),
        "<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 >>".to_string(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 6 0 R >> >> \
             /Contents 5 0 R /Annots [{annots}] >>"
        ),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] >>".to_string(),
        format!("<< /Length {} >>\nstream\n{content}endstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
    ];
    objects.extend(bodies);
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend(format!("{} 0 obj\n{body}\nendobj\n", i + 1).bytes());
    }
    let xref = out.len();
    let n = objects.len() + 1;
    out.extend(format!("xref\n0 {n}\n0000000000 65535 f \n").bytes());
    for o in offsets {
        out.extend(format!("{o:010} 00000 n \n").bytes());
    }
    out.extend(format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").bytes());
    out
}

/// The CPU time of reading page 1 to HTML, which resolves every link.
fn cost(names: usize) -> usize {
    let doc = PdfDocument::from_bytes(linked_page(names)).expect("open");
    pdf_oxide::work::reset();
    let html = doc.to_html(0, &ConversionOptions::default()).expect("html");
    let spent = pdf_oxide::work::count(pdf_oxide::work::Work::NameTreeEntries);
    assert_eq!(
        html.matches("#page-2").count(),
        LINKS,
        "every link reaches its destination's page: {html}"
    );
    spent
}

#[test]
fn test_a_name_tree_is_read_once_for_all_its_links() {
    for names in [500, 4_000] {
        let entries = cost(names);
        // Each link is asked in up to three encodings.
        assert!(
            entries <= names + 3 * LINKS + 8,
            "{LINKS} links into {names} names read {entries} name-tree entries"
        );
    }
}
