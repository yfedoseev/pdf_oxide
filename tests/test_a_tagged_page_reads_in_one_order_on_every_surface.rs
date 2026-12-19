//! A tagged page is read in one order on every surface: the order of its
//! structure tree (ISO 32000-1:2008 §14.8.2.3.1), which is the page's logical
//! reading order. Plain text, Markdown, HTML, the plain-text converter and
//! the word list follow it alike, also where the tree steps back and forth
//! across the page's columns line by line.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// A tagged two-column page, `rows` lines per column, whose structure tree
/// takes one line from the left column, then one from the right, and so on.
fn two_columns_read_across_by_the_tree(rows: usize) -> Vec<u8> {
    let mut content = String::new();
    let mut kids = Vec::new();
    let mut mcid = 0;
    for r in 0..rows {
        let y = 720 - 18 * r as i32;
        for (col, x) in [(0, 72), (1, 330)] {
            let word = if col == 0 { "Left" } else { "Right" };
            content.push_str(&format!(
                "/P <</MCID {mcid}>> BDC BT /F1 11 Tf {x} {y} Td ({word}{r} column text here) Tj ET EMC\n"
            ));
            kids.push(mcid);
            mcid += 1;
        }
    }
    // One /P element per marked-content run, in the interleaved order.
    let first_elem = 8;
    let elems: Vec<String> = kids
        .iter()
        .map(|m| format!("<< /Type /StructElem /S /P /P 7 0 R /Pg 3 0 R /K [{m}] >>"))
        .collect();
    let refs: Vec<String> = (0..elems.len())
        .map(|i| format!("{} 0 R", first_elem + i))
        .collect();

    let mut objects: Vec<String> = vec![
        "<< /Type /Catalog /Pages 2 0 R /MarkInfo << /Marked true >> /StructTreeRoot 7 0 R >>"
            .into(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".into(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> /StructParents 0 >>"
            .into(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>".into(),
        "<< >>".into(),
        format!("<< /Type /StructTreeRoot /K [{}] >>", refs.join(" ")),
    ];
    objects.extend(elems);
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

/// The `LeftN`/`RightN` labels of `text`, in the order they appear.
fn labels(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|w| w.starts_with("Left") || w.starts_with("Right"))
        .map(str::to_string)
        .collect()
}

#[test]
fn test_a_tagged_page_whose_tree_steps_across_its_columns_reads_in_tree_order_everywhere() {
    let doc = PdfDocument::from_bytes(two_columns_read_across_by_the_tree(8)).expect("open");
    let opts = ConversionOptions::default();
    let words: Vec<String> = doc
        .extract_words(0)
        .expect("words")
        .into_iter()
        .map(|w| w.text)
        .collect();
    let surfaces = [
        ("extract_text", labels(&doc.extract_text(0).expect("text"))),
        ("to_plain_text", labels(&doc.to_plain_text(0, &opts).expect("plain"))),
        ("to_markdown", labels(&doc.to_markdown(0, &opts).expect("markdown"))),
        ("to_html", labels(&doc.to_html(0, &opts).expect("html"))),
        ("extract_words", labels(&words.join(" "))),
    ];
    let (_, reference) = &surfaces[0];
    assert_eq!(reference.len(), 16, "every line is read: {reference:?}");
    let tree_order: Vec<String> = (0..8)
        .flat_map(|r| [format!("Left{r}"), format!("Right{r}")])
        .collect();
    assert_eq!(reference, &tree_order, "extract_text follows the structure tree");
    let differing: Vec<String> = surfaces
        .iter()
        .filter(|(_, order)| order != reference)
        .map(|(name, order)| format!("{name}: {order:?}"))
        .collect();
    assert!(
        differing.is_empty(),
        "every surface reads the page as extract_text does ({reference:?}); these differ: {differing:#?}"
    );
}
