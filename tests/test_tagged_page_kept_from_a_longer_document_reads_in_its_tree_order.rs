//! A page kept on its own from a longer tagged document reads in the order
//! its own structure elements give, whatever the tree says about the pages
//! that were left out.
//!
//! ISO 32000-1:2008 §14.7.2, Table 323: an element's `/Pg` is the page its
//! content is on. When a page is kept from a longer document, its tree and
//! parent tree (§14.7.4.4) often still describe the other pages, whose page
//! objects are no longer in the page tree. That content is on no page of the
//! document; read as the first page's, its MCIDs claimed the kept page's own
//! sequences and put them in the order of another page.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// The kept page draws three runs top to bottom with MCIDs 0, 1 and 2; its
/// own elements order them 2, 0, 1. Before them the tree holds `missing`
/// pages' elements, MCIDs 0, 1 and 2 each, in content order.
fn page_kept_from_a_longer_document(missing: usize) -> Vec<u8> {
    let key = missing;
    let missing_obj = |i: usize, k: usize| 12 + i * 4 + k;
    let mut doc_kids: Vec<String> = Vec::new();
    let mut nums = String::new();
    for i in 0..missing {
        let owners: Vec<String> = (1..=3)
            .map(|k| format!("{} 0 R", missing_obj(i, k)))
            .collect();
        doc_kids.extend(owners.iter().cloned());
        nums.push_str(&format!("{i} [{}] ", owners.join(" ")));
    }
    doc_kids.extend(["9 0 R", "10 0 R", "11 0 R"].map(String::from));
    nums.push_str(&format!("{key} [10 0 R 11 0 R 9 0 R]"));
    let content = "BT /F1 12 Tf \
         /P << /MCID 0 >> BDC 1 0 0 1 40 250 Tm (Alpha) Tj EMC \
         /P << /MCID 1 >> BDC 1 0 0 1 40 200 Tm (Beta) Tj EMC \
         /P << /MCID 2 >> BDC 1 0 0 1 40 150 Tm (Gamma) Tj EMC ET";
    let mut objects: Vec<String> = vec![
        "<< /Type /Catalog /Pages 2 0 R /MarkInfo << /Marked true >> /StructTreeRoot 5 0 R >>"
            .into(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".into(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 300] /Contents 4 0 R \
             /Resources << /Font << /F1 6 0 R >> >> /StructParents {key} >>"
        ),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        format!(
            "<< /Type /StructTreeRoot /K [7 0 R] /ParentTree 8 0 R /ParentTreeNextKey {} >>",
            key + 1
        ),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".into(),
        format!("<< /Type /StructElem /S /Document /P 5 0 R /K [{}] >>", doc_kids.join(" ")),
        format!("<< /Nums [{nums}] >>"),
        "<< /Type /StructElem /S /P /P 7 0 R /Pg 3 0 R /K 2 >>".into(),
        "<< /Type /StructElem /S /P /P 7 0 R /Pg 3 0 R /K 0 >>".into(),
        "<< /Type /StructElem /S /P /P 7 0 R /Pg 3 0 R /K 1 >>".into(),
    ];
    for i in 0..missing {
        objects.push("<< /Type /Page /MediaBox [0 0 300 300] >>".into());
        for mcid in 0..3 {
            objects.push(format!(
                "<< /Type /StructElem /S /P /P 7 0 R /Pg {} 0 R /K {mcid} >>",
                missing_obj(i, 0)
            ));
        }
    }
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    pdf.extend_from_slice(
        format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1).as_bytes(),
    );
    for at in &offsets {
        pdf.extend_from_slice(format!("{at:010} 00000 n \n").as_bytes());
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

fn assert_tree_order(surface: &str, out: &str) {
    let at = |w: &str| {
        out.find(w)
            .unwrap_or_else(|| panic!("{surface}: {w} missing in {out:?}"))
    };
    assert!(
        at("Gamma") < at("Alpha") && at("Alpha") < at("Beta"),
        "{surface} must follow the page's own tree order: {out:?}"
    );
}

#[test]
fn test_kept_page_reads_in_its_own_tree_order_on_every_surface() {
    let doc = PdfDocument::from_bytes(page_kept_from_a_longer_document(3)).expect("open");
    let options = ConversionOptions::default();
    assert_tree_order("text", &doc.extract_text(0).expect("text"));
    assert_tree_order("markdown", &doc.to_markdown(0, &options).expect("markdown"));
    assert_tree_order("html", &doc.to_html(0, &options).expect("html"));
}

#[test]
fn test_kept_page_without_left_out_pages_reads_in_its_tree_order() {
    let doc = PdfDocument::from_bytes(page_kept_from_a_longer_document(0)).expect("open");
    assert_tree_order("text", &doc.extract_text(0).expect("text"));
}
