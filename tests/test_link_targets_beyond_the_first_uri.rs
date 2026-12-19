//! A link's URI along its `/Next` chain, and a widget's action, are read.
//!
//! ISO 32000-1 §12.6.2, Table 193: an action's `/Next` actions are
//! performed after it, so a GoTo followed by a URI action leads to that
//! URI too; Table 188 gives a widget the same `/A` entry a link has. The
//! link's text lost the URI when the first action was not one, and a
//! widget's `/A` was not read at all.

use pdf_oxide::annotations::LinkAction;
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

fn pdf(annot: &str) -> Vec<u8> {
    let content = "BT /F1 12 Tf 102 705 Td (Chapter) Tj ET";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 800] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> /Annots [6 0 R] >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
        annot.to_string(),
    ];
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

#[test]
fn test_a_uri_after_a_goto_links_the_text() {
    let doc =
        PdfDocument::from_bytes(pdf("<< /Type /Annot /Subtype /Link /Rect [100 700 180 720] \
         /A << /S /GoTo /D [3 0 R /Fit] /Next << /S /URI /URI (https://example.com/) >> >> >>"))
        .unwrap();
    let md = doc.to_markdown(0, &ConversionOptions::default()).unwrap();
    assert!(md.contains("[Chapter](https://example.com/)"), "{md}");
}

#[test]
fn test_a_widgets_action_is_read() {
    let doc = PdfDocument::from_bytes(pdf(
        "<< /Type /Annot /Subtype /Widget /FT /Btn /Ff 65536 /T (go) \
         /Rect [100 700 180 720] /A << /S /URI /URI (https://example.com/) >> >>",
    ))
    .unwrap();
    let annots = doc.get_annotations(0).unwrap();
    assert!(
        matches!(&annots[0].action, Some(LinkAction::Uri(u)) if u == "https://example.com/"),
        "{:?}",
        annots[0].action
    );
}
