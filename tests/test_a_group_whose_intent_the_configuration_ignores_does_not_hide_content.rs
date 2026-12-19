//! An optional-content group whose intent the configuration does not use has
//! no effect on visibility, so its content is extracted.
//!
//! ISO 32000-1:2008 §8.11.2.3: "If one or more of a group's intents is
//! contained in the current configuration's set of intents, the group shall
//! be used in determining visibility. If there is no match, the group shall
//! have no effect on visibility." Table 101 gives a configuration's `/Intent`
//! the default `/View`, required for the document's default configuration.
//!
//! A layer made for authoring (`/Intent /Design`) is therefore ignored when
//! the document is viewed, even under a `/BaseState /OFF` that would turn it
//! off if it counted. Treating every group as governed by the configuration's
//! state dropped such text from every surface, where the page shows it.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    let content = "/OC /V1 BDC BT /F1 12 Tf 72 700 Td (shown text) Tj ET EMC\n\
                   /OC /D1 BDC BT /F1 12 Tf 72 680 Td (design layer text) Tj ET EMC\n\
                   /OC /V2 BDC BT /F1 12 Tf 72 660 Td (hidden text) Tj ET EMC\n";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R /OCProperties << /OCGs [6 0 R 7 0 R 8 0 R] \
         /D << /BaseState /OFF /ON [6 0 R] >> >> >>"
            .to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> \
         /Properties << /V1 6 0 R /D1 7 0 R /V2 8 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}endstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_string(),
        "<< /Type /OCG /Name (Viewed) /Intent /View >>".to_string(),
        "<< /Type /OCG /Name (Designed) /Intent /Design >>".to_string(),
        "<< /Type /OCG /Name (Off view) >>".to_string(),
    ];
    let mut pdf = b"%PDF-1.5\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    pdf.extend_from_slice(
        format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1).as_bytes(),
    );
    for off in offsets {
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
fn test_a_group_whose_intent_the_configuration_ignores_does_not_hide_content() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let opts = ConversionOptions::default();
    for (surface, out) in [
        ("text", doc.extract_text(0).expect("text")),
        ("markdown", doc.to_markdown(0, &opts).expect("markdown")),
        ("html", doc.to_html(0, &opts).expect("html")),
    ] {
        assert!(out.contains("shown text"), "{surface}: {out}");
        assert!(
            out.contains("design layer text"),
            "{surface}: a /Design group was taken as governed by the /View configuration: {out}"
        );
        assert!(
            !out.contains("hidden text"),
            "{surface}: a /View group the configuration turns off was shown: {out}"
        );
    }
}
