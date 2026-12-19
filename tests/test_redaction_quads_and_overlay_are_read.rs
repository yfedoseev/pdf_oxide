//! A redaction annotation's quadrilaterals and overlay entries are read.
//!
//! ISO 32000-1 Table 192: a Redact annotation's `/QuadPoints`, when
//! present, denote the regions to remove, and `/RO`, `/OverlayText`,
//! `/Repeat`, `/DA` and `/Q` describe what is drawn over them. QuadPoints
//! were parsed only for text markup and links, so a two-quad redaction
//! collapsed to its `/Rect`, removing the content between the quads too,
//! and the overlay entries had no read API.

use pdf_oxide::annotations::SubtypeEntries;
use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::PdfDocument;

fn pdf() -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 300] /Annots [4 0 R] >>",
        // Two quads on separate lines; /Rect spans both and the line between.
        "<< /Type /Annot /Subtype /Redact /Rect [10 10 200 200] \
         /QuadPoints [10 200 200 200 10 180 200 180 10 30 200 30 10 10 200 10] \
         /OverlayText (REDACTED) /Repeat true /DA (/Helv 8 Tf 1 g) /Q 1 >>",
    ];
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = out.len();
    let n = objects.len() + 1;
    out.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    out
}

#[test]
fn test_redaction_quads_and_overlay_entries_are_read() {
    let doc = PdfDocument::from_bytes(pdf()).unwrap();
    let annots = doc.get_annotations(0).unwrap();
    let quads = annots[0]
        .quad_points
        .as_ref()
        .expect("the /QuadPoints were not read");
    assert_eq!(quads.len(), 2);
    assert_eq!(
        annots[0].subtype_entries,
        Some(SubtypeEntries::Redact {
            overlay: None,
            overlay_text: Some("REDACTED".to_string()),
            repeat: true,
            default_appearance: Some("/Helv 8 Tf 1 g".to_string()),
            quadding: 1,
        })
    );
}

#[test]
fn test_each_quad_is_its_own_redaction_region() {
    let dir = std::env::temp_dir().join(format!("redact_quads_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("in.pdf");
    std::fs::write(&path, pdf()).unwrap();
    let mut editor = DocumentEditor::open(&path).unwrap();
    // One region per quad, not the single /Rect spanning both.
    assert_eq!(editor.redaction_count(0).unwrap(), 2);
    let _ = std::fs::remove_dir_all(&dir);
}
