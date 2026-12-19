//! A redacted page loses its thumbnail.
//!
//! A page's `/Thumb` (ISO 32000-1:2008 §12.3.4) is a raster of the page — the
//! redacted area included. The destructive redaction rewrote the page's
//! content and dropped its annotations, and kept every other page entry, so
//! the thumbnail survived: a picture of what the redaction removed, beside the
//! redacted page. The thumbnail now goes with the redaction, whatever the scrub
//! options say, and its stream is never written.

use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::object::{Object, ObjectRef};
use pdf_oxide::RedactionOptions;

const THUMB_MARKER: &str = "THUMBNAIL-OF-THE-SECRET";

fn fixture() -> Vec<u8> {
    let content = "BT /F1 12 Tf 72 720 Td (SECRET) Tj ET";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Thumb 5 0 R \
         /Resources << /Font << /F1 << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        // A 1-bit "thumbnail" whose samples carry the marker bytes.
        format!(
            "<< /Width {w} /Height 8 /ColorSpace /DeviceGray /BitsPerComponent 8 /Length {len} >>\n\
             stream\n{THUMB_MARKER}\nendstream",
            w = THUMB_MARKER.len() / 8 + 1,
            len = THUMB_MARKER.len()
        ),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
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
fn test_the_thumbnail_of_a_redacted_page_is_not_written() {
    let mut editor = DocumentEditor::from_bytes(fixture()).expect("fixture opens");
    editor
        .add_redaction(0, [60.0, 700.0, 200.0, 740.0], None)
        .expect("region");
    let mut opts = RedactionOptions::default();
    opts.scrub_metadata = false;
    opts.remove_javascript = false;
    opts.remove_embedded_files = false;
    editor
        .apply_redactions_destructive(opts)
        .expect("redaction");
    let saved = editor.save_to_bytes().expect("save");

    let doc = pdf_oxide::PdfDocument::from_bytes(saved).expect("saved file reopens");
    let page = doc.get_page(0).expect("page");
    assert!(
        page.as_dict().is_some_and(|d| !d.contains_key("Thumb")),
        "the redacted page still names a thumbnail"
    );
    for id in doc.all_object_ids() {
        let Ok(obj) = doc.load_object(ObjectRef::new(id, 0)) else {
            continue;
        };
        if let Object::Stream { .. } = obj {
            let data = obj.decode_stream_data().unwrap_or_default();
            assert!(
                !data
                    .windows(THUMB_MARKER.len())
                    .any(|w| w == THUMB_MARKER.as_bytes()),
                "the thumbnail stream was written (object {id})"
            );
        }
    }
}
