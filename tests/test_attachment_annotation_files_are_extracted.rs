//! Embedded files are found wherever ISO 32000-1 puts them.
//!
//! §12.5.6.15: a file attachment annotation's `/FS` is a file specification
//! that need not also be listed in the `/EmbeddedFiles` name tree. Table 44:
//! a file specification's `/EF` may hold its stream under `/F`, `/UF`, or
//! the platform keys `/DOS`, `/Mac` and `/Unix`. Extraction walked only the
//! name tree and only `/EF /F` or `/UF`, so an annotation's attachment, and
//! one stored under `/DOS`, were not returned.

use pdf_oxide::PdfDocument;

fn stream(body: &str) -> String {
    format!("<< /Type /EmbeddedFile /Length {} >>\nstream\n{body}\nendstream", body.len())
}

fn document() -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R /Names << /EmbeddedFiles << /Names [(a.txt) 6 0 R] >> >> >>"
            .to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Annots [4 0 R 5 0 R] >>"
            .to_string(),
        // An attachment only this annotation names, stored under /DOS.
        "<< /Type /Annot /Subtype /FileAttachment /Rect [72 700 90 720] /FS 8 0 R >>".to_string(),
        // An annotation naming the file the tree already lists.
        "<< /Type /Annot /Subtype /FileAttachment /Rect [72 650 90 670] /FS 6 0 R >>".to_string(),
        "<< /Type /Filespec /F (a.txt) /EF << /F 7 0 R >> >>".to_string(),
        stream("tree file"),
        "<< /Type /Filespec /DOS (B.TXT) /EF << /DOS 9 0 R >> >>".to_string(),
        stream("dos only"),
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
fn test_attachment_annotation_and_platform_stream_files_are_extracted() {
    let doc = PdfDocument::from_bytes(document()).unwrap();
    let files = doc.extract_embedded_files().unwrap();
    assert_eq!(
        files,
        vec![
            ("a.txt".to_string(), b"tree file".to_vec()),
            ("B.TXT".to_string(), b"dos only".to_vec()),
        ],
        "the annotation's /DOS file is missing, or the tree's file is repeated"
    );
}
