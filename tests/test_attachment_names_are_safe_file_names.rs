//! An attachment's name is returned as a safe file name.
//!
//! A file specification's `/UF` or `/F` comes from the document, and a
//! caller that saves attachments writes `dir.join(name)`. The name was
//! returned as written, so `../../../etc/cron.d/x`, an absolute path, a
//! drive or UNC prefix, or a Windows device name reached the file system
//! as the document chose. It is now the last path component, with nothing a
//! file system reads as a path, a drive or a device.

use pdf_oxide::PdfDocument;

fn with_attachments(names: &[&str]) -> Vec<u8> {
    let mut objects = vec![
        String::new(), // catalog, filled below
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] >>".to_string(),
    ];
    let mut pairs = String::new();
    for (i, name) in names.iter().enumerate() {
        let stream_id = objects.len() + 1;
        objects.push("<< /Type /EmbeddedFile /Length 4 >>\nstream\ndata\nendstream".to_string());
        let spec_id = objects.len() + 1;
        let escaped = name
            .replace('\\', "\\\\")
            .replace('(', "\\(")
            .replace(')', "\\)");
        objects.push(format!(
            "<< /Type /Filespec /F ({escaped}) /UF ({escaped}) /EF << /F {stream_id} 0 R >> >>"
        ));
        pairs.push_str(&format!("(a{i:02}) {spec_id} 0 R "));
    }
    objects[0] = format!(
        "<< /Type /Catalog /Pages 2 0 R /Names << /EmbeddedFiles << /Names [{pairs}] >> >> >>"
    );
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

fn names(given: &[&str]) -> Vec<String> {
    let doc = PdfDocument::from_bytes(with_attachments(given)).expect("open");
    doc.extract_embedded_files()
        .expect("files")
        .into_iter()
        .map(|(n, _)| n)
        .collect()
}

#[test]
fn test_a_path_in_an_attachment_name_is_dropped() {
    assert_eq!(
        names(&[
            "../../../etc/cron.d/x",
            "/etc/passwd",
            "C:\\Windows\\evil.dll",
            "\\\\host\\share\\y.txt"
        ]),
        ["x", "passwd", "evil.dll", "y.txt"]
    );
}

#[test]
fn test_names_a_file_system_would_read_otherwise_are_made_safe() {
    assert_eq!(
        names(&["..", "CON.txt", "nul", "a:b?.txt", "trailing. . "]),
        ["attachment", "_CON.txt", "_nul", "a_b_.txt", "trailing"]
    );
}

#[test]
fn test_an_ordinary_name_is_kept() {
    // **The control.**
    assert_eq!(names(&["Q3 report (final).pdf"]), ["Q3 report (final).pdf"]);
}
