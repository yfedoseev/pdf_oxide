//! A PDF built from the bodies of its objects, numbered from 1; object 1 is
//! the catalog.

/// The file with `bodies` as its objects, and `missing` more that the
/// cross-reference table lists as in use at offset 0 and the file lacks.
pub fn raw_pdf(bodies: &[Vec<u8>], missing: usize) -> Vec<u8> {
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in bodies.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
    }
    offsets.extend(std::iter::repeat_n(0, missing));
    let xref = out.len();
    let size = offsets.len() + 1;
    out.extend_from_slice(format!("xref\n0 {size}\n0000000000 65535 f \n").as_bytes());
    for offset in offsets {
        out.extend_from_slice(format!("{offset:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!("trailer\n<< /Size {size} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    out
}

/// The body of a stream object holding `data`, with `entries` in its
/// dictionary beside `/Length`.
pub fn stream_body(entries: &str, data: &[u8]) -> Vec<u8> {
    let mut out = format!("<< /Length {} {entries} >>\nstream\n", data.len()).into_bytes();
    out.extend_from_slice(data);
    out.extend_from_slice(b"\nendstream");
    out
}

/// A one-page file: the page as object 3 with `page_entries`, `content` as
/// object 4, `font` as object 5 (`/F1`), and `more` from object 6 on.
pub fn one_page(page_entries: &str, content: &str, font: &str, more: Vec<Vec<u8>>) -> Vec<u8> {
    raw_pdf(&one_page_bodies(page_entries, content, font, more), 0)
}

/// The object bodies of [`one_page`].
pub fn one_page_bodies(
    page_entries: &str,
    content: &str,
    font: &str,
    more: Vec<Vec<u8>>,
) -> Vec<Vec<u8>> {
    let mut bodies = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R {page_entries} >>"
        )
        .into_bytes(),
        stream_body("", content.as_bytes()),
        font.as_bytes().to_vec(),
    ];
    bodies.extend(more);
    bodies
}

pub const HELVETICA: &str = "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>";
