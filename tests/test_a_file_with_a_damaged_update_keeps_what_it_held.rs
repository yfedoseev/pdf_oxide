//! What an update adds stands after the bytes it updates, which stay (ISO 32000-1:2008
//! §7.5.6). A part of the update that is damaged must not hide them.

use pdf_oxide::object::ObjectRef;
use pdf_oxide::PdfDocument;

/// A page that reads `Kept`, and where each of its objects starts.
fn objects() -> (Vec<u8>, Vec<usize>) {
    let content = "BT /F1 12 Tf 20 50 Td (Kept) Tj ET";
    let bodies = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 100] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut starts = Vec::new();
    for (id, body) in (1..).zip(bodies) {
        starts.push(pdf.len());
        pdf.extend_from_slice(format!("{id} 0 obj\n{body}\nendobj\n").as_bytes());
    }
    (pdf, starts)
}

fn text(pdf: Vec<u8>) -> String {
    let document = PdfDocument::from_bytes(pdf).expect("document");
    document.extract_text(0).expect("text")
}

/// The file with a table, and an update whose `/Prev` is `off` bytes past that table's start.
fn updated(off: usize) -> Vec<u8> {
    let (mut pdf, starts) = objects();
    let table = pdf.len();
    pdf.extend_from_slice(b"xref\n0 6\n0000000000 65535 f \n");
    for start in starts {
        pdf.extend_from_slice(format!("{start:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n{table}\n%%EOF\n").as_bytes(),
    );
    let added = pdf.len();
    pdf.extend_from_slice(b"6 0 obj\n(added)\nendobj\n");
    let update = pdf.len();
    pdf.extend_from_slice(
        format!(
            "xref\n6 1\n{added:010} 00000 n \ntrailer\n<< /Size 7 /Root 1 0 R /Prev {} >>\n\
             startxref\n{update}\n%%EOF\n",
            table + off
        )
        .as_bytes(),
    );
    pdf
}

#[test]
fn test_an_offset_past_the_keyword_of_the_older_table_loses_no_object() {
    for off in [0, 2, 9] {
        assert_eq!(text(updated(off)), "Kept", "off by {off} bytes");
    }
}

/// The same objects without a table, then `tail`, as a file that was cut while it was written.
fn cut(tail: &str) -> Vec<u8> {
    let (pdf, _) = objects();
    let trailer = b"trailer\n<< /Size 6 /Root 1 0 R >>\n";
    [&pdf[..], trailer, tail.as_bytes()].concat()
}

#[test]
fn test_an_object_cut_off_by_the_end_of_the_file_takes_nothing_from_the_one_before() {
    for tail in [
        "4 0 obj\n",
        "4 0 obj\n<< /Length 400 >>\nstream\nBT /F1 12 Tf 20 50 Td (Ke",
        "4 0 obj\n<< /Leng",
        "4 0 obj\n<< /Length 35 >>\n",
        "4 0 obj\n12",
    ] {
        assert_eq!(text(cut(tail)), "Kept", "{tail}");
    }
    // One that is whole replaces it, with its keyword or with what follows an object.
    let whole =
        "4 0 obj\n<< /Length 35 >>\nstream\nBT /F1 12 Tf 20 50 Td (Newer) Tj ET\nendstream\n";
    for end in [
        "endobj\n",
        "startxref\n0\n%%EOF\n",
        "",
        // What comes after it is cut off, and is no object.
        "endobj\n6 0 obj\nendob",
        "endobj\n99999999 0 obj\n<< /A",
    ] {
        assert_eq!(text(cut(&format!("{whole}{end}"))), "Newer", "{end}");
    }
}

/// A file whose object stream 6 has two objects of the number 7; the table names the one at
/// `index`.
fn twice_in_a_stream(index: u8) -> Vec<u8> {
    let (mut pdf, mut starts) = objects();
    starts.push(pdf.len());
    let body = "7 0 7 8 (first) (second)";
    pdf.extend_from_slice(
        format!(
            "6 0 obj\n<< /Type /ObjStm /N 2 /First 8 /Length {} >>\nstream\n{body}\nendstream\n\
             endobj\n",
            body.len()
        )
        .as_bytes(),
    );
    let table = pdf.len();
    let mut rows = vec![0, 0, 0, 0];
    for start in starts.into_iter().chain([table]) {
        let [high, low] = u16::try_from(start).expect("a small file").to_be_bytes();
        if start == table {
            rows.extend([2, 0, 6, index]);
        }
        rows.extend([1, high, low, 0]);
    }
    pdf.extend_from_slice(
        format!(
            "8 0 obj\n<< /Type /XRef /Size 9 /W [1 2 1] /Root 1 0 R /Length {} >>\nstream\n",
            rows.len()
        )
        .as_bytes(),
    );
    pdf.extend_from_slice(&rows);
    pdf.extend_from_slice(format!("\nendstream\nendobj\nstartxref\n{table}\n%%EOF\n").as_bytes());
    pdf
}

/// §7.5.8.3, Table 18: the entry says which of the stream's objects it is.
#[test]
fn test_a_number_twice_in_an_object_stream_is_the_object_its_entry_names() {
    for (index, expected) in [(0, "first"), (1, "second"), (5, "second")] {
        let document = PdfDocument::from_bytes(twice_in_a_stream(index)).expect("document");
        let object = document.load_object(ObjectRef::new(7, 0)).expect("object");
        assert_eq!(object.as_string(), Some(expected.as_bytes()), "index {index}");
    }
}
