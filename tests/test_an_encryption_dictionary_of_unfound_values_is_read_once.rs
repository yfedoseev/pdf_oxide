//! The values of an encryption dictionary may be indirect objects, and its own
//! strings are never encrypted (ISO 32000-1:2008 §7.6.1). Looking one up in an
//! object stream asks for the document's key, which the dictionary is being
//! read for: that must not read the dictionary again, once for each value and
//! again for each value inside that.

use std::sync::mpsc;
use std::time::Duration;

use pdf_oxide::document::PdfDocument;

/// One page whose `/Encrypt` dictionary has `values` entries, each a reference
/// to an object that the cross-reference stream puts in object stream
/// `container`. Object 5 is the object stream that has them.
fn encrypted(values: u32, container: u32) -> Vec<u8> {
    const FIRST: u32 = 10;
    let known = [
        ("Filter", "/Standard".to_string()),
        ("V", "1".to_string()),
        ("R", "2".to_string()),
        ("P", "-4".to_string()),
        ("O", format!("({})", "o".repeat(32))),
        ("U", format!("({})", "u".repeat(32))),
    ];
    let mut dictionary = String::from("<<");
    let (mut index, mut members) = (String::new(), String::new());
    for i in 0..values {
        let (key, value) = match known.get(i as usize) {
            Some((key, value)) => (key.to_string(), value.clone()),
            None => (format!("Pad{i}"), "0".to_string()),
        };
        dictionary += &format!(" /{key} {} 0 R", FIRST + i);
        index += &format!("{} {} ", FIRST + i, members.len());
        members += &format!("{value} ");
    }
    dictionary += " >>";

    let bodies = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] >>".to_string(),
        format!(
            "<< /Type /ObjStm /N {values} /First {} /Length {} >>\nstream\n{index}{members}\nendstream",
            index.len(),
            index.len() + members.len()
        ),
    ];
    let mut pdf = b"%PDF-1.5\n".to_vec();
    let row = |kind: u8, at: u32, rest: u16| {
        let mut row = vec![kind];
        row.extend(at.to_be_bytes());
        row.extend(rest.to_be_bytes());
        row
    };
    let mut rows = row(0, 0, 65535);
    for (number, body) in [1, 2, 3, 5].into_iter().zip(&bodies) {
        if number == 5 {
            rows.extend(row(0, 0, 0)); // object 4, the cross-reference stream
        }
        rows.extend(row(1, pdf.len() as u32, 0));
        pdf.extend(format!("{number} 0 obj\n{body}\nendobj\n").bytes());
    }
    for _ in 6..FIRST {
        rows.extend(row(0, 0, 0));
    }
    for i in 0..values {
        rows.extend(row(2, container, i as u16));
    }
    let xref_at = pdf.len();
    pdf.extend(
        format!(
            "4 0 obj\n<< /Type /XRef /Size {} /W [1 4 2] /Root 1 0 R /Encrypt {dictionary} \
             /ID [(0123456789abcdef) (0123456789abcdef)] /Length {} >>\nstream\n",
            FIRST + values,
            rows.len()
        )
        .bytes(),
    );
    pdf.extend(rows);
    pdf.extend(format!("\nendstream\nendobj\nstartxref\n{xref_at}\n%%EOF\n").bytes());
    pdf
}

/// What reading the page's text twice says, or `None` when that takes too long.
fn read_twice(pdf: Vec<u8>) -> Option<[Result<String, String>; 2]> {
    let (done, result) = mpsc::channel();
    std::thread::spawn(move || {
        let document = PdfDocument::from_bytes(pdf).expect("open");
        let read = || document.extract_text(0).map_err(|e| e.to_string());
        let _ = done.send([read(), read()]);
    });
    result.recv_timeout(Duration::from_secs(30)).ok()
}

#[test]
fn test_values_that_are_not_found_are_looked_up_once() {
    // The entry named is the first that is read, not one of chance.
    let refused =
        Err("Invalid PDF: /Filter of the /Encrypt dictionary cannot be read: Invalid PDF: \
                       object stream 10 is not an uncompressed object"
            .to_string());
    assert_eq!(read_twice(encrypted(20, 10)), Some([refused.clone(), refused]));
}

#[cfg(legacy_crypto)]
#[test]
fn test_values_that_are_found_are_used() {
    let locked = Err(pdf_oxide::Error::EncryptedPdf.to_string());
    assert_eq!(read_twice(encrypted(20, 5)), Some([locked.clone(), locked]));
}
