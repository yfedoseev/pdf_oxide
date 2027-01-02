//! An object stream holds many objects (ISO 32000-1:2008 §7.5.7), and each that cannot be
//! read is logged. What is logged does not grow with the data behind the object: a small
//! compressed file could otherwise write gigabytes of log.

use pdf_oxide::PdfDocument;
use std::sync::Mutex;

static LOGGED: Mutex<Vec<String>> = Mutex::new(Vec::new());

struct Recorder;

impl log::Log for Recorder {
    fn enabled(&self, _: &log::Metadata<'_>) -> bool {
        true
    }

    fn log(&self, record: &log::Record<'_>) {
        if record.level() <= log::Level::Warn {
            LOGGED.lock().unwrap().push(record.args().to_string());
        }
    }

    fn flush(&self) {}
}

/// A page whose annotations are the members 5, 6 and 7 of an object stream: a `]`, which
/// starts no object, each. `length` bytes stand behind the last one.
fn file_with_unreadable_members(length: usize) -> Vec<u8> {
    let members = format!("] ] ]{} (b)", "a".repeat(length));
    let pairs = format!("5 0 6 2 7 4 8 {} ", length + 6);
    let data = format!("{pairs}{members}");
    let content = "BT /F1 12 Tf 10 50 Td (Hi) Tj ET";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 99 99] /Contents 4 0 R /Annots [5 0 R \
         6 0 R 7 0 R] /Resources << /Font << /F1 << /Type /Font /Subtype /Type1 /BaseFont \
         /Helvetica >> >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        format!(
            "<< /Type /ObjStm /N 4 /First {} /Length {} >>\nstream\n{data}\nendstream",
            pairs.len(),
            data.len()
        ),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut rows = vec![[0u32, 0, 65535]];
    for (number, object) in [1, 2, 3, 4, 9].into_iter().zip(&objects) {
        if number == 9 {
            rows.extend((0..4).map(|index| [2, 9, index]));
        }
        rows.push([1, u32::try_from(pdf.len()).unwrap(), 0]);
        pdf.extend_from_slice(format!("{number} 0 obj\n{object}\nendobj\n").as_bytes());
    }
    let start = pdf.len();
    rows.push([1, u32::try_from(start).unwrap(), 0]);
    let table: Vec<u8> = rows
        .iter()
        .flat_map(|&[kind, place, last]| {
            let mut row = vec![u8::try_from(kind).unwrap()];
            row.extend(place.to_be_bytes());
            row.extend(u16::try_from(last).unwrap().to_be_bytes());
            row
        })
        .collect();
    pdf.extend_from_slice(
        format!(
            "10 0 obj\n<< /Type /XRef /Size 11 /W [1 4 2] /Root 1 0 R /Length {} >>\nstream\n",
            table.len()
        )
        .as_bytes(),
    );
    pdf.extend_from_slice(&table);
    pdf.extend_from_slice(format!("\nendstream\nendobj\nstartxref\n{start}\n%%EOF\n").as_bytes());
    pdf
}

#[test]
fn test_an_unreadable_member_of_an_object_stream_is_named_briefly() {
    log::set_logger(&Recorder).expect("the only logger of this binary");
    log::set_max_level(log::LevelFilter::Warn);

    let logged_for = |length: usize| {
        LOGGED.lock().unwrap().clear();
        let document = PdfDocument::from_bytes(file_with_unreadable_members(length)).unwrap();
        assert_eq!(document.extract_text(0).unwrap(), "Hi");
        document.get_annotations(0).unwrap();
        let mut logged = LOGGED.lock().unwrap().clone();
        logged.retain(|line| line.starts_with("Failed to parse object"));
        logged.sort();
        logged.dedup();
        logged
    };

    let expected = [
        "Failed to parse object 5 from stream at offset 0: Tag at \" \"",
        "Failed to parse object 6 from stream at offset 2: Tag at \" \"",
        "Failed to parse object 7 from stream at offset 4: Tag at \"aaaaaaaaaaaaaaaa\"",
    ];
    assert_eq!(logged_for(100), expected);
    assert_eq!(logged_for(100_000), expected);
}
