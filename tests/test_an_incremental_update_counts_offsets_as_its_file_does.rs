//! A file may have bytes before its header. Its offsets then count from the header or from the
//! first byte, and an incremental update (ISO 32000-1:2008 §7.5.6) has to count from the same
//! place: a reader that finds the old objects must find the new ones.

use pdf_oxide::editor::{DocumentEditor, SaveOptions};
use pdf_oxide::PdfDocument;

const BEFORE: &[u8] = b"these bytes stand before the header\n";

/// A one-page file after `before`, whose offsets count from byte `origin`.
fn file(before: &[u8], origin: usize) -> Vec<u8> {
    let bodies = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 99 99] >>",
        "<< /Producer (test) >>",
    ];
    let mut pdf = [before, b"%PDF-1.7\n"].concat();
    let mut table = String::from("xref\n0 5\n0000000000 65535 f \n");
    for (at, body) in bodies.iter().enumerate() {
        table.push_str(&format!("{:010} 00000 n \n", pdf.len() - origin));
        pdf.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", at + 1).as_bytes());
    }
    let section = pdf.len() - origin;
    let trailer = "trailer\n<< /Size 5 /Root 1 0 R /Info 4 0 R >>";
    pdf.extend_from_slice(format!("{table}{trailer}\nstartxref\n{section}\n%%EOF\n").as_bytes());
    pdf
}

/// `pdf` with another title, added by an incremental update.
fn with_a_title(pdf: &[u8], object_streams: bool) -> Vec<u8> {
    let mut editor = DocumentEditor::from_bytes(pdf.to_vec()).unwrap();
    editor.set_title("new");
    let mut options = SaveOptions::incremental();
    options.object_streams = object_streams;
    let saved = editor.save_to_bytes_with_options(options).unwrap();
    assert_eq!(&saved[..pdf.len()], pdf);
    saved
}

/// The last number that follows `key` in `pdf`.
fn last_number(pdf: &[u8], key: &str) -> usize {
    let text = String::from_utf8_lossy(pdf);
    let (_, after) = text.rsplit_once(key).unwrap();
    let digits: String = after
        .trim_start()
        .chars()
        .take_while(char::is_ascii_digit)
        .collect();
    digits.parse().unwrap()
}

fn title_of(pdf: &[u8]) -> Option<String> {
    let mut editor = DocumentEditor::from_bytes(pdf.to_vec()).unwrap();
    editor.title().unwrap()
}

/// Counted from the header, the update is the one of the file without the bytes before it.
#[test]
fn test_an_update_counts_from_the_header_where_the_file_does() {
    for object_streams in [false, true] {
        let plain = with_a_title(&file(b"", 0), object_streams);
        let saved = with_a_title(&file(BEFORE, BEFORE.len()), object_streams);
        assert_eq!(saved, [BEFORE, &plain].concat(), "packed: {object_streams}");
        assert_eq!(title_of(&saved).as_deref(), Some("new"));
        assert_eq!(
            PdfDocument::from_bytes(saved)
                .unwrap()
                .page_count()
                .unwrap(),
            1
        );
    }
}

/// Counted from the first byte, the update is found there as well.
#[test]
fn test_an_update_counts_from_the_first_byte_where_the_file_does() {
    for object_streams in [false, true] {
        let source = file(BEFORE, 0);
        let saved = with_a_title(&source, object_streams);
        let section = &saved[last_number(&saved, "startxref")..];
        let begins: &[u8] = if object_streams {
            b"7 0 obj"
        } else {
            b"xref\n"
        };
        assert_eq!(&section[..begins.len()], begins);
        assert_eq!(last_number(&saved, "/Prev"), last_number(&source, "startxref"));
        assert_eq!(title_of(&saved).as_deref(), Some("new"));
    }
}
