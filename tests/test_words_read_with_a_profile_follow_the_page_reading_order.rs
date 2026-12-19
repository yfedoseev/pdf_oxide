//! Words read with an extraction profile come in the page's reading order,
//! the order words read without one take: on a tagged page that is the
//! structure order (ISO 32000-1:2008 §14.8.2.3.1), not a geometric order of
//! its own.

use pdf_oxide::config::ExtractionProfile;
use pdf_oxide::PdfDocument;

/// A tagged page with two marked-content runs, one above the other, whose
/// structure tree reads the lower run first.
fn tagged_page_read_bottom_first() -> Vec<u8> {
    let content = b"/P <</MCID 0>> BDC BT /F1 12 Tf 72 700 Td (Alpha first) Tj ET EMC\n\
                    /P <</MCID 1>> BDC BT /F1 12 Tf 72 600 Td (Beta second) Tj ET EMC\n";
    let mut buf: Vec<u8> = b"%PDF-1.7\n%\xE2\xE3\xCF\xD3\n".to_vec();
    let mut off = [0usize; 10];
    let mut obj = |buf: &mut Vec<u8>, id: usize, body: &[u8]| {
        off[id] = buf.len();
        buf.extend_from_slice(format!("{id} 0 obj\n").as_bytes());
        buf.extend_from_slice(body);
        buf.extend_from_slice(b"\nendobj\n");
    };
    obj(
        &mut buf,
        1,
        b"<< /Type /Catalog /Pages 2 0 R /MarkInfo << /Marked true >> /StructTreeRoot 7 0 R >>",
    );
    obj(&mut buf, 2, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        3,
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
          /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R /StructParents 0 >>",
    );
    let mut stream = format!("<< /Length {} >>\nstream\n", content.len()).into_bytes();
    stream.extend_from_slice(content);
    stream.extend_from_slice(b"\nendstream");
    obj(&mut buf, 4, &stream);
    obj(
        &mut buf,
        5,
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
    );
    obj(&mut buf, 6, b"<< >>");
    // The structure reads the lower run (MCID 1) before the upper (MCID 0).
    obj(&mut buf, 7, b"<< /Type /StructTreeRoot /K [9 0 R 8 0 R] >>");
    obj(&mut buf, 8, b"<< /Type /StructElem /S /P /P 7 0 R /Pg 3 0 R /K [0] >>");
    obj(&mut buf, 9, b"<< /Type /StructElem /S /P /P 7 0 R /Pg 3 0 R /K [1] >>");
    let xref = buf.len();
    buf.extend_from_slice(b"xref\n0 10\n0000000000 65535 f \n");
    for o in &off[1..] {
        buf.extend_from_slice(format!("{o:010} 00000 n \n").as_bytes());
    }
    buf.extend_from_slice(
        format!("trailer\n<< /Size 10 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    buf
}

fn texts(words: &[pdf_oxide::layout::Word]) -> Vec<String> {
    words.iter().map(|w| w.text.clone()).collect()
}

#[test]
fn test_words_read_with_a_profile_come_in_the_pages_reading_order() {
    let doc = PdfDocument::from_bytes(tagged_page_read_bottom_first()).expect("open");
    let plain = texts(&doc.extract_words(0).expect("words"));
    assert_eq!(
        plain.first().map(String::as_str),
        Some("Beta"),
        "the structure reads the lower run first: {plain:?}"
    );
    for name in ExtractionProfile::all_profiles() {
        let profile = ExtractionProfile::by_name(name).expect("a listed profile");
        let words = doc
            .extract_words_with_thresholds(0, None, Some(profile))
            .expect("words with a profile");
        assert_eq!(texts(&words), plain, "profile {name}: the page's reading order");
    }
}

/// A page shown turned a quarter (`/Rotate 90`), whose two lines are drawn
/// turned so they read upright when the page is displayed.
fn page_shown_turned() -> Vec<u8> {
    let content = b"BT /F1 12 Tf 0 1 -1 0 100 100 Tm (First line) Tj ET\n\
                    BT /F1 12 Tf 0 1 -1 0 130 100 Tm (Second line) Tj ET\n";
    let mut buf: Vec<u8> = b"%PDF-1.7\n".to_vec();
    let mut off = [0usize; 6];
    let mut obj = |buf: &mut Vec<u8>, id: usize, body: &[u8]| {
        off[id] = buf.len();
        buf.extend_from_slice(format!("{id} 0 obj\n").as_bytes());
        buf.extend_from_slice(body);
        buf.extend_from_slice(b"\nendobj\n");
    };
    obj(&mut buf, 1, b"<< /Type /Catalog /Pages 2 0 R >>");
    obj(&mut buf, 2, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        3,
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Rotate 90 \
          /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>",
    );
    let mut stream = format!("<< /Length {} >>\nstream\n", content.len()).into_bytes();
    stream.extend_from_slice(content);
    stream.extend_from_slice(b"\nendstream");
    obj(&mut buf, 4, &stream);
    obj(
        &mut buf,
        5,
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
    );
    let xref = buf.len();
    buf.extend_from_slice(b"xref\n0 6\n0000000000 65535 f \n");
    for o in &off[1..] {
        buf.extend_from_slice(format!("{o:010} 00000 n \n").as_bytes());
    }
    buf.extend_from_slice(
        format!("trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    buf
}

#[test]
fn test_words_read_with_a_profile_on_a_turned_page_come_in_its_displayed_order() {
    let doc = PdfDocument::from_bytes(page_shown_turned()).expect("open");
    let plain = texts(&doc.extract_words(0).expect("words"));
    assert!(plain.contains(&"First".to_string()), "{plain:?}");
    for name in ExtractionProfile::all_profiles() {
        let profile = ExtractionProfile::by_name(name).expect("a listed profile");
        let words = doc
            .extract_words_with_thresholds(0, None, Some(profile))
            .expect("words with a profile");
        assert_eq!(texts(&words), plain, "profile {name}: the displayed reading order");
    }
}
