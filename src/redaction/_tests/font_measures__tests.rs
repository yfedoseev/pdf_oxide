use super::*;

/// A document whose objects 5 and on are `rest`.
fn document(rest: &[&str]) -> PdfDocument {
    let mut objects = vec![
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 9 9] >>",
        "null",
    ];
    objects.extend_from_slice(rest);
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut table = format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1);
    for (i, body) in objects.iter().enumerate() {
        table.push_str(&format!("{:010} 00000 n \n", out.len()));
        out.extend(format!("{} 0 obj\n{body}\nendobj\n", i + 1).bytes());
    }
    let start = out.len();
    let size = objects.len() + 1;
    out.extend(table.bytes());
    let end = format!("trailer\n<< /Size {size} /Root 1 0 R >>\nstartxref\n{start}\n%%EOF");
    out.extend(end.bytes());
    PdfDocument::from_bytes(out).expect("a small file")
}

/// What is said of the font that object 5 is.
fn said_of(objects: &[&str]) -> Option<&'static str> {
    let doc = document(objects);
    let font = doc
        .load_object(crate::object::ObjectRef::new(5, 0))
        .expect("the font");
    let info = FontInfo::from_dict(&font, &doc).expect("a font");
    unmeasurable(&font, &info, &doc)
}

#[test]
fn test_a_simple_font_states_its_widths_or_has_them() {
    let of = |entries: &str, widths: &str| {
        let font = format!("<< /Type /Font /Subtype /TrueType {entries} >>");
        said_of(&[&font, widths, "500"])
    };
    let unread = Some("its /Widths cannot be read");
    let cases = [
        ("/BaseFont /Own /FirstChar 65 /LastChar 66 /Widths [500 7 0 R]", "null", None),
        ("/BaseFont /Own /FirstChar 65 /Widths 6 0 R", "[500.5 600]", None),
        ("/BaseFont /Own /FirstChar 65 /Widths 6 0 R", "null", unread),
        ("/BaseFont /Own /FirstChar 65 /Widths 9 0 R", "null", unread),
        ("/BaseFont /Own /FirstChar 65 /Widths [500 6 0 R]", "/A", unread),
        ("/BaseFont /Own /Widths [500]", "null", Some("its /FirstChar cannot be read")),
        (
            "/BaseFont /Own /FirstChar 65 /LastChar 6 0 R /Widths [500]",
            "null",
            Some("its /LastChar cannot be read"),
        ),
        ("/BaseFont /Helvetica", "null", None),
        ("/BaseFont /Own", "null", Some("it states no widths")),
        ("/BaseFont /Helvetica /FirstChar 65 /Widths 9 0 R", "null", unread),
    ];
    for (entries, widths, said) in cases {
        assert_eq!(of(entries, widths), said, "{entries} {widths}");
    }
}

#[test]
fn test_a_composite_font_states_its_encoding_and_widths() {
    let of = |encoding: &str, entries: &str, other: &str| {
        let font = format!(
            "<< /Type /Font /Subtype /Type0 /BaseFont /Own /Encoding {encoding} \
             /DescendantFonts [6 0 R] >>"
        );
        let descendant = format!(
            "<< /Type /Font /Subtype /CIDFontType2 /BaseFont /Own /CIDSystemInfo \
             << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> {entries} >>"
        );
        said_of(&[&font, &descendant, other])
    };
    let unread = Some("its /W cannot be read");
    let cases = [
        ("", "null", None),
        ("/DW 500 /W [1 [500 600.5] 7 9 400]", "null", None),
        ("/DW 7 0 R", "500", None),
        ("/DW 7 0 R", "null", Some("its /DW cannot be read")),
        ("/W [1 7 0 R]", "[500 600]", None),
        ("/W 7 0 R", "[1 2 500]", None),
        ("/W 7 0 R", "null", unread),
        ("/W [1 [7 0 R]]", "(a)", unread),
        ("/W [1 2]", "null", unread),
        ("/W [2 1 500]", "null", unread),
        ("/W [/A [500]]", "null", unread),
    ];
    for (entries, other, said) in cases {
        assert_eq!(of("/Identity-H", entries, other), said, "{entries} {other}");
    }
    let all = format!("[{}]", "0 65535 500 ".repeat(17));
    assert_eq!(of("/Identity-H", "/W 7 0 R", &all), unread);
    // A CMap in the file may have that name and map the codes as it likes.
    let named = "<< /Type /CMap /CMapName /Identity-H /Length 0 >>\nstream\n\nendstream";
    let other = Some("its encoding is not the predefined Identity-H");
    assert_eq!(of("7 0 R", "", named), other);
    assert_eq!(of("7 0 R", "", "/Identity-H"), None);
    assert_eq!(of("/Identity-V", "", "null"), other);
}
