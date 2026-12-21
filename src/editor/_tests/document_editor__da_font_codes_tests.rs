use super::*;

/// Font object 3 of a file holding only it: `font` is its dictionary.
fn font(font: &str) -> crate::fonts::FontInfo {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [] /Count 0 >>",
        font,
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    pdf.extend_from_slice(b"xref\n0 4\n0000000000 65535 f \n");
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size 4 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    let doc = PdfDocument::from_bytes(pdf).expect("fixture opens");
    let dict = doc.load_object(ObjectRef::new(3, 0)).expect("the font");
    crate::fonts::FontInfo::from_dict(&dict, &doc).expect("a font")
}

/// §9.6.4: a subset font has glyphs only for the codes it was made with;
/// a code outside /FirstChar../LastChar or with no width is not used.
#[test]
fn test_subset_font_codes_without_a_glyph_are_not_used() {
    let subset = font(
        "<< /Type /Font /Subtype /Type1 /BaseFont /ABCDEF+Helvetica \
             /Encoding /WinAnsiEncoding /FirstChar 65 /LastChar 66 /Widths [600 0] >>",
    );
    assert!(da_font_codes(Some(&subset), "A").is_ok());
    assert!(da_font_codes(Some(&subset), "B").is_err(), "B has no width");
    assert!(da_font_codes(Some(&subset), "C").is_err(), "C is past /LastChar");
    let whole =
        font("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>");
    assert!(da_font_codes(Some(&whole), "ABC").is_ok());
}

/// Without a `/DR` font the name is a standard font in WinAnsiEncoding:
/// a character it lacks is named, never replaced.
#[test]
fn test_character_without_a_code_is_named() {
    let codes = da_font_codes(None, "Caf\u{E9}").expect("WinAnsi has these");
    assert_eq!(codes.operand("Caf\u{E9}").as_deref(), Some("(Caf\\351)"));
    let err = match da_font_codes(None, "a\u{3B1}") {
        Ok(_) => panic!("alpha has no WinAnsi code"),
        Err(e) => e,
    };
    assert!(err.contains("U+03B1"), "{err}");
}

/// One-byte codes escape the string delimiters; two-byte codes are hex.
#[test]
fn test_operands_are_written_in_the_font_codes() {
    let one = DaFontCodes {
        codes: HashMap::from([('(', 0x28), (')', 0x29), ('\\', 0x5C), ('x', 0x78)]),
        two_byte: false,
    };
    assert_eq!(one.operand("(x)\\").as_deref(), Some("(\\(x\\)\\\\)"));
    assert_eq!(one.operand("x\ny").as_deref(), None, "no code for y");
    let two = DaFontCodes {
        codes: HashMap::from([('A', 1), ('B', 2)]),
        two_byte: true,
    };
    assert_eq!(two.operand("AB").as_deref(), Some("<00010002>"));
}
