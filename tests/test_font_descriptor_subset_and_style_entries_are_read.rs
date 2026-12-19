//! A font descriptor's subset, style and family entries are readable.
//!
//! ISO 32000-1 §9.8: Table 122 gives a descriptor `/FontFamily`,
//! `/FontStretch`, `/FontWeight` and, for a Type 1 subset, `/CharSet`;
//! Table 124 gives a CIDFont's `/Style` (with Table 125's `/Panose`),
//! `/Lang`, `/FD` and `/CIDSet`. None of them was read.

use pdf_oxide::PdfDocument;

fn pdf() -> Vec<u8> {
    let cid_set = [0b1110_0000u8];
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] \
          /Resources << /Font << /F1 4 0 R /F2 6 0 R >> >> >>"
            .to_vec(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /ABCDEF+Garamond /FontDescriptor 5 0 R >>"
            .to_vec(),
        b"<< /Type /FontDescriptor /FontName /ABCDEF+Garamond /FontFamily (Garamond) \
          /FontStretch /Condensed /FontWeight 700 /Flags 34 /FontBBox [-100 -200 1000 900] \
          /ItalicAngle 0 /Ascent 800 /Descent -200 /CapHeight 700 /StemV 80 \
          /CharSet (/A/B/space) >>"
            .to_vec(),
        b"<< /Type /Font /Subtype /Type0 /BaseFont /MinchoPro /Encoding /Identity-H \
          /DescendantFonts [7 0 R] >>"
            .to_vec(),
        b"<< /Type /Font /Subtype /CIDFontType0 /BaseFont /MinchoPro \
          /CIDSystemInfo << /Registry (Adobe) /Ordering (Japan1) /Supplement 6 >> \
          /FontDescriptor 8 0 R >>"
            .to_vec(),
        b"<< /Type /FontDescriptor /FontName /MinchoPro /Flags 4 /FontBBox [0 -120 1000 880] \
          /ItalicAngle 0 /Ascent 880 /Descent -120 /CapHeight 740 /StemV 60 /Lang /ja \
          /Style << /Panose <010502020400000000000000> >> /CIDSet 9 0 R \
          /FD << /Proportional << /Type /FontDescriptor /FontName /MinchoPro-Prop /Flags 4 \
            /ItalicAngle 0 /Ascent 900 /Descent -100 /StemV 70 >> >> >>"
            .to_vec(),
        [
            format!("<< /Length {} >>\nstream\n", cid_set.len()).into_bytes(),
            cid_set.to_vec(),
            b"\nendstream".to_vec(),
        ]
        .concat(),
    ];
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
    }
    let xref = out.len();
    let n = objects.len() + 1;
    out.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    out
}

#[test]
fn test_type1_and_cid_descriptor_entries_are_read() {
    let doc = PdfDocument::from_bytes(pdf()).unwrap();
    let fonts = doc.page_font_descriptors(0).unwrap();
    let names: Vec<&str> = fonts.iter().map(|f| f.resource.as_str()).collect();
    assert_eq!(names, vec!["F1", "F2"]);

    let garamond = &fonts[0].descriptor;
    assert_eq!(garamond.font_family.as_deref(), Some("Garamond"));
    assert_eq!(garamond.font_stretch.as_deref(), Some("Condensed"));
    assert_eq!(garamond.font_weight, Some(700.0));
    assert_eq!(garamond.flags, 34);
    assert_eq!(garamond.font_bbox, Some([-100.0, -200.0, 1000.0, 900.0]));
    assert_eq!(garamond.char_set, vec!["A", "B", "space"]);

    // A Type 0 font's descriptor is its descendant CIDFont's.
    let mincho = &fonts[1].descriptor;
    assert_eq!(fonts[1].subtype.as_deref(), Some("Type0"));
    assert_eq!(mincho.lang.as_deref(), Some("ja"));
    assert_eq!(mincho.panose.as_deref(), Some(&[1, 5, 2, 2, 4, 0, 0, 0, 0, 0, 0, 0][..]));
    assert_eq!(mincho.cid_set.as_deref(), Some(&[0b1110_0000u8][..]));
    assert_eq!(mincho.glyph_classes.len(), 1);
    let (class, proportional) = &mincho.glyph_classes[0];
    assert_eq!(class, "Proportional");
    assert_eq!(proportional.ascent, 900.0);
    // Table 122's defaults.
    assert_eq!((mincho.leading, mincho.x_height, mincho.stem_h), (0.0, 0.0, 0.0));
}
