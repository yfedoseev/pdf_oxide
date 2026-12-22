use super::*;

/// §8.9.5: packed samples expand to a byte each, scaled to 0..255, rows
/// starting on a byte; 16-bit samples keep their high byte.
#[test]
fn test_packed_samples_expand_to_bytes() {
    // 1 bit: 3 pixels per row (rows padded to a byte), 2 rows.
    assert_eq!(
        expand_packed_samples(&[0b1010_0000, 0b0100_0000], 3, 2, 1, 1),
        Some(vec![255, 0, 255, 0, 255, 0])
    );
    // 4 bits, 2 channels: (15, 0), (0, 15).
    assert_eq!(expand_packed_samples(&[0xF0, 0x0F], 2, 1, 2, 4), Some(vec![255, 0, 0, 255]));
    // 16 bits: the high byte.
    assert_eq!(
        expand_packed_samples(&[0x80, 0x01, 0xFF, 0xFF], 2, 1, 1, 16),
        Some(vec![0x80, 0xFF])
    );
    // Short data.
    assert_eq!(expand_packed_samples(&[0xFF], 3, 2, 1, 4), None);
    // Geometry that overflows, or exceeds the decode limit, is refused.
    assert_eq!(expand_packed_samples(&[0xFF], usize::MAX, 2, 4, 8), None);
    assert_eq!(expand_packed_samples(&[0xFF], 1 << 40, 1 << 40, 1, 1), None);
}

/// A one-page document with nothing on it, for resolving references.
fn doc() -> PdfDocument {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 10 10] >>",
    ];
    let mut pdf = b"%PDF-1.4\n".to_vec();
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
    PdfDocument::from_bytes(pdf).unwrap()
}

/// Table 95: the form's box becomes a `re W n` clip, normalised; no box,
/// no clip.
#[test]
fn form_bbox_becomes_a_clip() {
    let doc = doc();
    let bbox = |b: Vec<Object>| HashMap::from([("BBox".to_string(), Object::Array(b))]);
    let ops = form_bbox_clip_ops(
        &bbox(vec![
            Object::Integer(10),
            Object::Integer(10),
            Object::Integer(0),
            Object::Integer(0),
        ]),
        &doc,
    );
    assert!(matches!(
        ops.as_slice(),
        [
            Operator::Rectangle { x, y, width, height },
            Operator::ClipNonZero,
            Operator::EndPath
        ] if *x == 0.0 && *y == 0.0 && *width == 10.0 && *height == 10.0
    ));
    assert!(form_bbox_clip_ops(&HashMap::new(), &doc).is_empty());
}
