/// One page with no text: a rectangle filled in DeviceCMYK, in a document
/// whose catalog names a CMYK output intent profile. Reading its text
/// finds none and looks at the page's paths to say why.
fn page_with_a_cmyk_output_intent() -> Vec<u8> {
    let content = b"/DeviceCMYK cs 0 0 0 1 sc 10 10 100 100 re f";
    let profile = [0u8; 132];
    let mut objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R /OutputIntents [<< /Type /OutputIntent \
              /S /GTS_PDFA1 /OutputConditionIdentifier (CMYK) /DestOutputProfile 6 0 R >>] >>"
            .to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
              /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>"
            .to_vec(),
    ];
    let mut stream = format!("<< /Length {} >>\nstream\n", content.len()).into_bytes();
    stream.extend_from_slice(content);
    stream.extend_from_slice(b"\nendstream");
    objects.push(stream);
    objects.push(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec());
    let mut icc = format!("<< /N 4 /Length {} >>\nstream\n", profile.len()).into_bytes();
    icc.extend_from_slice(&profile);
    icc.extend_from_slice(b"\nendstream");
    objects.push(icc);
    let mut buf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(buf.len());
        buf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        buf.extend_from_slice(body);
        buf.extend_from_slice(b"\nendobj\n");
    }
    let xref = buf.len();
    buf.extend_from_slice(
        format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1).as_bytes(),
    );
    for off in offsets {
        buf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    buf.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            objects.len() + 1
        )
        .as_bytes(),
    );
    buf
}

#[test]
fn test_reading_text_does_not_decode_the_output_intent_profile() {
    let doc = crate::PdfDocument::from_bytes(page_with_a_cmyk_output_intent()).expect("open");
    let text = doc.extract_text(0).expect("text");
    assert!(text.trim().is_empty(), "{text:?}");
    // The page's path colours are never read for text, so the profile
    // that would convert them is not decoded or parsed.
    assert!(
        doc.output_intent_cmyk_profile_cache
            .lock()
            .expect("lock")
            .is_none(),
        "the output intent profile was read for text"
    );
    // The document still says it names one.
    assert!(doc.declares_cmyk_output_intent());
}
