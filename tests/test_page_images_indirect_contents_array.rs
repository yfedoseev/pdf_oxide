//! A page whose `/Contents` is an indirect reference to an array of
//! streams must yield its images, per ISO 32000-1:2008 §7.7.3.3: the
//! value "shall be either a single stream or an array of streams", and
//! an array "shall [be] as if all of the streams in the array were
//! concatenated, in order".
//!
//! The editor resolved direct arrays and single referenced streams, but
//! an indirect reference to an array reached `decode_stream_data` as an
//! `Array` and failed there. The fixture builds that shape in code:
//! `/Contents 4 0 R`, object 4 = `[5 0 R 6 0 R]`, two content streams
//! each placing one image XObject.
//!
//! Expected: one entry per stream, in content-stream order, with the
//! placement matrix's position and scale.

use pdf_oxide::editor::DocumentEditor;

fn indirect_contents_array_pdf() -> Vec<u8> {
    let image = b"\x00";
    let content_a = b"q 100 0 0 50 72 700 cm /Im0 Do Q\n";
    let content_b = b"q 50 0 0 25 200 700 cm /Im1 Do Q\n";

    let objs: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
           /Resources << /XObject << /Im0 7 0 R /Im1 8 0 R >> >> \
           /Contents 4 0 R >>"
            .to_vec(),
        b"[5 0 R 6 0 R]".to_vec(),
        {
            let mut o = format!("<< /Length {} >>\nstream\n", content_a.len()).into_bytes();
            o.extend_from_slice(content_a);
            o.extend_from_slice(b"\nendstream");
            o
        },
        {
            let mut o = format!("<< /Length {} >>\nstream\n", content_b.len()).into_bytes();
            o.extend_from_slice(content_b);
            o.extend_from_slice(b"\nendstream");
            o
        },
        {
            let mut o = b"<< /Type /XObject /Subtype /Image /Width 1 /Height 1 \
                          /ColorSpace /DeviceGray /BitsPerComponent 8 /Length 1 >>\nstream\n"
                .to_vec();
            o.extend_from_slice(image);
            o.extend_from_slice(b"\nendstream");
            o
        },
        {
            let mut o = b"<< /Type /XObject /Subtype /Image /Width 1 /Height 1 \
                          /ColorSpace /DeviceGray /BitsPerComponent 8 /Length 1 >>\nstream\n"
                .to_vec();
            o.extend_from_slice(image);
            o.extend_from_slice(b"\nendstream");
            o
        },
    ];

    let mut out = b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objs.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
    }
    let xref_pos = out.len();
    out.extend_from_slice(format!("xref\n0 {}\n", objs.len() + 1).as_bytes());
    out.extend_from_slice(b"0000000000 65535 f \n");
    for off in offsets {
        out.extend_from_slice(format!("{:010} 00000 n \n", off).as_bytes());
    }
    out.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{}\n%%EOF\n",
            objs.len() + 1,
            xref_pos
        )
        .as_bytes(),
    );
    out
}

#[test]
fn test_page_images_resolves_indirect_contents_array() {
    let pdf = indirect_contents_array_pdf();
    let mut editor = DocumentEditor::from_bytes(pdf).expect("open fixture");
    let images = editor.get_page_images(0).expect(
        "page_images must resolve an indirect /Contents array (§7.7.3.3: \
         stream or array of streams, concatenated in order)",
    );

    let names: Vec<&str> = images.iter().map(|i| i.name.as_str()).collect();
    assert_eq!(
        names,
        vec!["Im0", "Im1"],
        "one entry per content stream, in content-stream order"
    );

    // Placement from each stream's cm matrix: [scale_x 0 0 scale_y x y].
    let (a, b) = (&images[0], &images[1]);
    assert!(
        (a.bounds[0] - 72.0).abs() < 0.01
            && (a.bounds[1] - 700.0).abs() < 0.01
            && (a.bounds[2] - 100.0).abs() < 0.01
            && (a.bounds[3] - 50.0).abs() < 0.01,
        "first stream's placement wrong: {:?}",
        a.bounds
    );
    assert!(
        (b.bounds[0] - 200.0).abs() < 0.01
            && (b.bounds[1] - 700.0).abs() < 0.01
            && (b.bounds[2] - 50.0).abs() < 0.01
            && (b.bounds[3] - 25.0).abs() < 0.01,
        "second stream's placement wrong: {:?}",
        b.bounds
    );
}