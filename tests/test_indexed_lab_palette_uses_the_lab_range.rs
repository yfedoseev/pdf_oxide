//! An Indexed image over Lab maps its palette onto the Lab `/Range`.
//!
//! ISO 32000-1 §8.6.6.3: an Indexed palette's bytes map linearly onto each
//! base component's range; for Lab that is L* 0–100 and, for a* and b*, the
//! `/Range` (Table 65), default [−100 100 −100 100]. Palette bytes were
//! mapped as `byte − 128`, ignoring `/Range`, while the same bytes in a
//! non-indexed Lab image were mapped onto it.

use pdf_oxide::PdfDocument;

/// A page with two 8×8 images over the Lab space `lab`: an Indexed one whose
/// single palette entry is `entry`, and a plain one whose every sample is
/// `entry`.
fn pdf(lab: &str, entry: [u8; 3]) -> Vec<u8> {
    let content = "q 40 0 0 40 10 10 cm /Im0 Do Q q 40 0 0 40 60 10 cm /Im1 Do Q";
    let indices = vec![0u8; 64];
    let plain: Vec<u8> = entry.iter().copied().cycle().take(64 * 3).collect();
    let palette: String = entry.iter().map(|b| format!("{b:02X}")).collect();
    let image = |dict: String, data: &[u8]| {
        let mut s = format!("{dict} /Length {} >>\nstream\n", data.len()).into_bytes();
        s.extend_from_slice(data);
        s.extend_from_slice(b"\nendstream");
        s
    };
    let mut objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 120 60] /Contents 4 0 R \
           /Resources << /XObject << /Im0 5 0 R /Im1 6 0 R >> >> >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()).into_bytes(),
        image(
            format!(
                "<< /Type /XObject /Subtype /Image /Width 8 /Height 8 /BitsPerComponent 8 \
                 /ColorSpace [/Indexed {lab} 0 <{palette}>]"
            ),
            &indices,
        ),
        image(
            format!(
                "<< /Type /XObject /Subtype /Image /Width 8 /Height 8 /BitsPerComponent 8 \
                 /ColorSpace {lab}"
            ),
            &plain,
        ),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter_mut().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(o);
        pdf.extend_from_slice(b"\nendobj\n");
    }
    let xref = pdf.len();
    let n = objects.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

/// The first pixel of the indexed image and of the plain one.
fn colours(lab: &str, entry: [u8; 3]) -> ([u8; 3], [u8; 3]) {
    let doc = PdfDocument::from_bytes(pdf(lab, entry)).unwrap();
    let images = doc.extract_images(0).unwrap();
    assert_eq!(images.len(), 2);
    let px = |i: usize| {
        let p = images[i]
            .to_dynamic_image()
            .unwrap()
            .to_rgb8()
            .get_pixel(0, 0)
            .0;
        [p[0], p[1], p[2]]
    };
    (px(0), px(1))
}

fn close(a: [u8; 3], b: [u8; 3]) -> bool {
    a.iter().zip(b).all(|(x, y)| x.abs_diff(y) <= 2)
}

#[test]
fn test_palette_under_the_default_range_matches_the_plain_image() {
    let lab = "[/Lab << /WhitePoint [0.9505 1 1.089] >>]";
    for entry in [[128, 0, 255], [128, 255, 0]] {
        let (indexed, plain) = colours(lab, entry);
        assert!(close(indexed, plain), "{entry:?}: indexed {indexed:?}, plain {plain:?}");
    }
}

#[test]
fn test_palette_under_an_explicit_range_matches_the_plain_image() {
    let lab = "[/Lab << /WhitePoint [0.9505 1 1.089] /Range [-50 50 -50 50] >>]";
    for entry in [[128, 0, 255], [128, 255, 0]] {
        let (indexed, plain) = colours(lab, entry);
        assert!(close(indexed, plain), "{entry:?}: indexed {indexed:?}, plain {plain:?}");
    }
}
