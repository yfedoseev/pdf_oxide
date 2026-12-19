//! `gs` sets every graphics-state parameter its ExtGState dictionary names.
//!
//! ISO 32000-1:2008 §8.4.5, Table 58: `LW`, `LC`, `LJ`, `ML`, `D` and `RI`
//! set the same parameters as `w`, `J`, `j`, `M`, `d` and `ri`, and `Font`
//! (`[font size]`) is equivalent to `Tf`. The renderer applied only the
//! alpha, blend, overprint and soft-mask entries, and the text extractor
//! ignored `gs`, so text whose font came from an ExtGState had none.

use pdf_oxide::PdfDocument;

fn page(ext_gstate: &str, content: &str) -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents 4 0 R \
             /Resources << /Font << /F1 5 0 R >> /ExtGState << /GS0 {ext_gstate} >> >> >>"
        ),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
    ];
    let mut pdf = b"%PDF-1.4\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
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

#[test]
fn test_font_set_by_extgstate_is_used_for_extraction() {
    let doc = PdfDocument::from_bytes(page(
        "<< /Font [5 0 R 24] >>",
        "BT /GS0 gs 20 100 Td (Font from gs) Tj ET",
    ))
    .unwrap();
    let chars = doc.extract_chars(0).unwrap();
    let text: String = chars.iter().map(|c| c.char).collect();
    assert!(text.contains("Font from gs"), "{text:?}");
    assert!(
        (chars[0].font_size - 24.0).abs() < 0.1,
        "size from /Font: {}",
        chars[0].font_size
    );
}

#[cfg(feature = "rendering")]
mod render {
    use super::*;
    use pdf_oxide::rendering::{render_page, RenderOptions};

    fn dark_at(pdf: Vec<u8>, points: &[(usize, usize)]) -> Vec<bool> {
        let doc = PdfDocument::from_bytes(pdf).unwrap();
        let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
        let (w, h) = (img.width as usize, img.height as usize);
        points
            .iter()
            .map(|&(x, y)| img.data[((h - 1 - y) * w + x) * 4] < 128)
            .collect()
    }

    #[test]
    fn test_line_width_set_by_extgstate() {
        // A 40-wide horizontal line at y = 100 covers y = 85.
        let d = dark_at(page("<< /LW 40 >>", "/GS0 gs 20 100 m 180 100 l S"), &[(100, 85)]);
        assert_eq!(d, vec![true], "the /LW 40 from gs was ignored");
    }

    #[test]
    fn test_dash_pattern_set_by_extgstate() {
        // Dashes of 20 on, 20 off from x = 20: x = 30 is in a dash, x = 50 a gap.
        let d = dark_at(
            page("<< /LW 10 /D [[20 20] 0] >>", "/GS0 gs 20 100 m 180 100 l S"),
            &[(30, 100), (50, 100)],
        );
        assert_eq!(d, vec![true, false], "the /D from gs was ignored");
    }

    #[test]
    fn test_line_cap_set_by_extgstate() {
        // A projecting square cap (2) extends the line half its width past
        // its end: x = 185 is painted for a line ending at 180, width 20.
        let d = dark_at(page("<< /LW 20 /LC 2 >>", "/GS0 gs 20 100 m 180 100 l S"), &[(185, 100)]);
        assert_eq!(d, vec![true], "the /LC from gs was ignored");
    }

    #[test]
    fn test_line_join_and_miter_limit_set_by_extgstate() {
        // A corner of about 5.7° at (100, 150): its miter is about 20 line
        // widths long, past the default limit of 10 (which bevels it) and
        // within /ML 50, which keeps the spike above the corner.
        let d = dark_at(
            page("<< /LW 10 /LJ 0 /ML 50 >>", "/GS0 gs 95 50 m 100 150 l 105 50 l S"),
            &[(100, 170)],
        );
        assert_eq!(d, vec![true], "the /LJ and /ML from gs were ignored");
    }
}
