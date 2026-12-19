//! A Type 3 font whose `FontMatrix` maps its glyph units straight to text
//! space (`[1 0 0 -1 0 0]`), set at `Tf 1` under a 0.12 scale: its glyphs,
//! 82 units tall, are drawn about 9.8 pt high. Spans report that size, not
//! the 0.12 the font size and the scale alone give (ISO 32000-1:2008
//! §9.2.4, §9.6.5: a Type 3 glyph is drawn under its font matrix).

use pdf_oxide::PdfDocument;

/// One line of `text` in a Type 3 font of the shape above, at page
/// position (`x`, `y`), each glyph `adv` glyph units wide.
fn page(text: &str, x: f32, y: f32, adv: f32) -> Vec<u8> {
    let scale = 0.12;
    let content = format!(
        "q {scale} 0 0 {scale} 0 0 cm BT /T1 1 Tf 1 0 0 -1 {} {} Tm ({text}) Tj ET Q\n",
        x / scale,
        y / scale
    );
    let names: String = (32u8..=126)
        .map(|c| format!("/g{c}"))
        .collect::<Vec<_>>()
        .join(" ");
    let procs: String = (32u8..=126)
        .map(|c| format!("/g{c} 6 0 R"))
        .collect::<Vec<_>>()
        .join(" ");
    let widths: String = (32u8..=126)
        .map(|_| format!("{adv}"))
        .collect::<Vec<_>>()
        .join(" ");
    let to_unicode = {
        let mut m = String::from(
            "/CIDInit /ProcSet findresource begin 12 dict begin begincmap \
             /CMapName /T1 def 1 begincodespacerange <00> <FF> endcodespacerange\n95 beginbfchar\n",
        );
        for c in 32u8..=126 {
            m.push_str(&format!("<{c:02X}> <{c:04X}>\n"));
        }
        m.push_str("endbfchar endcmap CMapName currentdict /CMap defineresource pop end end\n");
        m
    };
    let proc_body = format!("{adv} 0 d0\n");
    let objs = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
         /Resources << /Font << /T1 5 0 R >> >> /Contents 4 0 R >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}endstream", content.len()),
        format!(
            "<< /Type /Font /Subtype /Type3 /FontBBox [-2 -20 93 62] \
             /FontMatrix [1 0 0 -1 0 0] /FirstChar 32 /LastChar 126 /Widths [{widths}] \
             /Encoding << /Type /Encoding /Differences [32 {names}] >> \
             /CharProcs << {procs} >> /Resources << >> /ToUnicode 7 0 R >>"
        ),
        format!("<< /Length {} >>\nstream\n{proc_body}endstream", proc_body.len()),
        format!("<< /Length {} >>\nstream\n{to_unicode}endstream", to_unicode.len()),
    ];
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objs.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = out.len();
    out.extend_from_slice(format!("xref\n0 {}\n0000000000 65535 f \n", objs.len() + 1).as_bytes());
    for off in offsets {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            objs.len() + 1
        )
        .as_bytes(),
    );
    out
}

#[test]
fn test_a_type3_font_under_a_small_scale_reports_its_drawn_size() {
    let doc = PdfDocument::from_bytes(page("harbour lantern", 72.0, 700.0, 42.0)).expect("open");
    let spans = doc.extract_spans(0).expect("spans");
    let span = spans
        .iter()
        .find(|s| s.text.contains("harbour"))
        .unwrap_or_else(|| panic!("no span: {spans:?}"));
    let drawn = 82.0 * 0.12;
    assert!(
        (span.font_size - drawn).abs() < 0.05,
        "the run reports size {}, its glyphs are drawn {drawn} high",
        span.font_size
    );
    // The advances are the font's own, through its matrix: 15 glyphs of 42
    // units at 0.12.
    assert!((span.bbox.width - 15.0 * 42.0 * 0.12).abs() < 0.5, "width {}", span.bbox.width);
}
