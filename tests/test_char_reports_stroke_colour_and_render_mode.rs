//! A character reports the stroke colour and text rendering mode it was
//! shown with, beside its fill colour.
//!
//! ISO 32000-1:2008 §9.3.6 (Table 106): the text rendering mode `Tr` decides
//! whether a glyph is filled (0), stroked (1), filled then stroked (2), or
//! neither (3), and 4–7 do the same while adding it to the clipping path.
//! A stroked glyph is painted in the stroking colour (`RG`, `K`, `G`, `SC`).
//! Each line below sets a distinct fill and stroke colour so that a wrong
//! source for either shows.

use pdf_oxide::PdfDocument;

fn page_with(content: &[u8]) -> Vec<u8> {
    let mut pdf = b"%PDF-1.4\n".to_vec();
    let mut offsets = Vec::new();
    let objs: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
          /Resources << /Font << /F1 << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> >> >> >>"
            .to_vec(),
        {
            let mut s = format!("<< /Length {} >>\nstream\n", content.len()).into_bytes();
            s.extend_from_slice(content);
            s.extend_from_slice(b"\nendstream");
            s
        },
    ];
    for (i, body) in objs.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(body);
        pdf.extend_from_slice(b"\nendobj\n");
    }
    let xref_at = pdf.len();
    pdf.extend_from_slice(format!("xref\n0 {}\n0000000000 65535 f \n", objs.len() + 1).as_bytes());
    for off in offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref_at}\n%%EOF\n",
            objs.len() + 1
        )
        .as_bytes(),
    );
    pdf
}

/// (render mode, fill rgb, stroke rgb) of the first character drawn with
/// `ch`.
fn paint_of(chars: &[pdf_oxide::layout::TextChar], ch: char) -> (u8, [f32; 3], [f32; 3], bool) {
    let c = chars
        .iter()
        .find(|c| c.char == ch)
        .unwrap_or_else(|| panic!("no {ch:?}"));
    (
        c.render_mode,
        [c.color.r, c.color.g, c.color.b],
        c.stroke_color
            .map(|s| [s.r, s.g, s.b])
            .unwrap_or_else(|| panic!("{ch:?}: no stroke colour recorded")),
        c.is_visible(),
    )
}

fn close(a: [f32; 3], b: [f32; 3]) -> bool {
    a.iter().zip(b).all(|(x, y)| (x - y).abs() < 0.01)
}

#[test]
fn test_each_rendering_mode_and_its_stroke_colour_reach_the_character() {
    // One letter per line, each a different mode and colour pair.
    let content = b"BT /F1 12 Tf \
        0.1 0.2 0.5 rg 0 0.6 0 RG 72 720 Td (A) Tj \
        2 Tr 0 0 0 rg 0.3 0.3 0.3 RG 0 -20 Td (B) Tj \
        1 Tr 0 0 0 rg 0.8 0 0 RG 0 -20 Td (C) Tj \
        3 Tr 0 -20 Td (D) Tj \
        7 Tr 0 -20 Td (E) Tj \
        0 Tr 0 1 0 0 k 0 1 0 0 K 0 -20 Td (F) Tj \
        ET";
    let doc = PdfDocument::from_bytes(page_with(content)).unwrap();
    let chars = doc.extract_chars(0).unwrap();

    let (mode, fill, stroke, visible) = paint_of(&chars, 'A');
    assert_eq!((mode, visible), (0, true));
    assert!(
        close(fill, [0.1, 0.2, 0.5]) && close(stroke, [0.0, 0.6, 0.0]),
        "{fill:?} {stroke:?}"
    );

    let (mode, fill, stroke, visible) = paint_of(&chars, 'B');
    assert_eq!((mode, visible), (2, true));
    assert!(close(fill, [0.0; 3]) && close(stroke, [0.3; 3]), "{fill:?} {stroke:?}");

    let (mode, _, stroke, visible) = paint_of(&chars, 'C');
    assert_eq!((mode, visible), (1, true));
    assert!(close(stroke, [0.8, 0.0, 0.0]), "{stroke:?}");

    assert_eq!(paint_of(&chars, 'D').0, 3);
    assert!(!paint_of(&chars, 'D').3, "mode 3 paints nothing");
    assert_eq!(paint_of(&chars, 'E').0, 7);
    assert!(!paint_of(&chars, 'E').3, "mode 7 paints nothing");

    // A CMYK stroke is converted to RGB as the same CMYK fill is.
    let (mode, fill, stroke, _) = paint_of(&chars, 'F');
    assert_eq!(mode, 0);
    assert!(close(stroke, fill) && stroke[0] > 0.5 && stroke[1] < 0.2, "{stroke:?} {fill:?}");
}

#[test]
fn test_rendering_mode_is_restored_with_the_graphics_state() {
    // `Tr` is a text state parameter and so part of the graphics state that
    // `q`/`Q` save and restore (§8.4.2, §9.3.1).
    let content = b"q BT /F1 12 Tf 1 Tr 1 0 0 RG 72 720 Td (G) Tj ET Q \
        BT /F1 12 Tf 72 700 Td (H) Tj ET";
    let doc = PdfDocument::from_bytes(page_with(content)).unwrap();
    let chars = doc.extract_chars(0).unwrap();
    let (mode, _, stroke, _) = paint_of(&chars, 'G');
    assert_eq!(mode, 1);
    assert!(close(stroke, [1.0, 0.0, 0.0]), "{stroke:?}");
    let (mode, _, stroke, _) = paint_of(&chars, 'H');
    assert_eq!(mode, 0);
    assert!(close(stroke, [0.0; 3]), "{stroke:?}");
}

#[test]
fn test_stroke_colour_change_inside_a_word_shows_on_its_characters() {
    // Same fill throughout; only the stroke colour changes between `J` and `K`.
    let content = b"BT /F1 12 Tf 2 Tr 0 0 1 RG 72 720 Td (J) Tj 1 0 0 RG (K) Tj ET";
    let doc = PdfDocument::from_bytes(page_with(content)).unwrap();
    let chars = doc.extract_chars(0).unwrap();
    let (_, fill_j, stroke_j, _) = paint_of(&chars, 'J');
    let (_, fill_k, stroke_k, _) = paint_of(&chars, 'K');
    assert!(close(fill_j, fill_k));
    assert!(close(stroke_j, [0.0, 0.0, 1.0]) && close(stroke_k, [1.0, 0.0, 0.0]));
}

#[test]
fn test_inserted_word_space_carries_the_mode_of_its_gap() {
    let content = b"BT /F1 12 Tf 1 Tr 0 1 0 RG 72 720 Td [(L) -600 (M)] TJ ET";
    let doc = PdfDocument::from_bytes(page_with(content)).unwrap();
    let chars = doc.extract_chars(0).unwrap();
    let space = chars
        .iter()
        .find(|c| c.synthetic)
        .expect("a TJ gap inserts a space");
    assert_eq!(space.render_mode, 1);
    let stroke = space.stroke_color.expect("stroke colour recorded");
    assert!(close([stroke.r, stroke.g, stroke.b], [0.0, 1.0, 0.0]), "{stroke:?}");
}

#[test]
fn test_c_abi_gives_a_characters_fill_stroke_and_mode() {
    use pdf_oxide::ffi::*;
    let bytes = page_with(b"BT /F1 12 Tf 2 Tr 0.25 0.5 0.75 rg 1 0 0 RG 72 720 Td (N) Tj ET");
    let mut err = -1;
    let doc = pdf_document_open_from_bytes(bytes.as_ptr(), bytes.len(), &mut err);
    assert!(!doc.is_null(), "open: {err}");
    let list = pdf_document_extract_chars(doc, 0, &mut err);
    assert!(!list.is_null(), "extract: {err}");

    let mut code = -1;
    assert_eq!(pdf_oxide_char_get_render_mode(list, 0, &mut code), 2);
    assert_eq!(code, 0);
    let mut rgb = [9.0f32; 3];
    assert!(pdf_oxide_char_get_color(list, 0, rgb.as_mut_ptr(), &mut code));
    assert_eq!(code, 0);
    assert!(close(rgb, [0.25, 0.5, 0.75]), "{rgb:?}");
    assert!(pdf_oxide_char_get_stroke_color(list, 0, rgb.as_mut_ptr(), &mut code));
    assert_eq!(code, 0);
    assert!(close(rgb, [1.0, 0.0, 0.0]), "{rgb:?}");

    // A bad index, no list and no output report an error.
    let n = pdf_oxide_char_count(list);
    for bad in [n, -1] {
        let mut code = 0;
        assert_eq!(pdf_oxide_char_get_render_mode(list, bad, &mut code), 0);
        assert_ne!(code, 0);
        code = 0;
        assert!(!pdf_oxide_char_get_stroke_color(list, bad, rgb.as_mut_ptr(), &mut code));
        assert_ne!(code, 0);
    }
    let mut code = 0;
    assert!(!pdf_oxide_char_get_color(std::ptr::null(), 0, rgb.as_mut_ptr(), &mut code));
    assert_ne!(code, 0);
    code = 0;
    assert!(!pdf_oxide_char_get_color(list, 0, std::ptr::null_mut(), &mut code));
    assert_ne!(code, 0);

    pdf_oxide_char_list_free(list);
    pdf_document_free(doc);
}
