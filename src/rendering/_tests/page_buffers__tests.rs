use super::*;
use crate::document::PdfDocument;
use crate::rendering::{render_page, render_separations, RenderOptions};
use crate::work::Work;

fn stream(entries: &str, data: &[u8]) -> Vec<u8> {
    let mut body = format!("<< {entries} /Length {} >>\nstream\n", data.len()).into_bytes();
    body.extend_from_slice(data);
    body.extend_from_slice(b"\nendstream");
    body
}

/// A CMYK profile of one table whose corners are each of their own lightness and colour.
fn cmyk_profile() -> Vec<u8> {
    let mut table = b"mft1\0\0\0\0\x04\x03\x02\0".to_vec();
    for entry in [0x0001_0000u32, 0, 0, 0, 0x0001_0000, 0, 0, 0, 0x0001_0000] {
        table.extend_from_slice(&entry.to_be_bytes());
    }
    for _ in 0..4 {
        table.extend(0..=255u8);
    }
    for corner in 0..16u8 {
        table.extend_from_slice(&[255 - corner * 15, 100 + corner * 4, 150 - corner * 3]);
    }
    for _ in 0..3 {
        table.extend(0..=255u8);
    }
    let mut profile = vec![0u8; 128];
    let total = 128 + 4 + 12 + table.len() as u32;
    profile[0..4].copy_from_slice(&total.to_be_bytes());
    profile[8..12].copy_from_slice(&0x0240_0000u32.to_be_bytes());
    profile[12..16].copy_from_slice(b"prtr");
    profile[16..20].copy_from_slice(b"CMYK");
    profile[20..24].copy_from_slice(b"Lab ");
    profile[36..40].copy_from_slice(b"acsp");
    profile[68..72].copy_from_slice(&0x0000_F6D6u32.to_be_bytes());
    profile[72..76].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    profile[76..80].copy_from_slice(&0x0000_D32Du32.to_be_bytes());
    profile.extend_from_slice(&1u32.to_be_bytes());
    profile.extend_from_slice(b"A2B0");
    profile.extend_from_slice(&144u32.to_be_bytes());
    profile.extend_from_slice(&(table.len() as u32).to_be_bytes());
    profile.extend_from_slice(&table);
    profile
}

/// A page of 200 by `height` points that shows `content`, for a CMYK press if `for_press`.
fn page(content: &str, height: u32, for_press: bool) -> PdfDocument {
    let intent = if for_press {
        "/OutputIntents [<< /Type /OutputIntent /S /GTS_PDFX /OutputConditionIdentifier (P) \
         /DestOutputProfile 5 0 R >>]"
    } else {
        ""
    };
    let bodies = [
        format!("<< /Type /Catalog /Pages 2 0 R {intent} >>").into_bytes(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 {height}] /Contents 4 0 R \
             /Resources << /Font << /F1 6 0 R /T3 7 0 R /Flat 17 0 R >> \
             /ColorSpace << /Spot [/Separation /Gold /DeviceCMYK 8 0 R] /Tile [/Pattern] >> \
             /Pattern << /P1 9 0 R /P2 << /PatternType 2 /Shading 10 0 R >> >> \
             /Shading << /Sh 10 0 R >> \
             /XObject << /Im 11 0 R /Stencil 12 0 R /Form 13 0 R /Group 14 0 R >> \
             /ExtGState << /Multiply << /BM /Multiply >> /Colour << /BM /Color >> \
             /Half << /ca 0.5 /CA 0.5 /BM /Normal >> /Opaque << /ca 1 /CA 1 >> /Over << /OP true /op true /OPM 1 >> \
             /Masked << /SMask << /Type /Mask /S /Luminosity /G 15 0 R >> >> >> >> >>"
        )
        .into_bytes(),
        stream("", content.as_bytes()),
        stream("/N 4", &cmyk_profile()),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec(),
        b"<< /Type /Font /Subtype /Type3 /FontBBox [0 0 1000 1000] /FontMatrix [0.001 0 0 0.001 0 0] \
          /FirstChar 65 /LastChar 65 /Widths [700] /Encoding << /Differences [65 /box] >> \
          /CharProcs << /box 16 0 R >> /Resources << >> >>"
            .to_vec(),
        b"<< /FunctionType 2 /Domain [0 1] /C0 [0 0 0 0] /C1 [0 0.2 0.8 0.1] /N 1 >>".to_vec(),
        stream(
            "/PatternType 1 /PaintType 1 /TilingType 1 /BBox [0 0 6 6] /XStep 6 /YStep 6 \
             /Resources << >>",
            b"0.9 0.1 0 0 k 1 1 3 3 re f",
        ),
        b"<< /ShadingType 2 /ColorSpace /DeviceRGB /Coords [0 0 200 0] /Extend [true true] \
          /Function << /FunctionType 2 /Domain [0 1] /C0 [1 0 0] /C1 [0 0 1] /N 1 >> >>"
            .to_vec(),
        stream(
            "/Type /XObject /Subtype /Image /Width 2 /Height 2 /BitsPerComponent 8 \
             /ColorSpace /DeviceRGB",
            &[250, 20, 20, 20, 250, 20, 20, 20, 250, 240, 240, 20],
        ),
        stream(
            "/Type /XObject /Subtype /Image /Width 8 /Height 2 /BitsPerComponent 1 /ImageMask true",
            &[0b1010_1010, 0b0101_0101],
        ),
        stream(
            "/Type /XObject /Subtype /Form /BBox [0 0 30 20] /Resources << >>",
            b"0 0.7 0.7 0 k 0 0 60 60 re f",
        ),
        stream(
            "/Type /XObject /Subtype /Form /BBox [0 0 30 20] /Group << /S /Transparency >> \
             /Resources << >>",
            b"0.6 0 0.7 0 k 5 5 60 60 re f",
        ),
        stream(
            "/Type /XObject /Subtype /Form /BBox [0 0 200 400] /Resources << >> \
             /Group << /S /Transparency /CS /DeviceGray >>",
            b"0.6 g 0 0 120 400 re f 1 g 120 0 80 400 re f",
        ),
        b"<< >>".to_vec(),
        // As T3, without a box that says how far its glyphs reach.
        b"<< /Type /Font /Subtype /Type3 /FontBBox [0 0 0 0] /FontMatrix [0.001 0 0 0.001 0 0] \
          /FirstChar 65 /LastChar 65 /Widths [700] /Encoding << /Differences [65 /box] >> \
          /CharProcs << /box 16 0 R >> /Resources << >> >>"
            .to_vec(),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    for (number, body) in (1..).zip(&bodies) {
        let body = if number == 16 {
            stream("", b"700 0 0 0 600 600 d1 0 0 600 600 re f")
        } else {
            body.clone()
        };
        pdf.extend_from_slice(format!("{number} 0 obj\n").as_bytes());
        pdf.extend_from_slice(&body);
        pdf.extend_from_slice(b"\nendobj\n");
    }
    pdf.extend_from_slice(b"trailer\n<< /Root 1 0 R /Size 18 >>\n");
    PdfDocument::from_bytes(pdf).expect("opened")
}

/// What is drawn of a page: its picture, and its plates with their names.
fn drawn(doc: &PdfDocument) -> (Vec<u8>, Vec<(String, Vec<u8>)>) {
    let picture = render_page(doc, 0, &RenderOptions::with_dpi(40).as_raw()).expect("rendered");
    let plates = render_separations(doc, 0, 40).expect("separated");
    let plates = plates.into_iter().map(|plate| (plate.ink_name, plate.data));
    (picture.data, plates.collect())
}

/// Each kind of paint marks no row but those it is looked for in: the page is what it is
/// when every paint is taken to mark all of it.
#[test]
fn test_a_paint_is_found_in_the_rows_it_can_mark() {
    let paints = [
        ("a fill", "20 300 50 30 re f"),
        ("a fill turned", "0.7 0.7 -0.7 0.7 80 200 cm 0 0 50 30 re f"),
        ("a fill partly off the page", "150 380 90 90 re f"),
        ("a fill off the page", "150 800 90 90 re f"),
        ("a thin fill", "20 300 50 0.1 re f"),
        ("a stroke", "6 w 20 300 50 30 re S"),
        ("a sharp miter", "8 w 20 M 20 200 m 90 210 l 20 220 l S"),
        ("the thinnest stroke", "0 w 20 300 m 90 310 l S"),
        ("dashes", "3 w [5 2] 0 d 20 300 m 90 310 l S"),
        ("a fill and a stroke", "4 w 20 300 50 30 re B"),
        (
            "text",
            "BT /F1 20 Tf 20 300 Td (Agjy) Tj [(A) -300 (B)] TJ 15 TL (C) ' 1 1 (D) \" ET",
        ),
        ("text stroked", "BT 1 Tr 2 w /F1 20 Tf 20 300 Td (Agjy) Tj ET"),
        ("text filled and stroked", "BT 2 Tr 1 w /F1 20 Tf 20 300 Td (Agjy) Tj ET"),
        ("text as a clip", "q BT 7 Tr /F1 40 Tf 20 300 Td (AB) Tj ET 0 0 200 400 re f Q"),
        (
            "text as a clip in a clip",
            "q 0 310 200 400 re W n BT 5 Tr /F1 40 Tf 20 300 Td (AB) Tj ET 0 0 200 400 re f Q",
        ),
        ("a glyph description", "BT /T3 20 Tf 20 300 Td (AA) Tj ET"),
        (
            "glyphs of both kinds",
            "BT /F1 30 Tf -12 Tc 20 300 Td (AA) Tj /T3 20 Tf (AA) Tj ET",
        ),
        ("an image", "q 40 0 0 30 20 300 cm /Im Do Q"),
        ("an image turned", "q 30 30 -30 30 80 200 cm /Im Do Q"),
        ("a thin image", "q 40 0 0 0.2 20 300 cm /Im Do Q"),
        ("a stencil", "q 40 0 0 30 20 300 cm /Stencil Do Q"),
        (
            "an inline image",
            "q 40 0 0 30 20 300 cm BI /W 1 /H 1 /BPC 8 /CS /G ID \x40 EI Q",
        ),
        ("a shading", "q 20 300 50 30 re W n /Sh sh Q"),
        ("a tiled fill", "/Tile cs /P1 scn 20 300 50 30 re f"),
        ("a shaded fill", "/Tile cs /P2 scn 20 300 50 30 re B"),
        ("tiled text", "/Tile cs /P1 scn BT /F1 40 Tf 20 300 Td (AB) Tj ET"),
        ("a form", "q 1 0 0 1 20 300 cm /Form Do 1 0 0 1 60 -90 cm /Form Do Q"),
        ("a form in a clip", "q 0 310 200 90 re W n 1 0 0 1 20 300 cm /Form Do Q"),
        ("a group", "q 1 0 0 1 20 300 cm /Group Do Q"),
    ];
    let states = [
        "",
        "/Multiply gs",
        "/Colour gs",
        "/Half gs",
        "/Over gs",
        "/Masked gs",
    ];
    let colours = [
        "0.8 0.1 0.3 0 k 0 0.9 0.2 0.1 K",
        "0.2 0.7 0.3 rg 0.8 0 0.4 RG",
        "/Spot cs 0.7 scn /Spot CS 1 SCN",
    ];
    let under = "0.3 0.1 0.6 0.1 k 0 250 110 90 re f /Spot cs 0.4 scn 60 180 90 90 re f";
    for (at, (name, paint)) in paints.into_iter().enumerate() {
        for (of, state) in states.into_iter().enumerate() {
            // Each paint meets each colour, and each state each colour with and without a press.
            let colour = colours[(at + of) % 3];
            let for_press = (at / 3 + of) % 2 == 0;
            // Twice: the second paint is over the first, with the buffers it left.
            let content =
                format!("q {under} Q {state} {colour} q {paint} Q 1 0 0 1 9 -14 cm q {paint} Q");
            let found = drawn(&page(&content, 400, for_press));
            READ_ALL_ROWS.set(true);
            let whole = drawn(&page(&content, 400, for_press));
            READ_ALL_ROWS.set(false);
            assert!(found == whole, "{name} under {state:?} in {colour:?}, {for_press}");
        }
    }
}

/// Glyphs that do not touch are not knocked out by each other: shown in one text object they
/// are what they are in an object each (§9.3.8).
#[test]
fn test_glyphs_apart_look_the_same_in_one_text_object() {
    let first = "/F1 30 Tf 1 0 0 1 20 300 Tm (AB) Tj";
    let second = "/F1 30 Tf 1 0 0 1 20 200 Tm (AB) Tj";
    for (state, second) in [
        ("/Half gs", second),
        ("/Half gs 4 Tr", second),
        ("/Half gs 2 Tr", second),
        ("/Half gs /Spot cs 0.7 scn", second),
        ("/Half gs", "/Opaque gs /F1 30 Tf 1 0 0 1 20 200 Tm (AB) Tj"),
        ("/Half gs", "/Tile cs /P1 scn /F1 30 Tf 1 0 0 1 20 200 Tm [(AB)] TJ"),
        ("/Half gs", "/Colour gs /F1 30 Tf 1 0 0 1 20 200 Tm (AB) Tj"),
        ("/Half gs", "/T3 30 Tf 1 0 0 1 20 200 Tm (AA) Tj"),
    ] {
        for for_press in [false, true] {
            let together = format!("{state} BT {first} {second} ET");
            let apart = format!("{state} q BT {first} ET Q q BT {second} ET Q");
            let [together, apart] =
                [together, apart].map(|content| drawn(&page(&content, 400, for_press)));
            assert!(together == apart, "{state} {second}, {for_press}");
        }
    }
    // Black at half its strength, in both lines; over its pattern too, which it knocks out.
    for state in ["", "/Tile cs /P2 scn 2 Tr 3 w"] {
        let content = format!("/Half gs 4 Tr BT {first} {state} {second} ET");
        let options = RenderOptions::with_dpi(72).as_raw();
        let picture = render_page(&page(&content, 400, false), 0, &options).expect("rendered");
        let darkest = |rows: std::ops::Range<usize>| {
            let pixels = picture.data.as_chunks::<4>().0;
            pixels[rows.start * 200..rows.end * 200]
                .iter()
                .min_by_key(|pixel| pixel[..3].iter().max())
                .copied()
        };
        assert_eq!(darkest(70..105), Some([127, 127, 127, 255]), "{state}");
        assert_eq!(darkest(170..205), Some([127, 127, 127, 255]), "{state}");
    }
}

/// A glyph replaces what its text object drew under it, however that was drawn: over a glyph
/// description, a pattern or a blend of colours, it looks as it does without them.
#[test]
fn test_a_glyph_knocks_out_what_is_no_outline() {
    let begin = "/Half gs BT 0 g /F1 30 Tf 1 0 0 1 150 350 Tm (A) Tj";
    let glyph = "/Half gs /DeviceGray cs 0 sc 0 Tr /F1 60 Tf 1 0 0 1 20 300 Tm (M) Tj ET";
    let alone = drawn(&page(&format!("{begin} {glyph}"), 400, false)).0;
    for under in [
        "/Tile cs /P2 scn",
        "1 0 0 rg /Colour gs",
        "1 0 0 rg /Flat 60 Tf",
    ] {
        let under = if under.contains("Tf") {
            format!("{under} 1 0 0 1 20 300 Tm (A) Tj")
        } else {
            format!("{under} /F1 60 Tf 1 0 0 1 20 300 Tm (M) Tj")
        };
        let over = drawn(&page(&format!("{begin} {under} {glyph}"), 400, false)).0;
        // Inside the stem of the letter, all of what was under it is gone.
        let at = |picture: &[u8]| {
            let (x, y) = (29 * 40 / 72, (400 - 320) * 40 / 72);
            let width = 200 * 40 / 72;
            picture[(y * width + x) * 4..][..4].to_vec()
        };
        assert_eq!(at(&over), at(&alone), "{under}");
    }
}

/// Glyphs that are only looked at, for the rows they can mark, take no dashes.
#[test]
fn test_looking_at_dashed_text_takes_no_dashes() {
    let taken = |state: &str| {
        let content = format!("{state} BT 1 Tr [1 1] 0 d /F1 40 Tf 20 300 Td (AB) Tj ET");
        let doc = page(&content, 400, false);
        let _dashes = crate::rendering::path_rasterizer::PageDashes::begin();
        let before = crate::rendering::path_rasterizer::dashes_left();
        render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).expect("rendered");
        before - crate::rendering::path_rasterizer::dashes_left()
    };
    let plain = taken("");
    assert!(plain > 100.0, "{plain}");
    assert_eq!(taken("/Over gs"), plain);
}

/// What a small paint costs follows its rows and not the page's.
#[test]
fn test_a_small_paint_copies_its_own_rows() {
    let paints = [
        "20 30 10 10 re f",
        "20 30 10 10 re S",
        "20 30 10 10 re B",
        "BT /F1 10 Tf 20 30 Td (A) Tj ET",
        "BT /F1 10 Tf 20 30 Td [(A)] TJ ET",
        "q 10 0 0 10 20 30 cm /Stencil Do Q",
    ];
    for state in ["/Masked gs", "/Over gs", "/Half gs", "/Multiply gs"] {
        for paint in paints {
            let copied = |height: u32| {
                let doc = page(&format!("0 1 0 0 k 0 1 0 0 K {state} {paint}"), height, true);
                crate::work::reset();
                render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).expect("rendered");
                crate::work::count(Work::PaintSnapshotBytes)
            };
            let (small, large) = (copied(400), copied(4_000));
            assert_eq!(small, large, "{paint} under {state}");
            assert!(small <= 3 * 40 * 200 * 4, "{paint} under {state}: {small}");
        }
    }
}

#[test]
fn test_a_backdrop_holds_the_rows_it_is_asked_for() {
    let mut page = Pixmap::new(3, 5).expect("a pixmap");
    for (at, byte) in page.data_mut().iter_mut().enumerate() {
        *byte = at as u8;
    }
    let before = page.data().to_vec();
    let backdrop = Backdrop::of(&page, (1.2, 2.5));
    assert_eq!(backdrop.pixels(), 3..9);
    assert_eq!(backdrop.byte_rows().collect::<Vec<_>>(), [12..24, 24..36]);
    assert_eq!((backdrop[12], &backdrop[24..28]), (12, &[24, 25, 26, 27][..]));
    assert_eq!(backdrop.touched_bounds(&page), None);

    page.data_mut()[12 + 4] = 0;
    page.data_mut()[24 + 11] = 0;
    assert_eq!(backdrop.touched_bounds(&page), Some([1, 1, 3, 3]));
    backdrop.restore(&mut page);
    assert_eq!(page.data(), before);
}

#[test]
fn test_rows_are_held_to_the_page() {
    for (rows, on_page) in [
        (ALL_ROWS, 0..10),
        (NO_ROWS, 10..10),
        ((-5.0, 3.1), 0..4),
        ((7.9, 50.0), 7..10),
        ((-9.0, -3.0), 0..0),
        ((20.0, 30.0), 10..10),
        ((f32::NAN, f32::NAN), 0..0),
    ] {
        assert_eq!(rows_on_page(rows, 10), on_page, "{rows:?}");
    }
}

/// A buffer stays for the next paint of its page, clear, and not for the next page.
#[test]
fn test_a_buffer_is_kept_for_its_page() {
    let address = |pixmap: &Pixmap| pixmap.data().as_ptr();
    {
        let _page = PageBuffersScope::begin();
        let mut first = clear_pixmap(8, 8).expect("a pixmap");
        let place = address(&first);
        first.data_mut()[2 * 32..4 * 32].fill(9);
        {
            let _inner = PageBuffersScope::begin();
        }
        give_back_pixmap(first, (2.0, 4.0));
        let again = clear_pixmap(8, 8).expect("a pixmap");
        assert_eq!(address(&again), place);
        assert!(again.data().iter().all(|&byte| byte == 0));
        give_back_pixmap(again, NO_ROWS);
        assert_eq!(clear_pixmap(4, 8).expect("a pixmap").width(), 4, "one of another size");
        give_back_mask(clear_mask(8, 8).expect("a mask"), ALL_ROWS);
    }
    KEPT.with_borrow(|kept| assert!(kept.pixmap.is_none() && kept.masks.is_empty()));
    give_back_mask(clear_mask(8, 8).expect("a mask"), ALL_ROWS);
    KEPT.with_borrow(|kept| assert!(kept.masks.is_empty(), "no page is being drawn"));
}
