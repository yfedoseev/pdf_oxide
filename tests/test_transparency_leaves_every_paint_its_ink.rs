//! The plates of a page that uses transparency are made another way than those
//! of an opaque page: its paints are composited together, ink by ink (§11.3.3,
//! §11.7.3). That way knew the ink of plain fills and strokes, and left out
//! text, stencils, images, `f*` and `B` without a word. Here each paint is
//! drawn on an opaque page and on pages that use transparency in several ways,
//! and its ink on the second follows from its ink on the first.

#![cfg(feature = "rendering")]

mod common;

use common::{build_pdf_from_objects, stream_body};
use pdf_oxide::rendering::render_separations;
use pdf_oxide::PdfDocument;

const SPOT: &str = "[/Separation /Spot /DeviceCMYK << /FunctionType 2 /Domain [0 1] \
     /C0 [0 0 0 0] /C1 [0 1 0 0] /N 1 >>]";
const STATES: &str = "/ExtGState << /Half << /ca 0.5 /CA 0.5 >> /Multiply << /BM /Multiply >> \
     /OverStroke << /OP true /op false >> /OverFill << /OP false /op true >> \
     /OverMultiply << /OP true /op true /OPM 0 /BM /Multiply >> \
     /Over << /OP true /op true /OPM 0 >> /OverNonzero << /OP true /op true /OPM 1 >> \
     /Masked << /SMask << /Type /Mask /S /Luminosity /G 9 0 R >> >> >>";
const PLACED: &str = "20 0 0 20 0 0 cm";
/// A level of ink is rounded once for the paint, and again for its alpha and
/// its group.
const ROUNDING: f32 = 2.0;

const COLOURS: [&str; 15] = [
    "",
    "0.5 g 0.5 G",
    "1 0 0 rg 1 0 0 RG",
    "0 0.3 0 0.7 k 0 0.3 0 0.7 K",
    "/Spot cs 0.8 scn /Spot CS 0.8 SCN",
    "/Icc cs 1 0 0 scn /Icc CS 1 0 0 SCN",
    "/Cyan cs 0.6 scn /Cyan CS 0.6 SCN",
    "/Inks cs 0.2 0.8 scn /Inks CS 0.2 0.8 SCN",
    "/Mixed cs 0.4 0.7 scn /Mixed CS 0.4 0.7 SCN",
    "/IccInks cs 0 0.3 0 0.7 scn /IccInks CS 0 0.3 0 0.7 SCN",
    "/Lab cs 50 60 40 scn /Lab CS 50 60 40 SCN",
    "/CalRgb cs 0.9 0.2 0.1 scn /CalRgb CS 0.9 0.2 0.1 SCN",
    "/CalGray cs 0.4 scn /CalGray CS 0.4 SCN",
    "/Chart cs 1 scn /Chart CS 1 SCN",
    "/Spot cs /Spot CS",
];

/// Paints that touch each pixel once, or are composited as if they did.
const PAINTS: [&str; 14] = [
    "0 0 20 20 re f",
    "0 0 20 20 re f*",
    "8 w 10 0 m 10 20 l S",
    "8 w 4 4 12 12 re B",
    "8 w 4 4 12 12 re b*",
    "BT /F 60 Tf -8 -8 Td (H) Tj ET",
    "BT /F 60 Tf -8 -8 Td [(H)] TJ ET",
    "BT /F 60 Tf 1 Tr 8 w -8 -8 Td (H) Tj ET",
    "BT /Drawn 20 Tf (a) Tj ET",
    "20 0 0 20 0 0 cm /Stencil Do",
    "/Form Do",
    "20 0 0 20 0 0 cm /Gray Do",
    "20 0 0 20 0 0 cm /Cmyk Do",
    "20 0 0 20 0 0 cm /Tint Do",
];

/// A page showing `content`. The form `/Group`, a transparency group, shows
/// `grouped`, and so does the isolated `/Isolated`; `states` are the graphics
/// states of the page. An annotation covers it, which is on none of its plates.
fn page(states: &str, content: &str, grouped: &str) -> PdfDocument {
    let image = |rest: &str, samples: &[u8]| {
        let head = "/Type /XObject /Subtype /Image /Width 1 /Height 1";
        stream_body(&format!("{head} {rest}"), samples)
    };
    let form = |rest: &str, content: &str| {
        let head = "/Type /XObject /Subtype /Form /BBox [0 0 20 20]";
        stream_body(&format!("{head} {rest}"), content.as_bytes())
    };
    let inverted = "<< /FunctionType 2 /Domain [0 1] /C0 [1] /C1 [0] /N 1 >>";
    let tile = |paint: u8, content: &str| {
        let head =
            "/PatternType 1 /TilingType 1 /BBox [0 0 5 5] /XStep 5 /YStep 5 /Resources << >>";
        stream_body(&format!("{head} /PaintType {paint}"), content.as_bytes())
    };
    let pdf = build_pdf_from_objects(&[
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 20 20] /Contents 4 0 R \
                 /Annots [25 0 R] /Resources << \
                 /ColorSpace << /Spot {SPOT} /Bare [/Pattern {SPOT}] \
                 /All [/Separation /All /DeviceGray {inverted}] \
                 /None [/Separation /None /DeviceGray {inverted}] /Cyan [/Separation /Cyan /DeviceGray {inverted}] \
                 /Inks [/DeviceN [/Magenta /Black] /DeviceGray 17 0 R] \
                 /Mixed [/DeviceN [/Yellow /Spot] /DeviceGray 17 0 R] /Icc [/ICCBased 6 0 R] \
                 /IccInks [/ICCBased 20 0 R] /Lab [/Lab << /WhitePoint [0.95 1 1.09] >>] \
                 /CalRgb [/CalRGB << /WhitePoint [0.95 1 1.09] >>] \
                 /CalGray [/CalGray << /WhitePoint [0.95 1 1.09] >>] \
                 /Chart [/Indexed /DeviceCMYK 1 <00000000 004D00B3>] >> \
                 /Shading << /Process << /ShadingType 2 /ColorSpace /DeviceGray /Coords [0 0 1 0] \
                 /Extend [true true] /Function << /FunctionType 2 /Domain [0 1] /C0 [0] /C1 [0] \
                 /N 1 >> >> /Tint << /ShadingType 2 /ColorSpace {SPOT} /Coords [0 0 1 0] \
                 /Extend [true true] /Function << /FunctionType 2 /Domain [0 1] /C0 [1] /C1 [1] \
                 /N 1 >> >> \
                 /Fade << /ShadingType 2 /ColorSpace {SPOT} /Coords [0 0 20 0] \
                 /Function << /FunctionType 2 /Domain [0 1] /C0 [0] /C1 [1] /N 1 >> >> \
                 /Two << /ShadingType 2 /ColorSpace /Mixed /Coords [0 0 20 0] \
                 /Function << /FunctionType 3 /Domain [0 1] /Bounds [] /Encode [0 1] /Functions [ \
                 << /FunctionType 2 /Domain [0 1] /C0 [1 0] /C1 [0 1] /N 1 >>] >> >> \
                 /Sampled << /ShadingType 2 /ColorSpace /Mixed /Coords [0 0 20 0] \
                 /Function 19 0 R >> /Inks << /ShadingType 2 /ColorSpace /DeviceCMYK /Coords [0 0 20 0] /Function << /FunctionType 2 /Domain [0 1] /C0 [1 0 0 0] /C1 [0 0 0 1] /N 1 >> >> >> \
                 /Pattern << /Cmyk << /PatternType 2 /Shading << /ShadingType 2 /ColorSpace /DeviceCMYK /Coords [0 0 20 0] /Function << /FunctionType 2 /Domain [0 1] /C0 [1 0 0 0] /C1 [0 0 0 1] /N 1 >> >> >> \
                 /Fade << /PatternType 2 /Shading << /ShadingType 2 /ColorSpace /Spot \
                 /Coords [0 0 20 0] /Function << /FunctionType 2 /Domain [0 1] /C0 [0] /C1 [1] \
                 /N 1 >> >> >> /Unlisted 31 0 R /Magenta 21 0 R /Black 13 0 R /Bare 14 0 R /Gradient << /PatternType 2 /Shading << \
                 /ShadingType 2 /ColorSpace /DeviceGray /Coords [0 0 1 0] /Extend [true true] \
                 /Function << /FunctionType 2 /Domain [0 1] /C0 [0] /C1 [0] /N 1 >> >> >> >> \
                 /Font << /F << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> \
                 /Drawn << /Type /Font /Subtype /Type3 /FontBBox [0 0 1 1] \
                 /FontMatrix [1 0 0 1 0 0] /CharProcs << /a 15 0 R /b 29 0 R >> /Encoding << \
                 /Differences [97 /a /b] >> /FirstChar 97 /LastChar 98 /Widths [1 1] >> >> \
                 /XObject << /Stencil 5 0 R /Form 7 0 R /Gray 8 0 R /Group 10 0 R /Isolated 18 0 R /Cmyk 11 0 R \
                 /Tint 12 0 R /Palette 16 0 R /Unseen 22 0 R /Inkwell 23 0 R /Knockout 24 0 R \
                 /Veiled 27 0 R /InGlyph 30 0 R >> {states} >> >>"
            )
            .into_bytes(),
        ),
        (4, 0, stream_body("", content.as_bytes())),
        (5, 0, image("/ImageMask true /BitsPerComponent 1", &[0])),
        // No profile that can be read: the colours are those of /DeviceRGB.
        (6, 0, stream_body("/N 3", b"")),
        (7, 0, form("", "0 0 20 20 re f")),
        (8, 0, image("/BitsPerComponent 8 /ColorSpace /DeviceGray", &[0])),
        (
            9,
            0,
            form("/Group << /S /Transparency /CS /DeviceGray >>", "0.5 g 0 0 20 20 re f"),
        ),
        (20, 0, stream_body("/N 4", b"")),
        (21, 0, tile(1, "0 1 0 0 k 0 0 5 5 re f")),
        (
            31,
            0,
            stream_body(
                "/PatternType 1 /PaintType 1 /TilingType 1 /BBox [0 0 5 5] /XStep 5 /YStep 5 \
                 /Resources << /XObject << /X 32 0 R >> >>",
                b"5 0 0 5 0 0 cm /X Do",
            ),
        ),
        (
            32,
            0,
            image(
                &format!(
                    "/BitsPerComponent 8 /ColorSpace [/Separation /Elsewhere /DeviceGray {inverted}]"
                ),
                &[255],
            ),
        ),
        (22, 0, image("/BitsPerComponent 8 /ColorSpace /None", &[200])),
        (
            23,
            0,
            image(
                "/BitsPerComponent 1 /ColorSpace [/Indexed /DeviceCMYK 0 <000000FF>] \
                 /Filter /CCITTFaxDecode /DecodeParms << /K 0 /Columns 1 /Rows 1 >>",
                &[0b0001_1100],
            ),
        ),
        (
            25,
            0,
            b"<< /Type /Annot /Subtype /Stamp /Rect [0 0 20 20] /F 4 /AP << /N 26 0 R >> >>".to_vec(),
        ),
        (26, 0, form("", "0 1 1 0 k 0 0 20 20 re f")),
        (27, 0, image("/BitsPerComponent 8 /ColorSpace /DeviceGray /SMask 28 0 R", &[0])),
        (28, 0, image("/BitsPerComponent 8 /ColorSpace /DeviceGray", &[128])),
        (29, 0, stream_body("", b"1 0 d0 /InGlyph Do")),
        (
            30,
            0,
            image(
                &format!(
                    "/BitsPerComponent 8 /ColorSpace [/Separation /Unlisted /DeviceGray {inverted}]"
                ),
                &[255],
            ),
        ),
        (24, 0, form("/Group << /S /Transparency /K true >>", grouped)),
        (10, 0, form("/Group << /S /Transparency >>", grouped)),
        (18, 0, form("/Group << /S /Transparency /I true >>", grouped)),
        (11, 0, image("/BitsPerComponent 8 /ColorSpace /DeviceCMYK", &[0, 77, 0, 179])),
        (12, 0, image("/BitsPerComponent 8 /ColorSpace /Spot", &[200])),
        (13, 0, tile(1, "0 g 0 0 5 5 re f")),
        (14, 0, tile(2, "0 0 5 5 re f")),
        (15, 0, stream_body("", b"1 0 0 0 1 1 d1 0 0 1 1 re f")),
        (
            16,
            0,
            image("/BitsPerComponent 8 /ColorSpace [/Indexed /DeviceGray 0 <00>]", &[0]),
        ),
        (19, 0, stream_body("/FunctionType 4 /Domain [0 1] /Range [0 1 0 1]", b"{ dup }")),
        (17, 0, stream_body("/FunctionType 4 /Domain [0 1 0 1] /Range [0 1]", b"{ add 1 exch sub }")),
    ]);
    PdfDocument::from_bytes(pdf).expect("the page is valid")
}

/// The ink of each pixel on the five plates of [`page`].
fn plates(states: &str, content: &str, grouped: &str) -> Vec<(String, Vec<u8>)> {
    render_separations(&page(states, content, grouped), 0, 72)
        .expect("the plates are made")
        .into_iter()
        .map(|plate| (plate.ink_name, plate.data))
        .collect()
}

/// The ink in the middle of each plate, plates without any left out.
fn middle(plates: &[(String, Vec<u8>)]) -> Vec<(&str, u8)> {
    plates
        .iter()
        .map(|(ink, data)| (ink.as_str(), data[10 * 20 + 10]))
        .filter(|&(_, level)| level > 0)
        .collect()
}

/// How a page uses transparency for the paint `shown`: the page's content, its
/// group's, and the share of the paint's own ink that is left.
fn ways(shown: &str) -> [(&'static str, String, &str, f32); 6] {
    [
        ("transparency elsewhere", format!("q /Half gs Q {shown}"), "", 1.0),
        ("alpha", format!("/Half gs {shown}"), "", 0.5),
        ("blend mode over bare paper", format!("/Multiply gs {shown}"), "", 1.0),
        ("soft mask", format!("/Masked gs {shown}"), "", 0.5),
        ("group with alpha", "/Half gs /Group Do".to_string(), shown, 0.5),
        ("group with a blend mode", "/Multiply gs /Group Do".to_string(), shown, 1.0),
    ]
}

#[test]
fn test_a_paint_has_the_same_ink_on_a_page_with_transparency() {
    for colour in COLOURS {
        for paint in PAINTS {
            let shown = format!("{colour} {paint}");
            let opaque = plates("", &shown, "");
            assert!(
                opaque
                    .iter()
                    .any(|(_, ink)| ink.iter().any(|&level| level > 0)),
                "`{shown}` inks an opaque page"
            );
            for (way, content, grouped, share) in ways(&shown) {
                let transparent = plates(STATES, &content, grouped);
                assert_eq!(opaque.len(), transparent.len(), "`{shown}`, {way}: the plates");
                for ((ink, own), (other, seen)) in opaque.iter().zip(&transparent) {
                    assert_eq!(ink, other, "`{shown}`, {way}: the order of the plates");
                    let off = own.iter().zip(seen).position(|(&a, &b)| {
                        (f32::from(a) * share - f32::from(b)).abs() > ROUNDING
                    });
                    assert_eq!(
                        off.map(|at| (at, own[at], seen[at])),
                        None,
                        "`{shown}`, {way}: (pixel, opaque, transparent) on {ink}"
                    );
                }
            }
        }
    }
}

#[test]
fn test_a_gradient_or_an_inline_image_has_its_ink_on_a_page_with_transparency() {
    let mut paints: Vec<(String, &str, u8)> = vec![
        ("/Process sh".to_string(), "Black", 255),
        ("/Tint sh".to_string(), "Spot", 255),
        (format!("{PLACED} BI /W 1 /H 1 /BPC 8 /CS /G ID \0 EI"), "Black", 255),
        (format!("/Spot cs 0.8 scn {PLACED} BI /W 1 /H 1 /IM true ID \0 EI"), "Spot", 204),
        (format!("{PLACED} /Palette Do"), "Black", 255),
    ];
    // §8.7.3.1, §8.7.4.1: a pattern paints fills, strokes, text and stencils.
    for (pattern, ink, level) in [
        ("/Pattern cs /Black scn /Pattern CS /Black SCN", "Black", 255),
        ("/Pattern cs /Gradient scn /Pattern CS /Gradient SCN", "Black", 255),
        ("/Bare cs 0.8 /Bare scn /Bare CS 0.8 /Bare SCN", "Spot", 204),
    ] {
        for paint in [
            "0 0 20 20 re f",
            "0 0 20 20 re f*",
            "8 w 10 0 m 10 20 l S",
            "8 w 4 4 12 12 re B",
            "BT /F 60 Tf 3 -8 Td (H) Tj ET",
            "BT /F 60 Tf 3 -8 Td [(H)] TJ ET",
            "20 0 0 20 0 0 cm /Stencil Do",
            "20 0 0 20 0 0 cm BI /W 1 /H 1 /IM true ID \0 EI",
        ] {
            paints.push((format!("{pattern} {paint}"), ink, level));
        }
    }
    for (shown, ink, level) in paints {
        for (way, content, grouped, share) in ways(&shown) {
            let laid = (f32::from(level) * share).round() as u8;
            assert_eq!(
                middle(&plates(STATES, &content, grouped)),
                [(ink, laid)],
                "`{shown}`, {way}"
            );
        }
    }
}

#[test]
fn test_an_opaque_paint_over_a_spot_takes_its_ink_away() {
    // §11.7.4.3, Table 149: under a paint that does not overprint, an ink that
    // is not the paint's own has a tint of 0.
    let spot = "/Spot cs 1 scn 0 0 20 20 re f";
    for (shown, inks) in [
        ("0 0 0 1 k 0 0 20 20 re f".to_string(), vec![("Black", 255)]),
        ("0 0 0 1 k BT /F 60 Tf 3 -8 Td (H) Tj ET".to_string(), vec![("Black", 255)]),
        (format!("{PLACED} /Gray Do"), vec![("Black", 255)]),
        (format!("{PLACED} /Cmyk Do"), vec![("Magenta", 77), ("Black", 179)]),
        (format!("{PLACED} /Tint Do"), vec![("Spot", 200)]),
        (format!("{PLACED} /Unseen Do"), vec![("Spot", 255)]),
        ("/Process sh".to_string(), vec![("Black", 255)]),
        (format!("{PLACED} BI /W 1 /H 1 /BPC 8 /CS /G ID \0 EI"), vec![("Black", 255)]),
        (format!("{PLACED} /Palette Do"), vec![("Black", 255)]),
        ("/Pattern cs /Black scn 0 0 20 20 re f".to_string(), vec![("Black", 255)]),
    ] {
        let transparent = plates(STATES, &format!("q /Half gs Q {spot} {shown}"), "");
        assert_eq!(middle(&transparent), inks, "`{shown}` with transparency");
        let opaque = plates("", &format!("{spot} {shown}"), "");
        assert_eq!(middle(&opaque), inks, "`{shown}` on a page without transparency");
    }
}

#[test]
fn test_all_and_none_reach_every_plate_and_no_plate() {
    // §8.6.6.4: /All marks every colorant, /None nothing at all.
    let under = "/Spot cs 0.4 scn 0 0 20 20 re f";
    for paint in [
        "0 0 20 20 re f",
        "0 0 20 20 re f*",
        "BT /F 60 Tf 3 -8 Td (H) Tj ET",
    ] {
        for (colour, inks) in [
            (
                "/All cs 0.8 scn",
                vec![
                    ("Cyan", 204),
                    ("Magenta", 204),
                    ("Yellow", 204),
                    ("Black", 204),
                    ("Spot", 204),
                    ("Unlisted", 204),
                ],
            ),
            ("/None cs 0.8 scn", vec![("Spot", 102)]),
            // §8.6.8: the tint is 1 until it is set.
            (
                "/All cs",
                vec![
                    ("Cyan", 255),
                    ("Magenta", 255),
                    ("Yellow", 255),
                    ("Black", 255),
                    ("Spot", 255),
                    ("Unlisted", 255),
                ],
            ),
            ("/None cs", vec![("Spot", 102)]),
            // It names every ink, so there is none that overprint would keep.
            ("/Over gs /All cs 0 scn", vec![]),
        ] {
            let shown = format!("{under} {colour} {paint}");
            assert_eq!(middle(&plates(STATES, &shown, "")), inks, "`{shown}` on an opaque page");
            let content = format!("q /Half gs Q {shown}");
            assert_eq!(middle(&plates(STATES, &content, "")), inks, "`{shown}` with transparency");
        }
    }
}

#[test]
fn test_two_paints_multiplied_add_their_ink() {
    // §11.3.5.2 in inks, of a half laid as 128 of 255: 1 - (1 - 0.502) * 0.5.
    let half_black = "0 0 0 0.5 k 0 0 20 20 re f";
    for over in [
        half_black,
        "0 0 0 0.5 k BT /F 60 Tf 3 -8 Td (H) Tj ET",
        "0 0 0 0.5 k 20 0 0 20 0 0 cm /Stencil Do",
        "0 0 0 0.5 k 0 0 20 20 re f*",
    ] {
        let content = format!("{half_black} /Multiply gs {over}");
        assert_eq!(middle(&plates(STATES, &content, "")), [("Black", 192)], "`{over}`");
    }
}

#[test]
fn test_overprint_keeps_the_same_inks_on_a_page_with_transparency() {
    // Tables 148 and 149: what an overprinting paint leaves of the inks under
    // it, here cyan, black and the spot colour.
    let under = "/Spot cs 0.4 scn 0 0 20 20 re f /Over gs 0.2 0 0 0.6 k 0 0 20 20 re f";
    for state in ["", "/Over gs", "/OverNonzero gs"] {
        for colour in COLOURS {
            for paint in PAINTS {
                let shown = format!("q {under} Q {state} {colour} {paint}");
                let opaque = plates(STATES, &shown, "");
                let transparent = plates(STATES, &format!("q /Half gs Q {shown}"), "");
                assert_eq!(middle(&opaque), middle(&transparent), "`{shown}`");
            }
        }
    }
}

#[test]
fn test_overprint_in_an_isolated_group_has_only_the_group_under_it() {
    // §11.4.5: nothing of the page is under the group, and as an object of the
    // page the group paints every ink (Table 149, last row).
    let cyan = "1 0 0 0 k 0 0 20 20 re f";
    let spot = "/Over gs /Spot cs 0.4 scn 0 0 20 20 re f";
    for (group, inks) in [
        ("/Group Do", vec![("Cyan", 255), ("Spot", 102)]),
        ("/Isolated Do", vec![("Spot", 102)]),
    ] {
        let content = format!("{cyan} {group}");
        assert_eq!(middle(&plates(STATES, &content, spot)), inks, "`{group}`");
        // A page that has to be composited for another reason agrees.
        let content = format!("q /Half gs Q {cyan} {group}");
        assert_eq!(middle(&plates(STATES, &content, spot)), inks, "`{group}`, composited");
    }
}

#[test]
fn test_overprint_in_a_knockout_group_keeps_what_is_under_the_group_alone() {
    // §11.4.6: an element is composited with the group's backdrop, so it keeps
    // the cyan of the page and not the black of the element before it.
    let cyan = "1 0 0 0 k 0 0 20 20 re f";
    let grouped = "/Over gs /Cyan cs 0.2 scn 0 0 20 20 re f /Spot cs 0.4 scn 0 0 20 20 re f";
    for before in ["", "q /Half gs Q"] {
        let content = format!("{before} {cyan} /Knockout Do");
        assert_eq!(
            middle(&plates(STATES, &content, grouped)),
            [("Cyan", 255), ("Spot", 102)],
            "`{content}`"
        );
    }
}

#[test]
fn test_an_element_of_a_knockout_group_takes_the_place_of_every_ink() {
    // The second element has the colour the page shows already, and still
    // leaves nothing of the first (§11.4.6).
    let grouped = "/Spot cs 1 scn 0 0 20 20 re f 1 0 0 0 k 0 0 20 20 re f";
    let content = "q /Half gs Q 1 0 0 0 k 0 0 20 20 re f /Knockout Do";
    assert_eq!(middle(&plates(STATES, content, grouped)), [("Cyan", 255)]);
}

#[test]
fn test_a_veiled_image_in_a_knockout_group_replaces_what_is_before_it() {
    // §11.4.6: the image is composited with what is under the group, by its
    // soft mask, and the element before it is gone where the image is.
    let grouped = "1 0 0 0 k 0 0 20 20 re f 20 0 0 20 0 0 cm /Veiled Do";
    // The page's resources end where its states do.
    let knockout_page = format!("{STATES} >> /Group << /S /Transparency /K true");
    for (states, content) in [
        (STATES, "/Knockout Do"),
        (STATES, "q /Half gs Q /Knockout Do"),
        // The page is a group too (§11.4.7).
        (&knockout_page, grouped),
    ] {
        assert_eq!(middle(&plates(states, content, grouped)), [("Black", 128)], "`{content}`");
    }
}

#[test]
fn test_each_side_of_a_gradient_overprints_by_its_own_parameter() {
    // Table 58: /OP is for strokes and /op for everything else.
    let cyan = "1 0 0 0 k 0 0 20 20 re f";
    let stroke = "/Pattern CS /Fade SCN 20 w 0 10 m 20 10 l S";
    let fill = "/Pattern cs /Fade scn 0 0 20 20 re f";
    let (alone, over) = (vec![("Spot", 134)], vec![("Cyan", 255), ("Spot", 134)]);
    for (state, paint, inks) in [
        ("OverStroke", stroke, &over),
        ("OverStroke", fill, &alone),
        ("OverFill", stroke, &alone),
        ("OverFill", fill, &over),
    ] {
        let content = format!("{cyan} /{state} gs {paint}");
        assert_eq!(&middle(&plates(STATES, &content, "")), inks, "`{content}`");
    }
}

#[test]
fn test_overprint_with_a_blend_mode_blends_every_ink_with_itself() {
    // §11.7.4.3: the paint is a group of all the inks, those it keeps from the
    // backdrop included, and the group is what is blended. Two layers of 0.4
    // multiplied are 1 - 0.6 * 0.6.
    let under = "/Spot cs 0.4 scn 0 0 20 20 re f /Over gs 0.4 0 0 0 k 0 0 20 20 re f";
    for (paint, inks) in [
        (
            "/Inks cs 0.2 0 scn 0 0 20 20 re f",
            [("Cyan", 163), ("Magenta", 51), ("Spot", 163)],
        ),
        (
            "/Inks cs 0.2 0 scn 20 0 0 20 0 0 cm /Stencil Do",
            [("Cyan", 163), ("Magenta", 51), ("Spot", 163)],
        ),
    ] {
        let content = format!("{under} /OverMultiply gs {paint}");
        assert_eq!(middle(&plates(STATES, &content, "")), inks, "`{content}`");
    }
    // A sampled image: 200 of 255 over 0.4 of the spot.
    let content = format!("{under} /OverMultiply gs {PLACED} /Tint Do");
    assert_eq!(middle(&plates(STATES, &content, "")), [("Cyan", 163), ("Spot", 222)]);
}

#[test]
fn test_a_paint_that_reaches_past_its_path_has_all_its_ink() {
    // Corners, caps, hairlines, dashes, and turned, flipped and slanted paints.
    for paint in [
        "1 w 20 M 0 2 m 18 4 l 0 6 l S",
        "4 w 2 J 5 5 m 5 12 l S",
        "6 w 1 J 10 10 m 10 10 l S",
        "0 w 2 3 m 17 9 l S",
        "0.05 w 2 3 m 17 9 l S",
        "3 w [2 3] 1 d 0 0 m 20 20 l S",
        "0.7 0.7 -0.7 0.7 10 0 cm 2 w 2 2 8 8 re S",
        "1 0 0 -1 0 20 cm 2 2 8 3 re f",
        "1 0 5 0.2 0 8 cm 8 w 0 0 m 1 6 l 2 0 l S",
        "BT /F 12 Tf 0.7 0.7 -0.7 0.7 8 2 Tm (Ag) Tj ET",
        "BT /F 12 Tf 1 0 0 -1 2 12 Tm [(A) -90 (g)] TJ ET",
        "BT /F 12 Tf 5 Ts 1 Tr 3 w 2 4 Td (Mj) Tj ET",
        "BT /Drawn 1 Tf 5 5 -5 5 9 4 Tm (a) Tj ET",
    ] {
        let shown = format!("0 0 0 1 k 0 0 0 1 K {paint}");
        let opaque = plates("", &shown, "");
        assert!(opaque[3].1.iter().any(|&level| level > 0), "`{paint}` inks the page");
        assert_eq!(plates(STATES, &format!("q /Half gs Q {shown}"), ""), opaque, "`{paint}`");
    }
}

#[test]
fn test_filled_and_stroked_text_is_one_object() {
    // §11.7.4.4: where the stroke covers the page, here all of it, nothing of
    // the fill is left, and an ink that is kept is blended once.
    let text = "2 Tr 60 w /F 60 Tf 3 -8 Td";
    for show in ["(H) Tj", "[(H)] TJ"] {
        let content = format!("/Half gs 1 0 0 0 k 0 0 0 1 K BT {text} {show} ET");
        assert_eq!(middle(&plates(STATES, &content, "")), [("Black", 128)], "`{content}`");
        let content = format!(
            "/Spot cs 0.4 scn 0 0 20 20 re f /OverMultiply gs 0 1 0 0 k 0 0 0 1 K \
             BT {text} {show} ET"
        );
        assert_eq!(
            middle(&plates(STATES, &content, "")),
            [("Black", 255), ("Spot", 163)],
            "`{content}`"
        );
    }
}

#[test]
fn test_an_image_that_only_a_glyph_draws_is_on_the_plate_of_its_ink() {
    let content = "q /Half gs Q 1 0 0 0 k 0 0 20 20 re f BT /Drawn 20 Tf (b) Tj ET";
    assert_eq!(middle(&plates(STATES, content, "")), [("Unlisted", 255)]);
}

#[test]
fn test_an_image_in_an_ink_without_a_plate_shows_as_its_alternate_colour() {
    // §8.6.6.4. The ink is named in the cell of a pattern alone, where none is
    // looked for.
    for before in ["", "q /Half gs Q"] {
        let content =
            format!("{before} 1 0 0 0 k 0 0 20 20 re f /Pattern cs /Unlisted scn 0 0 20 20 re f");
        assert_eq!(middle(&plates(STATES, &content, "")), [("Black", 255)], "`{before}`");
    }
}

#[test]
fn test_a_gradient_of_inks_is_laid_with_the_tint_of_each_pixel() {
    // From the left edge to the right a tint runs from 0 to 1, or back.
    let rising: Vec<u8> = (0..20)
        .map(|x| ((x as f32 + 0.5) / 20.0 * 255.0).round() as u8)
        .collect();
    let falling: Vec<u8> = rising.iter().map(|tint| 255 - tint).collect();
    let bare = vec![0; 20];
    let of_the_spot = [("Spot", &rising)];
    let of_two = [("Yellow", &falling), ("Spot", &rising)];
    let of_the_process = [("Cyan", &falling), ("Black", &rising)];
    let filled = |pattern: &str| format!("/Pattern cs /{pattern} scn 0 0 20 20 re f");
    for (content, inks) in [
        ("/Fade sh".to_string(), &of_the_spot[..]),
        ("/Two sh".to_string(), &of_two[..]),
        ("/Inks sh".to_string(), &of_the_process[..]),
        (filled("Fade"), &of_the_spot[..]),
        (filled("Cmyk"), &of_the_process[..]),
    ] {
        for (ink, data) in plates(STATES, &content, "") {
            let expected = inks
                .iter()
                .find(|(name, _)| *name == ink)
                .map_or(&bare, |(_, tints)| tints);
            let row = &data[10 * 20..][..20];
            let off = (0..20).find(|&x| f32::from(row[x].abs_diff(expected[x])) > ROUNDING);
            assert_eq!(off, None, "`{content}`, {ink}: {row:?}, not {expected:?}");
        }
    }
}

#[test]
fn test_an_ink_that_only_a_gradient_names_has_its_plate() {
    let gradient = "<< /ShadingType 2 /ColorSpace [/Separation /Varnish /DeviceGray \
         << /FunctionType 2 /Domain [0 1] /C0 [1] /C1 [0] /N 1 >>] /Coords [0 0 1 0] \
         /Extend [true true] /Function << /FunctionType 2 /Domain [0 1] /C0 [0.6] /C1 [0.6] \
         /N 1 >> >>";
    for content in [
        "/Own sh",
        "/Pattern cs /Own scn 0 0 20 20 re f",
        "/Pattern CS /Own SCN 20 w 10 0 m 10 20 l S",
    ] {
        let pdf = build_pdf_from_objects(&[
            (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
            (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
            (
                3,
                0,
                format!(
                    "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 20 20] /Contents 4 0 R \
                     /Resources << /Shading << /Own {gradient} >> \
                     /Pattern << /Own << /PatternType 2 /Shading {gradient} >> >> >> >>"
                )
                .into_bytes(),
            ),
            (4, 0, stream_body("", content.as_bytes())),
        ]);
        let doc = PdfDocument::from_bytes(pdf).expect("the page is valid");
        let plates: Vec<_> = render_separations(&doc, 0, 72)
            .expect("the plates are made")
            .into_iter()
            .map(|plate| (plate.ink_name, plate.data))
            .collect();
        assert_eq!(plates.len(), 5, "`{content}`");
        assert_eq!(middle(&plates), [("Varnish", 153)], "`{content}`");
    }
}

#[test]
fn test_a_paint_whose_inks_are_not_told_apart_is_reported() {
    let in_font = "Font 'Unknown' is Type 3 - may require special glyph name mapping";
    let not_apart = |what: &str| {
        format!(
            "{what} is on the process plates in the colours it shows; the inks it is given in \
             are not told apart"
        )
    };
    let in_pattern = not_apart("a pattern");
    let in_palette = not_apart("image 'Inkwell'");
    let filled = |pattern: &str| format!("/Pattern cs /{pattern} scn 0 0 20 20 re f");
    for (content, expected) in [
        (filled("Magenta"), vec![in_font, &in_pattern]),
        (filled("Black"), vec![in_font]),
        (filled("Cmyk"), vec![in_font]),
        ("/Inkwell Do".to_string(), vec![in_font, &in_palette]),
        ("/Palette Do".to_string(), vec![in_font]),
        // Clipped away, it leaves nothing to tell apart.
        ("30 30 5 5 re W n /Cmyk Do".to_string(), vec![in_font]),
        ("/Sampled sh /Fade sh /Two sh /Inks sh".to_string(), vec![in_font]),
    ] {
        let doc = page(STATES, &content, "");
        render_separations(&doc, 0, 72).expect("the plates are made");
        let warnings = doc.structured_warnings();
        let messages: Vec<_> = warnings.iter().map(|w| w.message.as_str()).collect();
        assert_eq!(messages, expected, "`{content}`");
    }
}
