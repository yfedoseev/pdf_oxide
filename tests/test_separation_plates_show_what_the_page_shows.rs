//! The plates of a page carry the ink of everything the page shows, and of
//! nothing it hides.
//!
//! Each case is a 100 × 100 pt page, separated at one pixel per point.
//!
//! - ISO 32000-1:2008 Table 60: `b` is `h B` and `b*` is `h B*`: the subpath is
//!   closed before it is stroked, so its last side is stroked too.
//! - §8.11.3.2: what a hidden layer paints leaves no ink, `s` like `S`; nor
//!   does an XObject whose own `/OC` hides it (§8.11.3.3).
//! - `render_separations` skips the plates of inks the page does not use. An
//!   RGB or gray image (§10.3.3, §10.3.4), a stencil mask in the initial black
//!   (Table 52) and a form named like another form use theirs.
//! - What the plates cannot carry is reported, not left out in silence.
#![cfg(feature = "rendering")]

mod common;

use common::{build_pdf_from_objects, stream_body};
use pdf_oxide::rendering::{render_page, render_separation, render_separations, RenderOptions};
use pdf_oxide::PdfDocument;

const HIDDEN: &str = "6 0 R";

/// A page with `content` and `resources`; `extra` objects are numbered from 7.
/// Object 5 is the colour space of the ink `Spot`, 6 a layer that is off.
fn page(content: &str, resources: &str, extra: &[Vec<u8>]) -> PdfDocument {
    PdfDocument::from_bytes(page_bytes(content, resources, extra)).unwrap()
}

fn page_bytes(content: &str, resources: &str, extra: &[Vec<u8>]) -> Vec<u8> {
    let spaces = if resources.contains("/ColorSpace <<") {
        ""
    } else {
        "/ColorSpace << /Spot 5 0 R >>"
    };
    let mut objects = vec![
        (
            1,
            0,
            format!(
                "<< /Type /Catalog /Pages 2 0 R /OCProperties << /OCGs [{HIDDEN}] \
                 /D << /OFF [{HIDDEN}] >> >> >>"
            )
            .into_bytes(),
        ),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
                 /Resources << {spaces} /Properties << /Hidden {HIDDEN} >> {resources} >> >>"
            )
            .into_bytes(),
        ),
        (4, 0, stream_body("", content.as_bytes())),
        (
            5,
            0,
            b"[/Separation /Spot /DeviceCMYK << /FunctionType 2 /Domain [0 1] \
              /C0 [0 0 0 0] /C1 [0 1 0 0] /N 1 >>]"
                .to_vec(),
        ),
        (6, 0, b"<< /Type /OCG /Name (Hidden) >>".to_vec()),
    ];
    for (id, body) in (7..).zip(extra) {
        objects.push((id, 0, body.clone()));
    }
    build_pdf_from_objects(&objects)
}

/// What `doc` has reported, in order.
fn messages(doc: &PdfDocument) -> Vec<String> {
    let warnings = doc.structured_warnings().into_iter();
    warnings.map(|warning| warning.message).collect()
}

/// The ink at (`x`, `y`), in points from the lower left corner, of the plate
/// `ink` made with all the others.
fn ink_at(doc: &PdfDocument, ink: &str, (x, y): (usize, usize)) -> u8 {
    let plates = render_separations(doc, 0, 72).unwrap();
    let plate = plates.iter().find(|p| p.ink_name == ink).unwrap();
    assert_eq!((plate.width, plate.height), (100, 100));
    let one_by_one = render_separation(doc, 0, ink, 72).unwrap();
    assert_eq!(plate.data, one_by_one.data, "the plate made alone is the same");
    plate.data[(99 - y) * 100 + x]
}

#[test]
fn test_closing_fill_and_stroke_operators_stroke_the_closing_side() {
    // Three sides of a square filled in the spot ink; the fourth, from (20, 80)
    // down to (20, 20), is the closing one. The stroke is 10 wide, in black.
    let square = "/Spot cs 1 scn 0 0 0 1 K 10 w 20 20 m 80 20 l 80 80 l 20 80 l";
    for (operator, closes) in [("B", false), ("B*", false), ("b", true), ("b*", true)] {
        let doc = page(&format!("{square} {operator}"), "", &[]);
        assert_eq!(ink_at(&doc, "Black", (50, 17)), 255, "`{operator}` strokes the first side");
        let closing_side = if closes { 255 } else { 0 };
        assert_eq!(ink_at(&doc, "Black", (17, 50)), closing_side, "`{operator}`");
        assert_eq!(ink_at(&doc, "Spot", (50, 50)), 255, "`{operator}` fills");
    }
}

#[test]
fn test_no_path_in_a_hidden_layer_leaves_ink() {
    let path = "/Spot cs /Spot CS 1 scn 1 SCN 10 w 20 20 m 80 20 l 80 80 l";
    for operator in ["S", "s", "f", "f*", "B", "B*", "b", "b*"] {
        let shown = page(&format!("{path} {operator}"), "", &[]);
        let ink: u32 = [(50, 20), (60, 40)]
            .map(|at| u32::from(ink_at(&shown, "Spot", at)))
            .iter()
            .sum();
        assert!(ink > 0, "`{operator}` paints when it is shown");

        let hidden = page(&format!("/OC /Hidden BDC {path} {operator} EMC"), "", &[]);
        let plate = render_separation(&hidden, 0, "Spot", 72).unwrap();
        assert!(plate.data.iter().all(|&v| v == 0), "`{operator}` in a hidden layer");
    }
}

#[test]
fn test_an_xobject_in_a_hidden_layer_leaves_no_ink() {
    let form = |oc: &str| {
        let entries = format!("/Type /XObject /Subtype /Form /BBox [0 0 100 100] {oc}");
        stream_body(&entries, b"/Spot cs 1 scn 20 20 60 60 re f")
    };
    let image = |oc: &str| {
        let entries = format!(
            "/Type /XObject /Subtype /Image /Width 1 /Height 1 /BitsPerComponent 8 \
             /ColorSpace 5 0 R {oc}"
        );
        stream_body(&entries, &[255])
    };
    let content = "q 100 0 0 100 0 0 cm /X Do Q";
    let hidden = format!("/OC {HIDDEN}");
    let resources = "/XObject << /X 7 0 R >>";
    // The form is drawn at its own size.
    let form_content = "/X Do";
    for (kind, content, xobject) in [
        ("form", form_content, &form as &dyn Fn(&str) -> Vec<u8>),
        ("image", content, &image),
    ] {
        let shown = page(content, resources, &[xobject("")]);
        assert_eq!(ink_at(&shown, "Spot", (50, 50)), 255, "a shown {kind}");
        let hidden = page(content, resources, &[xobject(&hidden)]);
        assert_eq!(ink_at(&hidden, "Spot", (50, 50)), 0, "a hidden {kind}");
    }
}

#[test]
fn test_a_page_of_one_gray_or_rgb_image_has_process_ink() {
    for (space, samples) in [("/DeviceGray", vec![0]), ("/DeviceRGB", vec![0, 0, 0])] {
        let entries = format!(
            "/Type /XObject /Subtype /Image /Width 1 /Height 1 /BitsPerComponent 8 \
             /ColorSpace {space}"
        );
        let image = stream_body(&entries, &samples);
        let doc = page("100 0 0 100 0 0 cm /X Do", "/XObject << /X 7 0 R >>", &[image]);
        assert!(ink_at(&doc, "Black", (50, 50)) >= 243, "a black {space} image");
    }
}

/// The same image as a JPEG, as most photographs are stored.
#[test]
fn test_a_page_of_one_gray_or_rgb_jpeg_has_process_ink() {
    use jpeg_encoder::{ColorType, Encoder};
    for (space, kind, samples) in [
        ("/DeviceGray", ColorType::Luma, vec![0; 64]),
        ("/DeviceRGB", ColorType::Rgb, vec![0; 192]),
    ] {
        for (decode, is_black) in [("", true), ("/Decode [1 0 1 0 1 0]", false)] {
            let decode = if space == "/DeviceGray" {
                decode.replace("1 0 1 0 1 0", "1 0")
            } else {
                decode.to_string()
            };
            let mut jpeg = Vec::new();
            Encoder::new(&mut jpeg, 100)
                .encode(&samples, 8, 8, kind)
                .unwrap();
            let entries = format!(
                "/Type /XObject /Subtype /Image /Width 8 /Height 8 /BitsPerComponent 8 \
                 /ColorSpace {space} /Filter /DCTDecode {decode}"
            );
            let image = stream_body(&entries, &jpeg);
            let content = "0 0 9 9 re f 100 0 0 100 0 0 cm /X Do";
            let doc = page(content, "/XObject << /X 7 0 R >>", &[image]);
            let ink = ink_at(&doc, "Black", (50, 50));
            assert!(if is_black { ink >= 243 } else { ink <= 12 }, "{space} {decode}: {ink}");
        }
    }
}

/// Samples the JPEG does not carry are not painted: what is under the image
/// stays, whatever a sample of 0 or 255 means there.
#[test]
fn test_what_a_jpeg_lacks_leaves_the_plate_as_it_was() {
    use jpeg_encoder::{ColorType, Encoder};
    for (kind, components, sample, space, decode, plate) in [
        (ColorType::Rgb, 3, 0, "/DeviceRGB", "", "Black"),
        (ColorType::Luma, 1, 0, "/DeviceGray", "", "Black"),
        (ColorType::Luma, 1, 255, "/DeviceGray", "/Decode [1 0]", "Black"),
        (ColorType::Luma, 1, 255, "5 0 R", "", "Spot"),
        (ColorType::Luma, 1, 0, "5 0 R", "/Decode [1 0]", "Spot"),
        // The encoder writes the complement, which is the ink.
        (ColorType::Cmyk, 4, 0, "/DeviceCMYK", "", "Black"),
    ] {
        let mut jpeg = Vec::new();
        let samples = vec![sample; 64 * components];
        Encoder::new(&mut jpeg, 100)
            .encode(&samples, 8, 8, kind)
            .unwrap();
        let entries = format!(
            "/Type /XObject /Subtype /Image /Width 16 /Height 16 /BitsPerComponent 8 \
             /ColorSpace {space} /Filter /DCTDecode {decode}"
        );
        // Under the image is a layer of 40% of the ink.
        let ink = match plate {
            "Black" => "0 0 0 0.4 k",
            _ => "/Spot cs 0.4 scn",
        };
        let content = format!("{ink} 0 0 100 100 re f 100 0 0 100 0 0 cm /X Do");
        let image = stream_body(&entries, &jpeg);
        let doc = page(&content, "/XObject << /X 7 0 R >>", &[image]);
        let of = |at| ink_at(&doc, plate, at);
        assert!(of((25, 75)) >= 243, "{space} {decode}: {}", of((25, 75)));
        for lacking in [(75, 75), (25, 25), (75, 25)] {
            assert_eq!(of(lacking), 102, "{space} {decode} at {lacking:?}");
        }
    }
}

/// A JPEG of four components has the tints of four inks, not a colour.
#[test]
fn test_a_jpeg_of_four_inks_inks_their_plates() {
    use jpeg_encoder::{ColorType, Encoder};
    let doc_of = |inks: &str, count: usize| {
        let mut jpeg = Vec::new();
        // The encoder writes the complement: 255, 191, 127, 0.
        Encoder::new(&mut jpeg, 100)
            .encode(&[0, 64, 128, 255].repeat(64), 8, 8, ColorType::Cmyk)
            .unwrap();
        let domain = "0 1 ".repeat(count);
        let tint = stream_body(
            &format!("/FunctionType 4 /Domain [{domain}] /Range [0 1 0 1 0 1 0 1]"),
            format!("{{ {} 0 0 0 0 }}", "pop ".repeat(count)).as_bytes(),
        );
        let image = stream_body(
            &format!(
                "/Type /XObject /Subtype /Image /Width 8 /Height 8 /BitsPerComponent 8 \
                 /ColorSpace [/DeviceN [{inks}] /DeviceCMYK 8 0 R] /Filter /DCTDecode"
            ),
            &jpeg,
        );
        let content = "100 0 0 100 0 0 cm /X Do";
        page(content, "/XObject << /X 7 0 R >>", &[image, tint])
    };
    let four = doc_of("/One /Two /Three /Four", 4);
    for (ink, tint) in [("One", 255), ("Two", 191), ("Three", 127), ("Four", 0)] {
        let found = ink_at(&four, ink, (50, 50));
        assert!(found.abs_diff(tint) <= 2, "{ink}: {found}, not {tint}");
    }
    let three = doc_of("/One /Two /Three", 3);
    render_separations(&three, 0, 72).unwrap();
    let told = "image 'X' left off the separation plates: its JPEG has 4 component(s)";
    assert_eq!(messages(&three), [told]);
}

/// An image whose colour space cannot be read is left off the plates; what
/// else the page shows is on them.
#[test]
fn test_an_image_whose_colour_space_cannot_be_read_fails_no_plate() {
    let image = stream_body(
        "/Type /XObject /Subtype /Image /Width 1 /Height 1 /BitsPerComponent 8 /ColorSpace 8 0 R",
        &[0],
    );
    let content = "0 0 0 1 k 0 0 50 100 re f /Spot cs 1 scn 0 0 50 100 re f \
                   50 0 0 100 50 0 cm /X Do";
    let resources = "/XObject << /X 7 0 R >>";
    let bytes = page_bytes(content, resources, &[image, b"/DeviceGray".to_vec()]);
    let bytes = without_object(bytes, 8);
    let doc = PdfDocument::from_bytes(bytes.clone()).unwrap();
    assert_eq!(ink_at(&doc, "Spot", (25, 50)), 255);
    assert_eq!(ink_at(&doc, "Black", (75, 50)), 0);

    let doc = PdfDocument::from_bytes(bytes).unwrap();
    render_separations(&doc, 0, 72).unwrap();
    let told =
        "Skipping unrenderable image XObject 'X': Failed to parse object at byte 0: Invalid \
                object number in header: %PDF-1.7";
    assert_eq!(messages(&doc), [told]);
}

/// `pdf` with object `id` listed where the file has none.
fn without_object(mut pdf: Vec<u8>, id: usize) -> Vec<u8> {
    let find = |pdf: &[u8], what: &str| {
        let found = pdf.windows(what.len()).position(|w| w == what.as_bytes());
        found.unwrap()
    };
    let start = find(&pdf, &format!("\n{id} 0 obj")) + 1;
    let end = start + find(&pdf[start..], "endobj") + 6;
    pdf[start..end].fill(b' ');
    let table = find(&pdf, "0000000000 65535 f ");
    pdf[table + 20 * id..][..10].fill(b'0');
    pdf
}

/// The one component of a JPEG in a `/Separation` space is the tint, read
/// through `/Decode`. One of three components has no tint, and is reported.
#[test]
fn test_a_jpeg_in_a_spot_colour_inks_its_plate() {
    use jpeg_encoder::{ColorType, Encoder};
    let doc_of = |sample: u8, kind: ColorType, space: &str, decode: &str| {
        let mut jpeg = Vec::new();
        let components = if kind == ColorType::Rgb { 3 } else { 1 };
        let samples = vec![sample; 64 * components];
        Encoder::new(&mut jpeg, 100)
            .encode(&samples, 8, 8, kind)
            .unwrap();
        let entries = format!(
            "/Type /XObject /Subtype /Image /Width 8 /Height 8 /BitsPerComponent 8 \
             /ColorSpace {space} /Filter /DCTDecode {decode}"
        );
        let image = stream_body(&entries, &jpeg);
        page("100 0 0 100 0 0 cm /X Do", "/XObject << /X 7 0 R >>", &[image])
    };
    for (sample, decode, tint) in [
        (255, "", 255),
        (0, "", 0),
        (102, "", 102),
        (255, "/Decode [1 0]", 0),
        (102, "/Decode [1 0]", 153),
    ] {
        let ink = ink_at(&doc_of(sample, ColorType::Luma, "5 0 R", decode), "Spot", (50, 50));
        assert!(ink.abs_diff(tint) <= 2, "{sample} {decode}: {ink} is not {tint}");
    }
    for (kind, space, told) in [
        (
            ColorType::Rgb,
            "5 0 R",
            "image 'X' left off the separation plates: its JPEG has 3 component(s)",
        ),
        (
            ColorType::Rgb,
            "/DeviceCMYK",
            "image 'X' left off the separation plates: its JPEG has 3 component(s)",
        ),
    ] {
        let doc = doc_of(255, kind, space, "");
        render_separations(&doc, 0, 72).unwrap();
        assert_eq!(messages(&doc), [told], "{space}");
        for plate in ["Spot", "Black", "Cyan"] {
            assert_eq!(ink_at(&doc, plate, (50, 50)), 0, "{plate} of {space}");
        }
    }
}

/// Table 52: until a colour is set, both are black in DeviceGray. Setting one
/// leaves the other, and `Q` brings the initial one back.
#[test]
fn test_what_is_painted_in_the_initial_colour_is_black_ink() {
    let square = "20 20 60 60 re";
    for (content, at) in [
        (format!("{square} f"), (50, 50)),
        (format!("{square} f*"), (50, 50)),
        (format!("10 w {square} S"), (20, 50)),
        (format!("10 w {square} s"), (20, 50)),
        (format!("/Spot cs 1 scn 10 w {square} B"), (17, 50)),
        (format!("/Spot CS 1 SCN 10 w {square} b*"), (50, 50)),
        (format!("q /Spot cs 1 scn Q {square} f"), (50, 50)),
    ] {
        let doc = page(&content, "", &[]);
        assert_eq!(ink_at(&doc, "Black", at), 255, "{content}");
    }
    let spot_alone = page(&format!("/Spot cs 1 scn {square} f"), "", &[]);
    assert_eq!(ink_at(&spot_alone, "Black", (50, 50)), 0);
}

#[test]
fn test_a_stencil_mask_in_the_initial_colour_is_black_ink() {
    let mask = stream_body(
        "/Type /XObject /Subtype /Image /ImageMask true /Width 1 /Height 1 /BitsPerComponent 1",
        &[0],
    );
    let doc = page("100 0 0 100 0 0 cm /X Do", "/XObject << /X 7 0 R >>", &[mask]);
    assert_eq!(ink_at(&doc, "Black", (50, 50)), 255);
}

#[test]
fn test_forms_of_the_same_name_in_different_resources_each_bring_their_inks() {
    // The page's /X draws, as its own /X, a form in the spot ink.
    let form = |resources: &str, content: &str| {
        let entries = format!(
            "/Type /XObject /Subtype /Form /BBox [0 0 100 100] /Resources << {resources} >>"
        );
        stream_body(&entries, content.as_bytes())
    };
    let outer = form("/XObject << /X 8 0 R >>", "/X Do");
    let inner = form("/ColorSpace << /Spot 5 0 R >>", "/Spot cs 1 scn 20 20 60 60 re f");
    let doc = page("/X Do", "/XObject << /X 7 0 R >>", &[outer, inner]);
    assert_eq!(ink_at(&doc, "Spot", (50, 50)), 255);
}

/// A shading in gray, black throughout, and an image in the black of a palette
/// and one in that of `/Lab`: what the resources of a page or a glyph hold.
const NOT_IN_INKS: &str = "/XObject << /X 7 0 R /Lab 8 0 R >> \
     /Pattern << /P << /PatternType 2 /Shading << /ShadingType 2 /ColorSpace /DeviceGray \
     /Coords [0 0 100 0] /Extend [true true] \
     /Function << /FunctionType 2 /Domain [0 1] /C0 [0] /C1 [0] /N 1 >> >> >> >> \
     /Shading << /Sh << /ShadingType 2 /ColorSpace /DeviceGray /Coords [0 0 100 0] \
     /Extend [true true] /Function << /FunctionType 2 /Domain [0 1] /C0 [0] /C1 [0] \
     /N 1 >> >> >>";

fn images_not_in_inks() -> Vec<Vec<u8>> {
    let image = |space: &str, samples: &[u8]| {
        let entries = format!(
            "/Type /XObject /Subtype /Image /Width 1 /Height 1 /BitsPerComponent 8 \
             /ColorSpace {space}"
        );
        stream_body(&entries, samples)
    };
    vec![
        image("[/Indexed /DeviceCMYK 0 <000000FF>]", &[0]),
        image(
            "[/Lab << /WhitePoint [0.96 1 0.82] /Range [-128 127 -128 127] >>]",
            &[0, 128, 128],
        ),
    ]
}

#[test]
fn test_a_gradient_a_pattern_and_an_image_of_any_space_are_on_the_plates() {
    let placed = "100 0 0 100 0 0 cm";
    for content in [
        "/Sh sh".to_string(),
        "/Pattern cs /P scn 0 0 100 100 re f".to_string(),
        format!("{placed} BI /W 1 /H 1 /BPC 8 /CS /G ID \0 EI"),
        format!("{placed} /X Do"),
        format!("{placed} /Lab Do"),
    ] {
        let doc = page(&content, NOT_IN_INKS, &images_not_in_inks());
        let inks = ["Cyan", "Magenta", "Yellow", "Black", "Spot"];
        let found = inks.map(|ink| ink_at(&doc, ink, (50, 50)));
        assert_eq!(found, [0, 0, 0, 255, 0], "`{content}`");
    }
}

/// §8.6.6.3: a sample of an Indexed image is the number of a colour of the
/// palette, given in the inks of its base space.
#[test]
fn test_an_image_with_a_palette_has_the_inks_of_its_entries() {
    let spot = "[/Separation /Spot /DeviceCMYK << /FunctionType 2 /Domain [0 1] \
         /C0 [0 0 0 0] /C1 [0 1 0 0] /N 1 >>]";
    let cmyk = "[/Indexed /DeviceCMYK 3 <00000000 FF000000 00330066 000000FF>]";
    let (paper, cyan, brown, black) =
        ([0; 5], [255, 0, 0, 0, 0], [0, 51, 0, 102, 0], [0, 0, 0, 255, 0]);
    // The page's left and right half, and what each shows.
    for (space, entries, samples, expected) in [
        (cmyk.to_string(), "/BitsPerComponent 8", vec![1, 2], [cyan, brown]),
        (cmyk.to_string(), "/BitsPerComponent 4", vec![0x32], [black, brown]),
        (cmyk.to_string(), "/BitsPerComponent 2", vec![0b0111_0000], [cyan, black]),
        (cmyk.to_string(), "/BitsPerComponent 1", vec![0b0100_0000], [paper, cyan]),
        // An index past the last colour is that colour.
        (cmyk.to_string(), "/BitsPerComponent 8", vec![0, 200], [paper, black]),
        // §8.9.5.2: /Decode gives indices, so this one counts from the end.
        (
            cmyk.to_string(),
            "/BitsPerComponent 2 /Decode [3 0]",
            vec![0b0010_0000],
            [black, cyan],
        ),
        (
            format!("[/Indexed {spot} 1 <3399>]"),
            "/BitsPerComponent 8",
            vec![0, 1],
            [[0, 0, 0, 0, 51], [0, 0, 0, 0, 153]],
        ),
        (
            "[/Indexed /DeviceGray 1 <00FF>]".to_string(),
            "/BitsPerComponent 8",
            vec![0, 1],
            [black, paper],
        ),
        // §8.9.6.4: a colour key is a range of indices.
        (cmyk.to_string(), "/BitsPerComponent 8 /Mask [1 1]", vec![1, 3], [paper, black]),
    ] {
        let image = stream_body(
            &format!(
                "/Type /XObject /Subtype /Image /Width 2 /Height 1 /ColorSpace {space} {entries}"
            ),
            &samples,
        );
        // Drawn on an opaque page, and on one that is composited.
        for before in ["", "/Half gs"] {
            let content = format!("q {before} Q 100 0 0 100 0 0 cm /X Do");
            let resources = "/XObject << /X 7 0 R >> /ExtGState << /Half << /ca 0.5 >> >>";
            let doc = page(&content, resources, std::slice::from_ref(&image));
            let found = [20, 80].map(|x| {
                ["Cyan", "Magenta", "Yellow", "Black", "Spot"].map(|ink| ink_at(&doc, ink, (x, 50)))
            });
            assert_eq!(found, expected, "{space} {entries} {samples:?} {before}");
            assert!(messages(&doc).is_empty(), "{:?}", messages(&doc));
        }
    }
}

/// A palette of as many inks as a colour may have (Annex C, Table C.1) takes a byte for
/// each of them and each sample.
#[test]
fn test_a_palette_too_large_to_look_up_is_reported() {
    let names = "/Spot ".repeat(32);
    let entry = "00".repeat(32);
    let space = format!(
        "[/Indexed [/DeviceN [{names}] /DeviceGray << /FunctionType 4 /Domain [{}] \
         /Range [0 1] >>] 0 <{entry}>]",
        "0 1 ".repeat(32)
    );
    let image = stream_body(
        &format!(
            "/Type /XObject /Subtype /Image /Width 3000 /Height 3000 /BitsPerComponent 1 \
             /ColorSpace {space}"
        ),
        &vec![0; 1_125_000],
    );
    let doc = page("100 0 0 100 0 0 cm /X Do", "/XObject << /X 7 0 R >>", &[image]);
    render_separations(&doc, 0, 72).expect("the plates are made");
    assert_eq!(
        messages(&doc),
        [
            "image 'X' left off the separation plates: Image error: the colours of a palette: a \
             3000x3000 image of 32-byte samples is over the 268435456-byte decode limit"
        ]
    );
}

/// A Type 3 glyph is not looked into before its page is drawn, so what it
/// shows in a way the plates of an opaque page do not take is told.
#[test]
fn test_what_the_plates_leave_out_is_reported() {
    for (content, what) in [
        ("/Sh sh", "a shading (`sh`) is not drawn on the separation plates"),
        (
            "BI /W 1 /H 1 /BPC 8 /CS /Lab ID \0\0\0 EI",
            "Skipping image XObject '(inline)' on separation plates: its colour space is not \
             separated",
        ),
        (
            "/Pattern cs /P scn 0 0 50 50 re f",
            "a paint in a pattern or in a colour space that cannot be read (`Pattern`) is not \
             drawn on the separation plates",
        ),
        (
            "/Lab Do",
            "Skipping image XObject 'Lab' on separation plates: its colour space is not separated",
        ),
    ] {
        let glyph = stream_body("", format!("1 0 d0 {content}").as_bytes());
        let font = format!(
            "/Font << /F << /Type /Font /Subtype /Type3 /FontBBox [0 0 100 100] \
             /FontMatrix [1 0 0 1 0 0] /CharProcs << /a 9 0 R >> /Encoding << \
             /Differences [97 /a] >> /FirstChar 97 /LastChar 97 /Widths [1] \
             /Resources << {NOT_IN_INKS} >> >> >>"
        );
        let mut extra = images_not_in_inks();
        extra.push(glyph);
        let doc = page("BT /F 1 Tf (a) Tj ET", &font, &extra);
        render_separations(&doc, 0, 72).unwrap();
        let in_font = "Font 'Unknown' is Type 3 - may require special glyph name mapping";
        assert_eq!(messages(&doc), [in_font, what], "`{content}`");
    }
    let plain = page("0 0 50 50 re f", "", &[]);
    render_separations(&plain, 0, 72).unwrap();
    assert!(plain.structured_warnings().is_empty());
}

/// §8.9.6.2: a stencil mask marks the page where its samples are 0 and leaves
/// it alone elsewhere, so what lies below shows through on every plate.
#[test]
fn test_a_stencil_inks_a_plate_only_where_it_marks() {
    // Rows `01` and `10`: marked at the upper left and the lower right.
    let stencil = stream_body(
        "/Type /XObject /Subtype /Image /ImageMask true /Width 2 /Height 2 /BitsPerComponent 1",
        &[0b0100_0000, 0b1000_0000],
    );
    let (marked, bare) = ([(10, 90), (45, 55), (90, 10)], [(90, 90), (55, 55), (10, 10)]);
    for (below, paint, ink, at_marks, elsewhere) in [
        ("", "", "Black", 255, 0),
        ("", "0.4 g", "Black", 153, 0),
        ("", "/Spot cs 1 scn", "Spot", 255, 0),
        ("0.8 g 0 0 100 100 re f", "0 g", "Black", 255, 51),
    ] {
        let content = format!("{below} {paint} 100 0 0 100 0 0 cm /X Do");
        let doc = page(&content, "/XObject << /X 7 0 R >>", std::slice::from_ref(&stencil));
        for (places, expected) in [(marked, at_marks), (bare, elsewhere)] {
            for at in places {
                assert_eq!(ink_at(&doc, ink, at), expected, "`{content}` {ink} {at:?}");
            }
        }
    }
}

/// What one document's plates leave out is that document's to tell, whichever
/// document is asked first.
#[test]
fn test_what_the_plates_leave_out_is_told_by_their_own_document() {
    let damaged =
        stream_body("/Type /XObject /Subtype /Image /ImageMask true /Width 9 /Height 9", &[0]);
    let separated = page("/X Do", "/XObject << /X 7 0 R >>", &[damaged]);
    let other = page("0 0 50 50 re f", "", &[]);
    render_separations(&separated, 0, 72).unwrap();
    assert!(other.structured_warnings().is_empty());
    let told = "Skipping image mask 'X': 9x9 needs 18 bytes, the stream carries 1";
    assert_eq!(messages(&separated), [told]);
}

#[test]
fn test_an_image_of_a_depth_that_does_not_exist_is_reported() {
    // §8.9.5: a component has 1, 2, 4, 8 or 16 bits.
    let damaged = stream_body(
        "/Type /XObject /Subtype /Image /Width 2 /Height 2 /BitsPerComponent 3 \
         /ColorSpace /DeviceCMYK",
        &[0xFF; 6],
    );
    let doc = page("0 0 9 9 re f /X Do", "/XObject << /X 7 0 R >>", &[damaged]);
    render_separations(&doc, 0, 72).unwrap();
    let told = "Skipping image XObject 'X' on separation plates: BitsPerComponent=3 is not one \
                §8.9.5 allows";
    assert_eq!(messages(&doc), [told]);
}

/// A stencil that cannot be read is left off the plates and named.
#[test]
fn test_a_stencil_the_plates_cannot_carry_is_reported() {
    let stencil = |entries: &str, data: &[u8]| {
        let entries = format!("/Type /XObject /Subtype /Image /ImageMask true {entries}");
        stream_body(&entries, data)
    };
    for (told, xobject) in [
        (
            "Skipping image mask 'X': Image error: ImageMask missing /Width",
            stencil("/Height 1", &[0]),
        ),
        (
            "Skipping image mask 'X': BitsPerComponent=8 out of spec (§8.9.6.2 mandates 1-bpc)",
            stencil("/Width 1 /Height 1 /BitsPerComponent 8", &[0]),
        ),
        (
            "Skipping image mask 'X': 9x9 needs 18 bytes, the stream carries 1",
            stencil("/Width 9 /Height 9", &[0]),
        ),
    ] {
        let doc = page("0 0 9 9 re f /X Do", "/XObject << /X 7 0 R >>", &[xobject]);
        render_separations(&doc, 0, 72).unwrap();
        assert_eq!(messages(&doc), [told]);
    }
}

/// §8.6.6.4, §8.6.6.5: a colour names its inks; `/All` is every plate and
/// `/None` no ink.
#[test]
fn test_an_image_brings_the_inks_its_colour_space_names() {
    let tint = "<< /FunctionType 4 /Domain [0 1 0 1] /Range [0 1 0 1 0 1 0 1] \
         /Length 12 >>\nstream\n{pop 0 0 0}  \nendstream";
    let of_one = "<< /FunctionType 2 /Domain [0 1] /C0 [0 0 0 0] /C1 [1 1 1 1] /N 1 >>";
    let process = ["Black", "Cyan", "Magenta", "Yellow"];
    for (space, samples, expected) in [
        ("[/DeviceN [/Orange /None] /DeviceCMYK 8 0 R]".to_string(), 2, vec!["Orange"]),
        (format!("[/Separation /All /DeviceCMYK {of_one}]"), 1, process.to_vec()),
    ] {
        let entries = format!(
            "/Type /XObject /Subtype /Image /Width 1 /Height 1 /BitsPerComponent 8 \
             /ColorSpace {space}"
        );
        let image = stream_body(&entries, &vec![255; samples]);
        let extra = [image, tint.as_bytes().to_vec()];
        let doc = page("100 0 0 100 0 0 cm /X Do", "/XObject << /X 7 0 R >>", &extra);
        let plates = render_separations(&doc, 0, 72).unwrap();
        let inked = plates.iter().filter(|p| p.data.contains(&255));
        let mut inks: Vec<_> = inked.map(|p| p.ink_name.as_str()).collect();
        inks.sort_unstable();
        let warnings = doc.structured_warnings();
        assert_eq!(inks, expected, "{space}: {warnings:?}");
    }
}

/// A colour in an ICCBased space of gray or RGB is process ink, as the same
/// colour in the device space is (§8.6.5.5, §10.3.4): filled, stroked, both.
#[test]
fn test_paths_in_an_icc_based_colour_have_process_ink() {
    let profile = |n: usize| stream_body(&format!("/N {n}"), b"no profile");
    let extra = [profile(3), profile(1)];
    let icc = "/ColorSpace << /Rgb [/ICCBased 7 0 R] /Gray [/ICCBased 8 0 R] >>";
    let backdrop = "0 0 0 1 k 0 0 100 100 re f";
    let path = "10 w 20 20 m 80 20 l 80 80 l 20 80 l";
    let plates = |content: &str| {
        let content = format!("{backdrop} {content}");
        let doc = page(&content, icc, &extra);
        let plates = render_separations(&doc, 0, 72).unwrap();
        assert!(messages(&doc).is_empty(), "{:?}", messages(&doc));
        let of = |ink: &str| {
            plates
                .iter()
                .find(|p| p.ink_name == ink)
                .unwrap()
                .data
                .clone()
        };
        ["Cyan", "Magenta", "Yellow", "Black"].map(of)
    };
    for operator in ["f", "f*", "S", "s", "B", "B*", "b", "b*"] {
        let rgb = plates(&format!("1 0 0 rg 0 0 1 RG {path} {operator}"));
        let icc = "/Rgb cs /Rgb CS 1 0 0 scn 0 0 1 SCN";
        assert!(plates(&format!("{icc} {path} {operator}")) == rgb, "RGB `{operator}`");
        let backdrop_only = plates("");
        assert!(rgb != backdrop_only, "`{operator}` paints");

        let gray = plates(&format!("0.5 0.5 0.5 rg 0.2 0.2 0.2 RG {path} {operator}"));
        let icc = "/Gray cs /Gray CS 0.5 scn 0.2 SCN";
        assert!(plates(&format!("{icc} {path} {operator}")) == gray, "gray `{operator}`");
    }
}

/// A line in a spot colour has the width, caps, joins and dashes (§8.4.3) of
/// the same line in black.
#[test]
fn test_a_line_in_a_spot_colour_is_drawn_as_the_same_line_in_black() {
    let line = "20 20 m 80 20 l 50 80 l";
    for style in [
        "10 w",
        "0 w",
        "10 w 1 J",
        "10 w 1 j",
        "10 w 1 M",
        "4 w [9 7] 3 d",
    ] {
        let plate = |colour: &str, ink: &str| {
            let doc = page(&format!("{colour} {style} {line} S"), "", &[]);
            render_separation(&doc, 0, ink, 72).unwrap().data
        };
        let black = plate("0 0 0 1 K", "Black");
        assert!(black.iter().any(|&v| v > 0), "`{style}`");
        assert!(plate("/Spot CS 1 SCN", "Spot") == black, "`{style}`");
    }
}

/// An image's own mask hides it on the plates as on the page (Table 89):
/// `/SMask` by degrees, a stencil or a colour key wholly. The plate keeps what
/// is under it, 40% of the ink.
#[test]
fn test_what_the_mask_of_an_image_hides_leaves_no_ink() {
    let mask = |entries: &str, data: &[u8]| {
        let entries = format!("/Type /XObject /Subtype /Image {entries}");
        stream_body(&entries, data)
    };
    let soft = |samples: &[u8]| {
        let entries = format!(
            "/Width {} /Height 1 /BitsPerComponent 8 /ColorSpace /DeviceGray",
            samples.len()
        );
        mask(&entries, samples)
    };
    let stencil = |decode: &str| {
        let entries = format!("/ImageMask true /Width 2 /Height 1 /BitsPerComponent 1 {decode}");
        mask(&entries, &[0b0100_0000])
    };
    let none = soft(&[0, 0]);
    // The image is full ink on the left and on the right.
    for (space, samples, ink) in [
        ("/DeviceGray", vec![0, 0], "Black"),
        ("/DeviceCMYK", vec![0, 0, 0, 255, 0, 0, 0, 255], "Black"),
        ("5 0 R", vec![255, 255], "Spot"),
    ] {
        for (entry, masks, left, right) in [
            ("", [none.clone(), none.clone()], 255, 255),
            ("/Mask 7 0 R", [stencil(""), none.clone()], 255, 102),
            ("/Mask 7 0 R", [stencil("/Decode [1 0]"), none.clone()], 102, 255),
            ("/SMask 7 0 R", [soft(&[0, 255]), none.clone()], 102, 255),
            ("/SMask 7 0 R", [soft(&[51]), none.clone()], 133, 133),
            // Table 89: the soft mask is the one that counts.
            (
                "/SMask 7 0 R /Mask 8 0 R",
                [soft(&[255, 0]), stencil("/Decode [1 0]")],
                255,
                102,
            ),
        ] {
            let entries =
                format!("/Width 2 /Height 1 /BitsPerComponent 8 /ColorSpace {space} {entry}");
            let [first, second] = masks;
            let extra = [first, second, mask(&entries, &samples)];
            let under = if ink == "Spot" {
                "/Spot cs 0.4 scn"
            } else {
                "0 0 0 0.4 k"
            };
            let content = format!("{under} 0 0 100 100 re f 100 0 0 100 0 0 cm /X Do");
            let doc = page(&content, "/XObject << /X 9 0 R >>", &extra);
            let found = [ink_at(&doc, ink, (20, 50)), ink_at(&doc, ink, (80, 50))];
            let near = |found: u8, expected: u8| found.abs_diff(expected) <= 1;
            assert!(
                near(found[0], left) && near(found[1], right),
                "{space} {entry}: {found:?}, not {:?}",
                [left, right]
            );
        }
    }
}

/// §8.9.6.4: the samples a colour key names are not painted, in an image of
/// device samples, of ink tints and of the same as a JPEG.
#[test]
fn test_the_colour_key_of_an_image_leaves_no_ink() {
    use jpeg_encoder::{ColorType, Encoder};
    // Two blocks of 8 by 8: 50 and 200.
    let samples = [[50; 8], [200; 8]].concat().repeat(8);
    let mut jpeg = Vec::new();
    Encoder::new(&mut jpeg, 100)
        .encode(&samples, 16, 8, ColorType::Luma)
        .unwrap();
    for (space, ink, left) in [("/DeviceGray", "Black", 205), ("5 0 R", "Spot", 50)] {
        for (filter, data) in [("", &samples), ("/Filter /DCTDecode", &jpeg)] {
            let entries = format!(
                "/Type /XObject /Subtype /Image /Width 16 /Height 8 /BitsPerComponent 8 \
                 /ColorSpace {space} /Mask [190 210] {filter}"
            );
            let image = stream_body(&entries, data);
            let doc = page("100 0 0 100 0 0 cm /X Do", "/XObject << /X 7 0 R >>", &[image]);
            let found = ink_at(&doc, ink, (20, 50));
            assert!(found.abs_diff(left) <= 1, "{space} {filter}: {found}, not {left}");
            assert_eq!(ink_at(&doc, ink, (80, 50)), 0, "{space} {filter}");
        }
    }
}

/// A mask finer than its image keeps its detail (§8.9.6.3), and one that
/// cannot be read is told, the image being painted whole.
#[test]
fn test_a_finer_or_unreadable_mask_of_an_image() {
    let doc_of = |entry: &str, mask: Vec<u8>| {
        let entries = format!(
            "/Type /XObject /Subtype /Image /Width 1 /Height 1 /BitsPerComponent 8 \
             /ColorSpace /DeviceGray {entry}"
        );
        let image = stream_body(&entries, &[0]);
        page("100 0 0 100 0 0 cm /X Do", "/XObject << /X 7 0 R >>", &[image, mask])
    };
    let stencil = stream_body(
        "/Type /XObject /Subtype /Image /ImageMask true /Width 4 /Height 1 /BitsPerComponent 1",
        &[0b0101_0000],
    );
    let doc = doc_of("/Mask 8 0 R", stencil);
    let row = [12, 37, 62, 87].map(|x| ink_at(&doc, "Black", (x, 50)));
    assert_eq!(row, [255, 0, 255, 0]);

    let doc = doc_of("/SMask 8 0 R", b"<< /No /Image >>".to_vec());
    render_separations(&doc, 0, 72).unwrap();
    let told = "an image's mask cannot be read; the separation plates take the whole image";
    assert_eq!(messages(&doc), [told]);
    assert_eq!(ink_at(&doc, "Black", (50, 50)), 255);

    let matte = stream_body(
        "/Type /XObject /Subtype /Image /Width 1 /Height 1 /BitsPerComponent 8 \
         /ColorSpace /DeviceGray /Matte [0]",
        &[255],
    );
    let doc = doc_of("/SMask 8 0 R", matte);
    render_separations(&doc, 0, 72).unwrap();
    let told = "an image's soft mask /Matte is not undone on the separation plates (ISO \
                32000-1:2008 Table 146); its ink keeps the matte pre-blend";
    assert_eq!(messages(&doc), [told]);
}

/// A fax-coded image is decoded before it is separated (§7.4.6): four pixels
/// of white, then four of black, or the other way with `/BlackIs1` or
/// `/Decode`.
#[test]
fn test_a_fax_coded_image_inks_its_plate() {
    for (space, ink, white, black) in [("/DeviceGray", "Black", 0, 255), ("5 0 R", "Spot", 255, 0)]
    {
        for (parms, decode, swapped) in [
            ("", "", false),
            ("/BlackIs1 true", "", true),
            ("", "/Decode [1 0]", true),
            ("/BlackIs1 true", "/Decode [1 0]", false),
        ] {
            let entries = format!(
                "/Type /XObject /Subtype /Image /Width 8 /Height 1 /BitsPerComponent 1 \
                 /ColorSpace {space} /Filter /CCITTFaxDecode {decode} \
                 /DecodeParms << /K 0 /Columns 8 /Rows 1 {parms} >>"
            );
            // T.4: `1011` is four of white, `011` four of black.
            let image = stream_body(&entries, &[0b1011_0110]);
            let doc = page("100 0 0 100 0 0 cm /X Do", "/XObject << /X 7 0 R >>", &[image]);
            let found = [ink_at(&doc, ink, (20, 50)), ink_at(&doc, ink, (80, 50))];
            let expected = if swapped {
                [black, white]
            } else {
                [white, black]
            };
            assert_eq!(found, expected, "{space} {parms} {decode}");
            assert!(messages(&doc).is_empty());
        }
    }
}

/// A stencil is read through its filter before it marks anything (§8.9.6.2,
/// §7.4.6, §7.4.9): each of these is marked on its left half. White clears the
/// black below it, on a page that is composited as on one that is not.
#[test]
fn test_a_compressed_stencil_marks_the_plates_as_its_samples_say() {
    let fax = |entries: &str| {
        let entries = format!(
            "/Type /XObject /Subtype /Image /ImageMask true /Width 8 /Height 1 \
             /Filter /CCITTFaxDecode {entries}"
        );
        // T.4: `1011` is four of white, `011` four of black.
        stream_body(&entries, &[0b1011_0110])
    };
    let jpx = stream_body(
        "/Type /XObject /Subtype /Image /ImageMask true /Width 16 /Height 16 /Filter /JPXDecode",
        include_bytes!("fixtures/jpx/mask_1bit.jp2"),
    );
    let stencils = [
        fax("/Decode [1 0] /DecodeParms << /K 0 /Columns 8 /Rows 1 >>"),
        fax("/DecodeParms << /K 0 /Columns 8 /Rows 1 /BlackIs1 true >>"),
        jpx,
    ];
    let resources = "/XObject << /X 7 0 R >> /ExtGState << /Half << /ca 0.5 >> >>";
    for (n, stencil) in stencils.iter().enumerate() {
        for route in ["", "q /Half gs Q"] {
            let show = "100 0 0 100 0 0 cm /X Do";
            for (paint, marked, bare) in [
                ("0 g", 255, 0),
                ("0 g 0 0 100 100 re f 1 1 1 rg", 0, 255),
                ("0 g 0 0 100 100 re f /Spot cs 0 scn", 0, 255),
            ] {
                let content = format!("{route} {paint} {show}");
                let doc = page(&content, resources, std::slice::from_ref(stencil));
                let found = [(20, 50), (80, 50)].map(|at| ink_at(&doc, "Black", at));
                assert_eq!(found, [marked, bare], "stencil {n}: `{content}`");
                assert!(messages(&doc).is_empty(), "{:?}", messages(&doc));
            }
        }
    }
}

fn plate(doc: &PdfDocument, ink: &str) -> Vec<u8> {
    let plates = render_separations(doc, 0, 72).unwrap();
    plates.into_iter().find(|p| p.ink_name == ink).unwrap().data
}

const FACES: [&str; 2] = ["Courier", "Helvetica"];

fn font(face: &str) -> String {
    format!("<< /Type /Font /Subtype /Type1 /BaseFont /{face} >>")
}

/// §7.8.3: the text of a form is shown in the font its own resources name,
/// whatever font of that name the page has, or none; and in the page's font
/// where they name none.
#[test]
fn test_the_text_of_a_form_is_in_the_forms_own_font() {
    let text = "BT /F 40 Tf 5 40 Td (mi) Tj ET";
    let [courier, helvetica] = FACES.map(|face| {
        let fonts = format!("/Font << /F {} >>", font(face));
        plate(&page(text, &fonts, &[]), "Black")
    });
    assert_ne!(courier, helvetica);

    for (of_the_page, of_the_form, expected) in [
        ("", "Courier", &courier),
        ("Helvetica", "Courier", &courier),
        ("Courier", "Helvetica", &helvetica),
        ("Courier", "", &courier),
    ] {
        let fonts = |face: &str| match face {
            "" => String::new(),
            face => format!("/Font << /F {} >>", font(face)),
        };
        let form = stream_body(
            &format!(
                "/Type /XObject /Subtype /Form /BBox [0 0 100 100] /Resources << {} >>",
                fonts(of_the_form)
            ),
            text.as_bytes(),
        );
        let resources = format!("/XObject << /X 7 0 R >> {}", fonts(of_the_page));
        let doc = page("/X Do", &resources, &[form]);
        assert!(plate(&doc, "Black") == *expected, "{of_the_page:?}, {of_the_form:?}");

        // Text after the form is in the page's font again.
        if !of_the_page.is_empty() {
            let empty = stream_body(
                &format!(
                    "/Type /XObject /Subtype /Form /BBox [0 0 100 100] /Resources << {} >>",
                    fonts(of_the_form)
                ),
                b"",
            );
            let doc = page(&format!("/X Do {text}"), &resources, &[empty]);
            let after = if of_the_page == "Courier" {
                &courier
            } else {
                &helvetica
            };
            assert!(plate(&doc, "Black") == *after, "{of_the_page:?} after a form");
        }
    }
}

/// §8.10.1: a form starts in the graphics state in force at its `Do`, not only
/// in its colours: the same page as with the content written in its place.
#[test]
fn test_a_form_starts_in_the_state_it_is_invoked_in() {
    let fonts = format!("/Font << /F {} >>", font("Courier"));
    for (state, content) in [
        ("8 w 1 J [12 14] 3 d 0 0 1 0 K", "20 50 m 80 50 l S"),
        ("6 w 1 j", "20 20 m 80 20 l 50 80 l s"),
        ("BT /F 30 Tf 50 Tz 4 Tc 5 Ts 1 Tr ET 2 w", "BT 5 40 Td (mi) Tj ET"),
        ("/Spot cs 0.6 scn", "20 20 60 60 re f"),
    ] {
        let written = page(&format!("{state} {content}"), &fonts, &[]);
        let form =
            stream_body("/Type /XObject /Subtype /Form /BBox [0 0 100 100]", content.as_bytes());
        let resources = format!("/XObject << /X 7 0 R >> {fonts}");
        let invoked = page(&format!("{state} /X Do"), &resources, &[form]);
        let [written, invoked] =
            [written, invoked].map(|doc| render_separations(&doc, 0, 72).unwrap());
        assert_eq!(written.len(), invoked.len());
        assert!(written.iter().any(|p| p.data.iter().any(|&v| v > 0)));
        for (a, b) in written.iter().zip(&invoked) {
            assert_eq!(a.ink_name, b.ink_name);
            assert!(a.data == b.data, "`{state}`: {}", a.ink_name);
        }
    }
}

/// Table 58: the `/Font` of a graphics state sets the font and its size as `Tf`
/// does; a transfer function (`/TR`, §10.4) is not applied, and that is told.
#[test]
fn test_the_font_and_the_transfer_function_of_a_graphics_state() {
    let named = |face: &str| format!("/Font << /F {} >>", font(face));
    let expected = plate(&page("BT /F 40 Tf 5 40 Td (mi) Tj ET", &named("Courier"), &[]), "Black");
    let resources = format!("{} /ExtGState << /G << /Font [7 0 R 40] >> >>", named("Helvetica"));
    let extra = [font("Courier").into_bytes()];
    let doc = page("BT /F 12 Tf /G gs 5 40 Td (mi) Tj ET", &resources, &extra);
    assert!(plate(&doc, "Black") == expected);
    assert!(messages(&doc).is_empty());

    let inverted = "/FunctionType 2 /Domain [0 1] /C0 [1] /C1 [0] /N 1";
    for (transfer, told) in [
        (format!("<< {inverted} >>"), true),
        ("/Identity".to_string(), false),
        ("/Default".to_string(), false),
    ] {
        let resources = format!("/ExtGState << /G << /TR2 {transfer} >> >>");
        let doc = page("/G gs /G gs 0.4 g 0 0 100 100 re f", &resources, &[]);
        assert!(plate(&doc, "Black").iter().all(|&ink| ink == 153));
        let expected: &[&str] = if told {
            &["a transfer function (`/TR`) is not applied on the separation plates"]
        } else {
            &[]
        };
        assert_eq!(messages(&doc), expected, "{transfer}");
    }
}

/// Table 66: `/N` is required; a profile that lacks it is read by the space it
/// names as its `/Alternate`, and is no colour space when it names none.
#[test]
fn test_a_profile_without_its_number_of_components() {
    for (alternate, colour, expected) in [
        ("/DeviceCMYK", "0 0 0 1", 255),
        ("/DeviceGray", "0.4", 153),
        ("[/DeviceCMYK]", "0 0 0 1", 255),
        ("8 0 R", "0 0 0 1", 255),
        ("", "0 0 0 1", 0),
    ] {
        let entries = match alternate {
            "" => String::new(),
            name => format!("/Alternate {name}"),
        };
        let resources = "/ColorSpace << /P [/ICCBased 7 0 R] >>";
        let content = format!("/P cs {colour} scn 0 0 100 100 re f");
        let doc = page(&content, resources, &[stream_body(&entries, b""), b"/DeviceCMYK".to_vec()]);
        assert_eq!(ink_at(&doc, "Black", (50, 50)), expected, "{alternate}");
    }
}

/// What the page shows, pixel by pixel.
fn shown(doc: &PdfDocument) -> Vec<u8> {
    render_page(doc, 0, &RenderOptions::with_dpi(72).as_raw())
        .unwrap()
        .data
}

fn form_with(resources: &str, content: &str) -> Vec<u8> {
    let entries =
        format!("/Type /XObject /Subtype /Form /BBox [0 0 100 100] /Resources << {resources} >>");
    stream_body(&entries, content.as_bytes())
}

/// A Type 3 font whose `m` and `i` are the glyph description `glyph`.
fn drawn_font(resources: &str, glyph: usize) -> Vec<u8> {
    format!(
        "<< /Type /Font /Subtype /Type3 /FontBBox [0 0 1000 1000] \
         /FontMatrix [0.001 0 0 0.001 0 0] /FirstChar 105 /LastChar 109 \
         /Widths [600 600 600 600 600] /Resources << {resources} >> \
         /Encoding << /Type /Encoding /Differences [105 /i 109 /m] >> \
         /CharProcs << /i {glyph} 0 R /m {glyph} 0 R >> >>"
    )
    .into_bytes()
}

const MI: &str = "5 40 Td (mi) Tj ET";

/// §8.10.1: the font in force at a `Do` is part of the state the form starts
/// in, and stays that font when the form gives its name to another; `Tf` in
/// the form sets the form's own.
#[test]
fn test_the_font_in_force_stays_when_a_form_gives_its_name_to_another() {
    let fonts = |object: usize| format!("/Font << /F {object} 0 R >>");
    let extra = |form: Vec<u8>| {
        [
            font("Helvetica").into_bytes(),
            font("Courier").into_bytes(),
            drawn_font("", 10),
            stream_body("", b"600 0 d0 100 0 400 700 re f"),
            form,
        ]
    };
    let written = |object: usize| {
        page(&format!("BT /F 40 Tf {MI}"), &fonts(object), &extra(form_with("", "")))
    };
    let faces = [7, 8, 9].map(|object| shown(&written(object)));
    assert!(faces[0] != faces[1] && faces[1] != faces[2] && faces[0] != faces[2]);

    for of_the_page in [7, 8, 9] {
        for of_the_form in [7, 8, 9] {
            for (text, object) in [
                (format!("BT {MI}"), of_the_page),
                (format!("BT /F 40 Tf {MI}"), of_the_form),
            ] {
                let form = form_with(&fonts(of_the_form), &text);
                let resources = format!("/XObject << /X 11 0 R >> {}", fonts(of_the_page));
                let doc = page("BT /F 40 Tf ET /X Do", &resources, &extra(form));
                let case = format!("{of_the_page} on the page, {of_the_form} in the form, {text}");
                assert!(shown(&doc) == shown(&written(object)), "page: {case}");
                assert!(plate(&doc, "Black") == plate(&written(object), "Black"), "plate: {case}");
            }
        }
    }
}

/// A form without the font it names takes that of the form around it, not one
/// of that name on the page, whether either is a Type 3 font or not.
#[test]
fn test_a_form_in_a_form_takes_the_font_of_the_form_around_it() {
    let fonts = |object: usize| format!("/Font << /F {object} 0 R >>");
    let text = format!("BT /F 40 Tf {MI}");
    let objects = |around: usize| {
        [
            font("Courier").into_bytes(),
            drawn_font("", 9),
            stream_body("", b"600 0 d0 100 0 400 700 re f"),
            form_with(&format!("/XObject << /Y 11 0 R >> {}", fonts(around)), "/Y Do"),
            form_with("", &text),
        ]
    };
    for (of_the_page, around) in [(7, 8), (8, 7)] {
        let expected = plate(&page(&text, &fonts(around), &objects(around)), "Black");
        assert!(expected.iter().any(|&ink| ink > 0));
        let resources = format!("/XObject << /X 10 0 R >> {}", fonts(of_the_page));
        let doc = page("/X Do", &resources, &objects(around));
        assert!(plate(&doc, "Black") == expected, "{of_the_page} on the page, {around} around");
    }
}

/// Table 58: the `/Font` of a graphics state may be a Type 3 font.
#[test]
fn test_a_drawn_font_set_by_a_graphics_state() {
    let objects = [
        drawn_font("", 8),
        stream_body("", b"600 0 d0 100 0 400 700 re f"),
    ];
    let written = page(&format!("BT /F 40 Tf {MI}"), "/Font << /F 7 0 R >>", &objects);
    let set = page(
        &format!("BT /G gs {MI}"),
        "/ExtGState << /G << /Font [7 0 R 40] >> >>",
        &objects,
    );
    assert!(plate(&written, "Black").iter().any(|&ink| ink > 0));
    assert!(plate(&set, "Black") == plate(&written, "Black"));
    assert!(shown(&set) == shown(&written));
}

/// §9.6.5: a glyph description shows text in the fonts of its own font's
/// resources, and what follows it is in the page's again.
#[test]
fn test_text_in_a_glyph_description_is_in_the_fonts_of_its_resources() {
    let glyph = "1000 0 d0 BT /F 1000 Tf (m) Tj ET";
    let shows = |of_the_glyph: &str| {
        let resources = format!("/Font << /D 7 0 R /F {} >>", font("Courier"));
        let objects = [
            drawn_font(&format!("/Font << /F {} >>", font(of_the_glyph)), 8),
            stream_body("", glyph.as_bytes()),
        ];
        page("BT /D 40 Tf 5 60 Td (m) Tj /F 40 Tf 0 -50 Td (i) Tj ET", &resources, &objects)
    };
    for face in FACES {
        let fonts = format!("/Font << /G {} /F {} >>", font(face), font("Courier"));
        let content = "BT /G 40 Tf 5 60 Td (m) Tj /F 40 Tf 0 -50 Td (i) Tj ET";
        let written = page(content, &fonts, &[]);
        // Two scales one after the other round an edge otherwise than their
        // product does: by one of the 16 steps of an antialiased pixel.
        let inks = (plate(&shows(face), "Black"), plate(&written, "Black"));
        let furthest = inks
            .0
            .iter()
            .zip(&inks.1)
            .map(|(a, b)| a.abs_diff(*b))
            .max();
        assert!(furthest <= Some(16), "{face}: {furthest:?}");
    }
}

/// A form first met deeper than forms are drawn, and then where it is drawn,
/// is looked into there: its opacity counts.
#[test]
fn test_the_opacity_of_a_form_met_too_deep_before_it_is_drawn() {
    let paints = form_with("/ExtGState << /T << /ca 0.5 >> >>", "/T gs 10 10 80 80 re f");
    let chain = (7..23).map(|id| form_with(&format!("/XObject << /N {} 0 R >>", id + 1), "/N Do"));
    let objects: Vec<Vec<u8>> = chain.chain([paints]).collect();
    let resources = "/XObject << /First 7 0 R /X 23 0 R >>";
    let expected = plate(&page("/X Do", resources, &objects), "Black");
    let ink = expected[50 * 100 + 50];
    assert!((127..=128).contains(&ink), "{ink}");
    assert!(plate(&page("/First Do /X Do", resources, &objects), "Black") == expected);
}

/// Table 59: `re` is `m`, three `l` and `h` as written, so the signs of its size
/// give its direction, which the nonzero winding rule counts (§8.5.3.3.2); and it
/// is a path, a line or a point, when it has no height or width.
#[test]
fn test_a_rectangle_is_the_path_it_is_written_as() {
    let as_lines = |[x, y, w, h]: [i32; 4]| {
        let (right, top) = (x + w, y + h);
        format!("{x} {y} m {right} {y} l {right} {top} l {x} {top} l h")
    };
    let outer = [10, 10, 80, 80];
    for (inner, painted) in [
        ([20, 20, 60, 60], true),
        ([80, 80, -60, -60], true),
        ([80, 20, -60, 60], false),
        ([20, 80, 60, -60], false),
    ] {
        let re = |[x, y, w, h]: [i32; 4]| format!("{x} {y} {w} {h} re");
        let doc = page(&format!("{} {} f", re(outer), re(inner)), "", &[]);
        let lines = page(&format!("{} {} f", as_lines(outer), as_lines(inner)), "", &[]);
        assert_eq!(ink_at(&doc, "Black", (15, 50)), 255);
        assert_eq!(ink_at(&doc, "Black", (50, 50)), if painted { 255 } else { 0 }, "{inner:?}");
        assert!(plate(&doc, "Black") == plate(&lines, "Black"), "{inner:?}");
    }

    let rule = page("10 w 20 50 60 0 re S", "", &[]);
    let lines = page(&format!("10 w {} S", as_lines([20, 50, 60, 0])), "", &[]);
    assert_eq!(ink_at(&rule, "Black", (50, 50)), 255);
    assert!(plate(&rule, "Black") == plate(&lines, "Black"));

    let clipped = page("20 50 60 0 re W n 0 0 100 100 re f", "", &[]);
    assert!(plate(&clipped, "Black").iter().all(|&ink| ink == 0));
}

/// §8.6.6.5: a component of a DeviceN space named `None` marks no plate, and the
/// others mark theirs, also through a palette (§8.6.6.3).
#[test]
fn test_a_palette_of_one_ink_beside_none_has_that_ink() {
    let space = "[/DeviceN [/Spot /None /None /None] /DeviceCMYK 8 0 R]";
    let tint =
        stream_body("/FunctionType 4 /Domain [0 1 0 1 0 1 0 1] /Range [0 1 0 1 0 1 0 1]", b"{ }");
    // Two samples: the entry with a full tint of `Spot`, and one with 20 %.
    let image = stream_body(
        &format!(
            "/Type /XObject /Subtype /Image /Width 2 /Height 1 /BitsPerComponent 8 \
             /ColorSpace [/Indexed {space} 1 <FF00000033000000>]"
        ),
        &[0, 1],
    );
    let palette = format!("/ColorSpace << /P [/Indexed {space} 1 <FF00000033000000>] >>");
    for (what, spaces, content) in [
        ("an image", "", "q 100 0 0 100 0 0 cm /X Do Q"),
        ("fills", palette.as_str(), "/P cs 0 sc 0 0 50 100 re f 1 sc 50 0 50 100 re f"),
    ] {
        let resources = if spaces.is_empty() {
            "/XObject << /X 7 0 R >> /ColorSpace << >>"
        } else {
            spaces
        };
        let doc = page(content, resources, &[image.clone(), tint.clone()]);
        assert_eq!(ink_at(&doc, "Spot", (25, 50)), 255, "{what}");
        assert_eq!(ink_at(&doc, "Spot", (75, 50)), 51, "{what}");
        assert!(messages(&doc).is_empty(), "{what}: {:?}", messages(&doc));
    }
}

/// §9.6.5: a glyph description may be an inline image, as in bitmap fonts: a
/// stencil in the colour of the text, or an image in colours of its own. What
/// it is drawn in counts, whether or not the page names that ink.
#[test]
fn test_glyphs_that_are_inline_images_are_on_the_plates() {
    let stencil = b"600 0 0 0 600 700 d1 600 0 0 700 0 0 cm \
                    BI /IM true /W 2 /H 1 /BPC 1 /D [1 0] ID \x80 EI";
    let process = b"600 0 d0 600 0 0 700 0 0 cm \
                    BI /W 2 /H 1 /BPC 8 /CS /CMYK /F /AHx ID 00FF0000 00330000> EI";
    let spot = b"600 0 d0 600 0 0 700 0 0 cm \
                 BI /W 2 /H 1 /BPC 8 /CS /Other /F /AHx ID FF 33> EI";
    let type_3 = "Font 'Unknown' is Type 3 - may require special glyph name mapping";
    let spaces = "/ColorSpace << /Other [/Separation /Other /DeviceGray 9 0 R] >>";
    for (glyph, left, right) in [
        (&stencil[..], [255, 0, 0], [0, 0, 0]),
        (&process[..], [0, 255, 0], [0, 51, 0]),
        (&spot[..], [0, 0, 255], [0, 0, 51]),
    ] {
        for (resources, set) in [
            ("/Font << /F 7 0 R >>", "/F 100 Tf"),
            ("/ExtGState << /T << /Font [7 0 R 100] >> >>", "/T gs"),
        ] {
            let objects = [
                drawn_font(spaces, 8),
                stream_body("", glyph),
                stream_body("/FunctionType 4 /Domain [0 1] /Range [0 1]", b"{ }"),
            ];
            let content = format!("/Spot cs 1 scn BT {set} 0 0 Td (m) Tj ET");
            let doc = page(&content, resources, &objects);
            let at = |x| ["Spot", "Magenta", "Other"].map(|ink| ink_at(&doc, ink, (x, 30)));
            assert_eq!([at(15), at(45), at(80)], [left, right, [0, 0, 0]], "{set}");
            assert_eq!(messages(&doc), [type_3]);
        }
    }
}

/// §8.9.7: an inline image may name a colour space of the resources, whose ink
/// no other operator of the page has to name.
#[test]
fn test_an_inline_image_in_an_ink_is_on_its_plate() {
    let content = "100 0 0 100 0 0 cm BI /W 2 /H 1 /BPC 8 /CS /Spot /F /AHx ID FF 33> EI";
    let doc = page(content, "", &[]);
    assert_eq!([25, 75].map(|x| ink_at(&doc, "Spot", (x, 50))), [255, 51]);
    assert_eq!([25, 75].map(|x| ink_at(&doc, "Black", (x, 50))), [0, 0]);
    assert!(messages(&doc).is_empty(), "{:?}", messages(&doc));
}

/// A glyph description may draw an image or a form: its ink has a plate, though
/// only the glyph leads to it, and on a page with transparency too.
#[test]
fn test_an_ink_that_only_a_glyph_leads_to_has_its_plate() {
    let other = "[/Separation /Other /DeviceGray 10 0 R]";
    let tint = stream_body("/FunctionType 4 /Domain [0 1] /Range [0 1]", b"{ }");
    let image = stream_body(
        &format!(
            "/Type /XObject /Subtype /Image /Width 1 /Height 1 /BitsPerComponent 8 \
             /ColorSpace {other}"
        ),
        &[255],
    );
    let form = stream_body(
        &format!(
            "/Type /XObject /Subtype /Form /BBox [0 0 1 1] \
             /Resources << /ColorSpace << /O {other} >> >>"
        ),
        b"/O cs 1 scn 0 0 1 1 re f",
    );
    let glyph = stream_body("", b"600 0 d0 600 0 0 700 0 0 cm /X Do");
    let own = drawn_font("/XObject << /X 9 0 R >>", 8);
    let without = String::from_utf8(drawn_font("", 8)).unwrap();
    let without = without.replace("/Resources <<  >>", "").into_bytes();
    let state = "/ExtGState << /Half << /ca 0.5 >> /Full << /ca 1 >> >>";
    for drawn in [image, form] {
        for (font, xobjects) in [(&own, ""), (&without, "/XObject << /X 9 0 R >>")] {
            for before in ["", "q /Half gs Q"] {
                let objects = [font.clone(), glyph.clone(), drawn.clone(), tint.clone()];
                let resources = format!("/Font << /F 7 0 R >> {xobjects} {state}");
                let content = format!("{before} BT /F 100 Tf 0 0 Td (m) Tj ET");
                let doc = page(&content, &resources, &objects);
                assert_eq!(doc.get_page_inks_deep(0).unwrap(), ["Other", "Spot"]);
                let found = [30, 80].map(|x| ink_at(&doc, "Other", (x, 30)));
                assert_eq!(found, [255, 0], "{xobjects} {before}");
            }
        }
    }
}

/// A font listed in the resources need not be shown: one whose glyphs cannot be
/// followed to their inks leaves the plates of the page as they are, and so does
/// one whose resources lead back to it, or on to thousands of others.
#[test]
fn test_a_font_that_cannot_be_followed_leaves_the_plates_as_they_are() {
    let unread = [
        drawn_font("/XObject << /X 9 0 R >>", 8),
        stream_body("", b"600 0 d0 /X Do"),
        stream_body("/Type /XObject /Subtype /Form /BBox [0 0 1 1] /Filter /Unknown", b"0"),
    ];
    // Object 7 holds resources that are the resources of the two fonts in it.
    let circular = "<< /Type /Font /Subtype /Type3 /Resources 7 0 R /CharProcs << >> >>";
    let circular = [format!("<< /Font << /F {circular} /G {circular} >> >>").into_bytes()];
    let chain: Vec<_> = (8..5_008)
        .map(|next| drawn_font(&format!("/Font << /F {next} 0 R >>"), 7))
        .collect();
    // Object 7 holds two fonts whose resources name object 7 as their fonts.
    let direct = "<< /Type /Font /Subtype /Type3 /Resources << /Font 7 0 R >> >>";
    let direct = [format!("<< /F {direct} /G {direct} >>").into_bytes()];
    let square = "/Spot cs 1 scn 0 0 50 50 re f";
    for (resources, objects) in [
        ("/Font 7 0 R", &direct[..]),
        ("/Font << /F 7 0 R >>", &unread[..]),
        (
            "/Font << /F << /Type /Font /Subtype /Type3 /Resources 7 0 R >> >>",
            &circular[..],
        ),
        ("/Font << /F 7 0 R >>", &chain[..]),
    ] {
        let doc = page(square, resources, objects);
        assert_eq!(doc.get_page_inks_deep(0).unwrap(), ["Spot"]);
        assert_eq!([25, 75].map(|x| ink_at(&doc, "Spot", (x, 25))), [255, 0]);
    }
}

/// Names in thousands for one glyph, and one shading painted over and over,
/// give each ink once.
#[test]
fn test_what_a_glyph_repeats_gives_each_ink_once() {
    let glyphs: String = (0..10_000).map(|i| format!("/g{i} 8 0 R ")).collect();
    let font = format!(
        "<< /Type /Font /Subtype /Type3 /FontBBox [0 0 1 1] /FontMatrix [1 0 0 1 0 0] \
         /CharProcs << {glyphs}>> /Resources << /Shading << /S 9 0 R >> >> >>"
    );
    let inks: String = (0..32).map(|i| format!("/Ink{i:02} ")).collect();
    let shading = format!(
        "<< /ShadingType 2 /Coords [0 0 1 0] /ColorSpace [/DeviceN [{inks}] /DeviceGray 10 0 R] \
         /Function 10 0 R >>"
    );
    let glyph = stream_body("", "/S sh ".repeat(20_000).as_bytes());
    let objects = [
        font.into_bytes(),
        glyph,
        shading.into_bytes(),
        b"null".to_vec(),
    ];
    let doc = page("0 0 9 9 re f", "/Font << /F 7 0 R >>", &objects);
    let found = doc.get_page_inks_deep(0).unwrap();
    let mut expected: Vec<_> = (0..32).map(|i| format!("Ink{i:02}")).collect();
    expected.push("Spot".to_string());
    assert_eq!(found, expected);
}

/// A font without resources of its own is drawn with those it is shown with,
/// which may lead its glyphs to an ink on the page and not in a form, or in a
/// form and not on the page.
#[test]
fn test_a_font_without_resources_is_followed_in_each_place_it_is_shown() {
    let font = String::from_utf8(drawn_font("", 8)).unwrap();
    let font = font.replace("/Resources <<  >>", "").into_bytes();
    let image = "/Type /XObject /Subtype /Image /Width 1 /Height 1 /BitsPerComponent 8 \
                 /ColorSpace [/Separation /Other /DeviceGray 11 0 R]";
    let form =
        "/Type /XObject /Subtype /Form /BBox [0 0 1 1] /Resources << /Font << /F 7 0 R >> >>";
    let objects = [
        font,
        stream_body("", b"600 0 d0 600 0 0 700 0 0 cm /X Do"),
        stream_body(image, &[255]),
        stream_body(form, b""),
        stream_body("/FunctionType 4 /Domain [0 1] /Range [0 1]", b"{ }"),
    ];
    let resources = "/Font << /F 7 0 R >> /XObject << /X 9 0 R /Form 10 0 R >>";
    let doc = page("/Form Do BT /F 100 Tf 0 0 Td (m) Tj ET", resources, &objects);
    assert_eq!(doc.get_page_inks_deep(0).unwrap(), ["Other", "Spot"]);
    assert_eq!(ink_at(&doc, "Other", (30, 30)), 255);

    let form = "/Type /XObject /Subtype /Form /BBox [0 0 100 100] \
                /Resources << /Font << /F 7 0 R >> /XObject << /X 9 0 R >> >>";
    let mut objects = objects;
    objects[3] = stream_body(form, b"BT /F 100 Tf 0 0 Td (m) Tj ET");
    let doc = page("/Form Do", "/Font << /F 7 0 R >> /XObject << /Form 10 0 R >>", &objects);
    assert_eq!(doc.get_page_inks_deep(0).unwrap(), ["Other", "Spot"]);
    assert_eq!(ink_at(&doc, "Other", (30, 30)), 255);
}
