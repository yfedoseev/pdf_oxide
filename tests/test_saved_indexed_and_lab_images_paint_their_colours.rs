//! An Indexed or Lab image that is saved reads back as the colours it was
//! given, whether the editor or the writer saved it.
//!
//! The structure of the colour-space array is checked elsewhere; this decodes
//! the saved image by rendering the page and reads the pixels.
//! ISO 32000-1:2008 §8.6.6.3 (Indexed: each sample picks a palette entry)
//! and §8.6.5.4 (Lab: 8-bit samples are scaled to L* 0 to 100 and the `/Range`
//! of a* and b*).

#![cfg(feature = "rendering")]

use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::elements::{
    ColorSpace, ColourSpaceData, ContentElement, ImageContent, ImageFormat, IndexedPalette,
    LabParams, StructureElement,
};
use pdf_oxide::geometry::Rect;
use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::writer::PdfWriter;
use pdf_oxide::PdfDocument;

type Rgb = (u8, u8, u8);

/// A 2x2 image on a 200x200 page at (10, 10), 40 points square.
fn image(color_space: ColorSpace, data: Vec<u8>, colour_data: ColourSpaceData) -> ImageContent {
    let mut image =
        ImageContent::new(Rect::new(10.0, 10.0, 40.0, 40.0), ImageFormat::Raw, data, 2, 2);
    image.color_space = color_space;
    image.colour_data = Some(colour_data);
    image
}

/// Samples 0..3 pick black, red, green, blue; the first row is the top one.
fn indexed() -> ImageContent {
    image(
        ColorSpace::Indexed,
        vec![0, 1, 2, 3],
        ColourSpaceData::Indexed(IndexedPalette {
            base: ColorSpace::RGB,
            hival: 3,
            lookup: vec![0, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0, 255],
        }),
    )
}

/// Top row: white, black. Bottom row: strongly positive a*, strongly
/// negative b*, at mid lightness.
fn lab() -> ImageContent {
    image(
        ColorSpace::Lab,
        vec![
            255, 128, 128, // L* 100, a* and b* about 0
            0, 128, 128, // L* 0
            128, 255, 128, // a* +100
            128, 128, 0, // b* -100
        ],
        ColourSpaceData::Lab(LabParams {
            white_point: [0.9505, 1.0, 1.089],
            black_point: None,
            range: None,
        }),
    )
}

fn saved_by_the_editor(image: ImageContent) -> Vec<u8> {
    let mut plain = PdfWriter::new();
    plain
        .add_page(200.0, 200.0)
        .add_text("x", 100.0, 100.0, "Helvetica", 12.0);
    let mut editor = DocumentEditor::from_bytes(plain.finish().expect("finish")).expect("open");
    editor
        .set_page_content(
            0,
            StructureElement {
                structure_type: "Document".to_string(),
                bbox: Rect::new(0.0, 0.0, 200.0, 200.0),
                children: vec![ContentElement::Image(image)],
                reading_order: None,
                alt_text: None,
                language: None,
            },
        )
        .expect("set content");
    editor.save_to_bytes().expect("save")
}

fn saved_by_the_writer(image: ImageContent) -> Vec<u8> {
    let mut writer = PdfWriter::new();
    {
        let mut page = writer.add_page(200.0, 200.0);
        page.add_element(&ContentElement::Image(image));
    }
    writer.finish().expect("finish")
}

/// The pixels at the centres of the four quadrants of the image, row by row
/// from the top, as rendered at one pixel per point.
fn quadrants(bytes: Vec<u8>) -> [Rgb; 4] {
    let doc = PdfDocument::from_bytes(bytes).expect("reload");
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).expect("render");
    let width = img.width as usize;
    assert_eq!((img.width, img.height), (200, 200));
    let at = |x: usize, y: usize| {
        let i = (y * width + x) * 4;
        (img.data[i], img.data[i + 1], img.data[i + 2])
    };
    // The image covers x 10..50 and y 150..190 from the top of the page.
    [at(20, 160), at(40, 160), at(20, 180), at(40, 180)]
}

fn near(got: Rgb, want: Rgb) -> bool {
    let d = |a: u8, b: u8| (i32::from(a) - i32::from(b)).abs();
    d(got.0, want.0) <= 8 && d(got.1, want.1) <= 8 && d(got.2, want.2) <= 8
}

fn assert_indexed_colours(pixels: [Rgb; 4], who: &str) {
    let want = [(0, 0, 0), (255, 0, 0), (0, 255, 0), (0, 0, 255)];
    for (got, want) in pixels.into_iter().zip(want) {
        assert!(near(got, want), "{who}: got {got:?}, want {want:?}");
    }
}

fn assert_lab_colours(pixels: [Rgb; 4], who: &str) {
    let [white, black, positive_a, negative_b] = pixels;
    assert!(white.0 > 225 && white.1 > 225 && white.2 > 225, "{who}: L*=100 is {white:?}");
    assert!(black.0 < 30 && black.1 < 30 && black.2 < 30, "{who}: L*=0 is {black:?}");
    assert!(
        i32::from(positive_a.0) > i32::from(positive_a.1) + 40,
        "{who}: a*=+100 is red-ward, got {positive_a:?}"
    );
    assert!(
        i32::from(negative_b.2) > i32::from(negative_b.0) + 40
            && i32::from(negative_b.2) > i32::from(negative_b.1) + 40,
        "{who}: b*=-100 is blue-ward, got {negative_b:?}"
    );
}

#[test]
fn test_an_indexed_image_saved_by_the_editor_paints_its_palette() {
    assert_indexed_colours(quadrants(saved_by_the_editor(indexed())), "editor");
}

#[test]
fn test_an_indexed_image_saved_by_the_writer_paints_its_palette() {
    assert_indexed_colours(quadrants(saved_by_the_writer(indexed())), "writer");
}

#[test]
fn test_a_lab_image_saved_by_the_editor_paints_its_colours() {
    assert_lab_colours(quadrants(saved_by_the_editor(lab())), "editor");
}

#[test]
fn test_a_lab_image_saved_by_the_writer_paints_its_colours() {
    assert_lab_colours(quadrants(saved_by_the_writer(lab())), "writer");
}
