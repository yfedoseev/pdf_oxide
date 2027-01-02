//! An axial or radial shading has no colour without a usable `/Function` (ISO 32000-1:2008
//! §8.7.4.5.3 and §8.7.4.5.4), so nothing is painted. The log tells a function that gives no
//! colours from one that is missing.
#![cfg(feature = "rendering")]

mod common;

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;
use std::sync::Mutex;

static LOGGED: Mutex<Vec<String>> = Mutex::new(Vec::new());

struct Recorder;

impl log::Log for Recorder {
    fn enabled(&self, _: &log::Metadata<'_>) -> bool {
        true
    }

    fn log(&self, record: &log::Record<'_>) {
        if record.level() <= log::Level::Warn {
            LOGGED.lock().unwrap().push(record.args().to_string());
        }
    }

    fn flush(&self) {}
}

/// What is logged of shadings that paint nothing for a page with the shading `entries`.
fn said_of(entries: &str) -> Vec<String> {
    LOGGED.lock().unwrap().clear();
    let shading = format!("<< /ColorSpace /DeviceGray {entries} >>");
    let pdf = common::build_pdf_from_objects(&[
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 20 20] /Contents 4 0 R /Resources << \
              /Shading << /S1 5 0 R >> >> >>"
                .to_vec(),
        ),
        (4, 0, common::stream_body("", b"/S1 sh")),
        (5, 0, shading.into_bytes()),
    ]);
    let image = render_page(
        &PdfDocument::from_bytes(pdf).unwrap(),
        0,
        &RenderOptions::with_dpi(72).as_raw(),
    )
    .unwrap();
    assert_eq!(image.data, vec![255; 20 * 20 * 4]);
    let mut said = LOGGED.lock().unwrap().clone();
    said.retain(|line| line.contains("nothing is painted"));
    said
}

#[test]
fn test_a_gradient_that_is_not_painted_says_why() {
    log::set_logger(&Recorder).expect("the only logger of this binary");
    log::set_max_level(log::LevelFilter::Warn);
    let unusable = "/Function << /FunctionType 7 /Domain [0 1] >>";
    let axial = "/ShadingType 2 /Coords [0 0 20 0]";
    let radial = "/ShadingType 3 /Coords [9 9 0 9 9 9]";
    let did_not_resolve = "shading has a /Function that did not resolve to colours (unsupported \
                           function, missing /ColorSpace, no stops or a spent budget); nothing is painted";
    let missing = "shading has no /Function; nothing is painted";
    assert_eq!(said_of(&format!("{axial} {unusable}")), [format!("axial {did_not_resolve}")]);
    assert_eq!(said_of(&format!("{radial} {unusable}")), [format!("radial {did_not_resolve}")]);
    assert_eq!(said_of(axial), [format!("axial {missing}")]);
    assert_eq!(said_of(radial), [format!("radial {missing}")]);
}
