//! Locate Form XObject invocations on a PDF page and compute the
//! page-space bbox each one occupies.
//!
//! Existing image extraction in `pdf_to_ir::extract_page_images` only
//! covers raster `Image` XObjects (`/Subtype /Image`). Many cover
//! pages — federal regs (CFR), agency logos, dissertation banners —
//! draw small vector decorations as `/Subtype /Form` XObjects
//! instead. Without surfacing those we leave a visible hole in the
//! office round-trip.
//!
//! This module walks the page content stream for `Do` operators
//! whose name resolves to a Form XObject in the page resources.
//! Each invocation captures the current transformation matrix (CTM)
//! at the point of invocation; combined with the Form's own `/BBox`
//! (and optional `/Matrix`), it gives the page-space rectangle the
//! Form draws into.
//!
//! The caller then renders that rectangle as a bitmap (via
//! `pdf_oxide::rendering::render_page_region`) and embeds the result
//! into the IR as an `Image`. Output: every Form XObject on the page
//! becomes a positioned raster image at the source coordinates.

use crate::content::{parse_content_stream, Operator};
use crate::object::{Object, ObjectRef};
use std::collections::HashMap;

/// One Form-XObject invocation discovered on a page. Bounds are in
/// PDF user space (origin bottom-left, y-up).
#[derive(Debug, Clone)]
pub struct FormInvocation {
    /// Resource name the page used to invoke the Form
    /// (`Do` operand, e.g. `"Fm0"`).
    #[allow(dead_code)]
    pub name: String,
    /// PDF user-space bbox: (x_lower_left, y_lower_left, width, height).
    pub bbox_pt: (f32, f32, f32, f32),
}

/// Scan `page_idx`'s content stream for inline image (`BI…ID…EI`)
/// blocks. Each inline image's bbox is the unit square (0,0)-(1,1)
/// transformed through the current CTM at the BI point, per PDF
/// spec §8.9.7.
///
/// Inline images on cover pages are typically 1-bit raster icons —
/// agency logos, GPO marks, accessibility badges — that don't
/// warrant a full Image XObject. Without surfacing them the office
/// round-trip drops the icon entirely.
pub fn find_inline_image_invocations(
    doc: &crate::document::PdfDocument,
    page_idx: usize,
) -> Vec<FormInvocation> {
    drawn_on(doc, page_idx).1
}

/// Scan `page_idx`'s content stream for `Do` operators that invoke
/// Form XObjects in the page's `/Resources/XObject` dictionary.
/// Returns the page-space bbox each Form occupies.
pub fn find_form_xobject_invocations(
    doc: &crate::document::PdfDocument,
    page_idx: usize,
) -> Vec<FormInvocation> {
    drawn_on(doc, page_idx).0
}

/// The places where the content of `page_idx` draws form XObjects, and those where it
/// draws inline images.
fn drawn_on(
    doc: &crate::document::PdfDocument,
    page_idx: usize,
) -> (Vec<FormInvocation>, Vec<FormInvocation>) {
    let (mut forms, mut inline) = (Vec::new(), Vec::new());
    let Ok(content) = doc.cached_page_content(page_idx) else {
        return (forms, inline);
    };
    let Ok(operators) = parse_content_stream(&content) else {
        return (forms, inline);
    };
    let xobjects = page_xobjects(doc, page_idx);
    let xobjects = xobjects.as_ref().and_then(|all| all.as_dict());
    // What each name stands for: `None` for an image, which the caller has from
    // elsewhere, and for what cannot be read.
    let mut named: HashMap<String, Option<FormGeometry>> = HashMap::new();

    // §8.3.4: `q` saves the matrix, `Q` restores it and `cm` is put before it. `Do`
    // draws a form through it, and through the form's own `/Matrix` before.
    let mut ctm: [f32; 6] = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0];
    let mut stack: Vec<[f32; 6]> = Vec::new();
    for operator in operators {
        match operator {
            Operator::SaveState => stack.push(ctm),
            Operator::RestoreState => ctm = stack.pop().unwrap_or(ctm),
            Operator::Cm { a, b, c, d, e, f } => {
                ctm = matrix_multiply(&[a, b, c, d, e, f], &ctm);
            },
            Operator::InlineImage { .. } => {
                // An inline image fills the unit square.
                inline.push(FormInvocation {
                    name: format!("__inline_{}", inline.len()),
                    bbox_pt: transform_bbox(&(0.0, 0.0, 1.0, 1.0), &ctm),
                });
            },
            Operator::Do { name } => {
                if !named.contains_key(&name) {
                    let form = xobjects
                        .and_then(|all| all.get(&name)?.as_reference())
                        .and_then(|form| load_form_geometry(doc, form));
                    named.insert(name.clone(), form);
                }
                let Some(Some(form)) = named.get(&name) else {
                    continue;
                };
                let matrix = form.matrix.map_or(ctm, |own| matrix_multiply(&own, &ctm));
                let bbox_pt = transform_bbox(&form.bbox, &matrix);
                forms.push(FormInvocation { name, bbox_pt });
            },
            _ => {},
        }
    }
    (forms, inline)
}

struct FormGeometry {
    /// Form-space BBox: (llx, lly, urx, ury).
    bbox: (f32, f32, f32, f32),
    /// Optional /Matrix mapping form space → user space.
    matrix: Option<[f32; 6]>,
}

fn load_form_geometry(
    doc: &crate::document::PdfDocument,
    obj_ref: ObjectRef,
) -> Option<FormGeometry> {
    let obj = doc.load_object_shared(obj_ref).ok()?;
    let dict = obj.as_dict()?;
    if dict.get("Subtype").and_then(|s| s.as_name()) != Some("Form") {
        return None;
    }
    let bbox_arr = dict.get("BBox").and_then(|b| b.as_array())?;
    if bbox_arr.len() != 4 {
        return None;
    }
    let bbox = (
        as_number(&bbox_arr[0])?,
        as_number(&bbox_arr[1])?,
        as_number(&bbox_arr[2])?,
        as_number(&bbox_arr[3])?,
    );
    let matrix = dict
        .get("Matrix")
        .and_then(|m| m.as_array())
        .and_then(|arr| {
            if arr.len() != 6 {
                return None;
            }
            Some([
                as_number(&arr[0])?,
                as_number(&arr[1])?,
                as_number(&arr[2])?,
                as_number(&arr[3])?,
                as_number(&arr[4])?,
                as_number(&arr[5])?,
            ])
        });
    Some(FormGeometry { bbox, matrix })
}

/// The XObjects that the resources of a page name.
fn page_xobjects(
    doc: &crate::document::PdfDocument,
    page_idx: usize,
) -> Option<std::sync::Arc<Object>> {
    let page = doc.page_object(page_idx).ok()?;
    let resources = doc.resolve_shared(page.as_dict()?.get("Resources")?).ok()?;
    let xobjects = resources.as_dict()?.get("XObject")?;
    Some(doc.resolve_shared(xobjects).ok()?.into_shared())
}

fn as_number(obj: &Object) -> Option<f32> {
    match obj {
        Object::Integer(i) => Some(*i as f32),
        Object::Real(f) => Some(*f as f32),
        _ => None,
    }
}

/// PDF matrices: row-major in spec but stored column-major in
/// content streams as [a b c d e f] meaning
///   | a b 0 |
///   | c d 0 |
///   | e f 1 |
/// (concatenating: `cm` postmultiplies onto the current CTM).
fn matrix_multiply(a: &[f32; 6], b: &[f32; 6]) -> [f32; 6] {
    [
        a[0] * b[0] + a[1] * b[2],
        a[0] * b[1] + a[1] * b[3],
        a[2] * b[0] + a[3] * b[2],
        a[2] * b[1] + a[3] * b[3],
        a[4] * b[0] + a[5] * b[2] + b[4],
        a[4] * b[1] + a[5] * b[3] + b[5],
    ]
}

/// Rasterise every Form-XObject + inline-image region on `page_idx`
/// at 200 DPI as PNG bytes, returning each one paired with its
/// page-space bbox in PDF user space (origin bottom-left, y-up).
///
/// Used by both the flow-mode path (`pdf_to_ir::extract_page_images`)
/// and the layout-mode writers (`docx_layout`, `pptx_layout`,
/// `xlsx_layout`). Without it, vector figures embedded as Form
/// XObjects — common in academic papers and government docs — are
/// dropped from the office round-trip entirely.
///
/// `existing_rects_pdf` carries the bboxes of raster Image XObjects
/// already extracted by the caller (PDF y-up coords); any
/// Form/inline region that overlaps one of those by more than 50% of
/// its own area is skipped to avoid double-rasterising (e.g. the
/// NARA seal referenced both as Image and via a Form alias).
#[cfg(feature = "rendering")]
pub fn rasterize_form_and_inline_regions(
    doc: &crate::document::PdfDocument,
    page_idx: usize,
    page_h_pt: f32,
    existing_rects_pdf: &[(f32, f32, f32, f32)],
) -> Vec<((f32, f32, f32, f32), Vec<u8>)> {
    let pictures = super::office_export::Pictures::of(doc);
    pictures.regions_on(page_idx, page_h_pt, existing_rects_pdf)
}

/// The most places of one page that are drawn as pictures of their own.
#[cfg(feature = "rendering")]
const MAX_REGIONS_OF_PAGE: usize = 4096;

/// Each of `regions` once, in order.
#[cfg(feature = "rendering")]
fn distinct(regions: impl Iterator<Item = Region>) -> Vec<Region> {
    let mut seen = std::collections::HashSet::new();
    let bits = |&(x, y, w, h): &Region| [x, y, w, h].map(f32::to_bits);
    regions.filter(|region| seen.insert(bits(region))).collect()
}

/// A place on a page: the lower left corner, the width and the height.
#[cfg(feature = "rendering")]
type Region = (f32, f32, f32, f32);

/// [`rasterize_form_and_inline_regions`], as long as `keep` takes the pictures.
///
/// A place that is drawn again and again is one picture: it shows all that is there.
#[cfg(feature = "rendering")]
pub(crate) fn rasterize_regions(
    doc: &crate::document::PdfDocument,
    page_idx: usize,
    page_h_pt: f32,
    existing_rects_pdf: &[Region],
    keep: impl Fn(&[u8]) -> bool,
) -> Vec<(Region, Vec<u8>)> {
    use crate::rendering::{render_page, ImageFormat as RFmt, RenderOptions};

    let (forms, inline) = drawn_on(doc, page_idx);
    let existing = distinct(existing_rects_pdf.iter().copied());

    // Same heuristics as `pdf_to_ir::extract_page_images`:
    // - drop pixel-tiny boxes (probably parser artefacts);
    // - drop boxes wider than 1.5× page height or taller than the
    //   page itself (extreme outliers, likely CTM noise);
    // - drop regions that significantly overlap an already-extracted
    //   raster Image (avoid rendering the seal twice).
    let of_a_size =
        |&(_, _, w, h): &Region| w >= 4.0 && h >= 4.0 && w < page_h_pt * 1.5 && h < page_h_pt;
    let places = forms.iter().chain(&inline).map(|drawn| drawn.bbox_pt);
    let mut regions = distinct(places.filter(of_a_size));
    if regions.len() > MAX_REGIONS_OF_PAGE {
        regions.truncate(MAX_REGIONS_OF_PAGE);
        super::office_export::report_left_out(
            doc,
            page_idx,
            format!(
                "forms are drawn in more than {MAX_REGIONS_OF_PAGE} places; the rest of them \
                 are not in the Office document"
            ),
        );
    }
    let overlaps = |bbox: &(f32, f32, f32, f32)| -> bool {
        let (ix, iy, iw, ih) = *bbox;
        existing.iter().any(|(rx, ry, rw, rh)| {
            let l = ix.max(*rx);
            let r = (ix + iw).min(rx + rw);
            let b = iy.max(*ry);
            let t = (iy + ih).min(ry + rh);
            let inter = (r - l).max(0.0) * (t - b).max(0.0);
            let area = iw * ih;
            area > 0.0 && inter / area > 0.5
        })
    };
    regions.retain(|region| !overlaps(region));
    if regions.is_empty() {
        return Vec::new();
    }

    // Render the full page ONCE, then crop in image space for each
    // region. Previously we called `render_page_region` per region;
    // that helper does a full-page render + crop internally, so a
    // page with N Form-XObjects re-rendered the page N times. On a
    // 10-page LaTeX paper with 12 Form-XObjects we saw 263 seconds
    // for PDF→DOCX; with this caching it should drop by ~Nx.
    // From `doc` itself: a document opened anew for each page reads the whole
    // file again for each.
    let dpi: u32 = 150;
    let opts = RenderOptions {
        dpi,
        format: RFmt::Png,
        ..Default::default()
    };
    let full = match render_page(doc, page_idx, &opts) {
        Ok(i) => i,
        Err(error) => {
            super::office_export::report_undrawn(doc, page_idx, &error);
            return Vec::new();
        },
    };
    let full_img = match image::load_from_memory(&full.data) {
        Ok(i) => i,
        Err(_) => return Vec::new(),
    };
    let scale = dpi as f32 / 72.0;
    let img_w = full_img.width();
    let img_h = full_img.height();

    let mut out = Vec::new();
    for (x_pdf, y_pdf, w, h) in regions {
        // PDF y-up → image y-down. Image origin is top-left.
        let top_y_pt = page_h_pt - (y_pdf + h);
        let cx = (x_pdf * scale).round().max(0.0) as u32;
        let cy = (top_y_pt * scale).round().max(0.0) as u32;
        let cw = (w * scale).round().max(1.0) as u32;
        let ch = (h * scale).round().max(1.0) as u32;
        let x = cx.min(img_w.saturating_sub(1));
        let y = cy.min(img_h.saturating_sub(1));
        let cw = cw.min(img_w - x);
        let ch = ch.min(img_h - y);
        if cw == 0 || ch == 0 {
            continue;
        }
        let cropped = full_img.crop_imm(x, y, cw, ch);
        let Some(buf) = office_picture_png(&cropped) else {
            continue;
        };
        if !keep(&buf) {
            break;
        }
        out.push(((x_pdf, y_pdf, w, h), buf));
    }
    out
}

/// A picture packed into an Office document, as PNG. `None` when the
/// encoder fails or writes nothing.
///
/// Compressed at the default level with adaptive per-row filtering, as
/// [`crate::extractors::images::PdfImage::to_png_bytes`] encodes an image
/// extracted from the PDF. A page rendered to the screen is encoded once
/// and read once, so it takes the fastest level; a picture in a DOCX, PPTX
/// or XLSX is inflated by every reader of the file, and at the fastest
/// level it stays near its raw size.
#[cfg(feature = "rendering")]
pub(crate) fn office_picture_png(img: &image::DynamicImage) -> Option<Vec<u8>> {
    use image::codecs::png::{CompressionType, FilterType, PngEncoder};
    use image::ImageEncoder;
    let mut buf = Vec::new();
    PngEncoder::new_with_quality(&mut buf, CompressionType::Default, FilterType::Adaptive)
        .write_image(img.as_bytes(), img.width(), img.height(), img.color().into())
        .ok()?;
    (!buf.is_empty()).then_some(buf)
}

/// Transform a form-space BBox (llx, lly, urx, ury) through the
/// effective matrix → page-space (x, y, width, height). Computes
/// all four corners and returns the axis-aligned bounding rectangle.
fn transform_bbox(bbox: &(f32, f32, f32, f32), m: &[f32; 6]) -> (f32, f32, f32, f32) {
    let corners = [
        (bbox.0, bbox.1),
        (bbox.2, bbox.1),
        (bbox.2, bbox.3),
        (bbox.0, bbox.3),
    ];
    let mut min_x = f32::MAX;
    let mut min_y = f32::MAX;
    let mut max_x = f32::MIN;
    let mut max_y = f32::MIN;
    for (x, y) in corners {
        let tx = m[0] * x + m[2] * y + m[4];
        let ty = m[1] * x + m[3] * y + m[5];
        if tx < min_x {
            min_x = tx;
        }
        if tx > max_x {
            max_x = tx;
        }
        if ty < min_y {
            min_y = ty;
        }
        if ty > max_y {
            max_y = ty;
        }
    }
    (min_x, min_y, (max_x - min_x).max(0.0), (max_y - min_y).max(0.0))
}

#[cfg(all(test, feature = "rendering"))]
mod office_picture_tests {
    use super::office_picture_png;

    /// A figure-like picture: a white page with a grey gradient band and
    /// thin dark rules, the shape a rasterized chart has.
    fn figure(w: u32, h: u32) -> image::DynamicImage {
        let mut img = image::RgbaImage::from_pixel(w, h, image::Rgba([255, 255, 255, 255]));
        for y in 0..h {
            for x in 0..w {
                if y % 40 == 0 || x % 60 == 0 {
                    img.put_pixel(x, y, image::Rgba([20, 20, 20, 255]));
                } else if (h / 3..2 * h / 3).contains(&y) {
                    let g = (x * 255 / w) as u8;
                    img.put_pixel(x, y, image::Rgba([g, g, 255 - g, 255]));
                }
            }
        }
        image::DynamicImage::ImageRgba8(img)
    }

    /// The compression level a zlib stream declares (RFC 1950 FLEVEL):
    /// 0 is the fastest, 2 the default.
    fn idat_level(png: &[u8]) -> u8 {
        let at = png
            .windows(4)
            .position(|w| w == b"IDAT")
            .expect("an IDAT chunk");
        png[at + 5] >> 6
    }

    #[test]
    fn test_an_office_picture_is_compressed_at_the_default_level() {
        let png = office_picture_png(&figure(600, 400)).expect("encoded");
        assert!(idat_level(&png) >= 2, "zlib level {}", idat_level(&png));
        // And it decodes to the same pixels.
        let back = image::load_from_memory(&png).expect("decodes").to_rgba8();
        assert_eq!(back.as_raw(), figure(600, 400).to_rgba8().as_raw());
    }
}
