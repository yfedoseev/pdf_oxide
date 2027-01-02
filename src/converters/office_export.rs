//! What a conversion to an Office format keeps of a document, and how much.
//!
//! An Office document holds a copy of each picture, and a shape of its own, for each
//! place where it is drawn. In a PDF a few bytes draw a form or an image again (ISO
//! 32000-1:2008 §8.8, §8.10), and the pages can share one content stream (§7.8.2), so
//! what is made of a small file is counted.

use crate::document::PdfDocument;
use crate::extractors::warnings::{Warning, WarningCategory};
use crate::geometry::Rect;
use crate::layout::text_block::{TextChar, TextSpan};
use crate::limits::Allowance;
use std::borrow::Cow;
use std::collections::HashMap;

/// What the pictures of one Office document may take, in bytes, however small the PDF is.
const MAX_PICTURE_BYTES: usize = 1 << 30;

/// What is counted for a picture besides its bytes: its part, its relation, its place.
const PICTURE_OVERHEAD: usize = 2048;

/// The pictures taken from a PDF into one Office document.
pub(crate) struct Pictures<'a> {
    doc: &'a PdfDocument,
    limit: usize,
    left: Allowance,
}

/// A picture as PNG, with its place on the page in PDF user space.
pub(crate) struct Picture {
    pub(crate) bbox: Rect,
    /// Width and height in samples.
    pub(crate) samples: (u32, u32),
    pub(crate) png: Vec<u8>,
}

impl<'a> Pictures<'a> {
    pub(crate) fn of(doc: &'a PdfDocument) -> Self {
        let of_file = usize::try_from(doc.source_len().saturating_mul(16)).unwrap_or(usize::MAX);
        Self::within(doc, MAX_PICTURE_BYTES.saturating_add(of_file))
    }

    fn within(doc: &'a PdfDocument, limit: usize) -> Self {
        Self {
            doc,
            limit,
            left: Allowance::of(limit),
        }
    }

    /// Whether `png`, of page `page`, still fits. The first that does not is reported, and
    /// none is taken after it.
    pub(crate) fn has_room_for(&self, png: &[u8], page: usize) -> bool {
        if self.left.is_spent() {
            return false;
        }
        if self.left.take(png.len() + PICTURE_OVERHEAD) {
            return true;
        }
        report_left_out(
            self.doc,
            page,
            format!(
                "the pictures from here on are not in the Office document: together they take \
                 more than {} bytes",
                self.limit
            ),
        );
        false
    }

    /// The images painted on `page`. One that cannot be decoded is left out.
    pub(crate) fn images_on(&self, page: usize) -> Vec<Picture> {
        if self.left.is_spent() {
            return Vec::new();
        }
        let mut out = Vec::new();
        for image in self.doc.extract_images(page).unwrap_or_default() {
            let Some(&bbox) = image.bbox() else {
                continue;
            };
            let png = match image.to_png_bytes() {
                Ok(png) if !png.is_empty() => png,
                _ => continue,
            };
            if !self.has_room_for(&png, page) {
                break;
            }
            out.push(Picture {
                bbox,
                samples: (image.width(), image.height()),
                png,
            });
        }
        out
    }

    /// The places of `page` where forms and inline images are drawn, as pictures, but
    /// those that `images` cover.
    #[cfg(feature = "rendering")]
    pub(crate) fn regions_on(
        &self,
        page: usize,
        page_height: f32,
        images: &[(f32, f32, f32, f32)],
    ) -> Vec<((f32, f32, f32, f32), Vec<u8>)> {
        if self.left.is_spent() {
            return Vec::new();
        }
        super::form_xobject_finder::rasterize_regions(self.doc, page, page_height, images, |png| {
            self.has_room_for(png, page)
        })
    }
}

/// Reports what a conversion leaves out of `page`.
pub(crate) fn report_left_out(doc: &PdfDocument, page: usize, message: String) {
    doc.push_structured_warning(Warning {
        category: WarningCategory::ContentSkipped,
        page: Some(page),
        message,
        spec_section: None,
    });
}

/// Reports, once, that the places of `page` that become pictures are left out, as it cannot
/// be drawn.
#[cfg(feature = "rendering")]
pub(crate) fn report_undrawn(doc: &PdfDocument, page: usize, error: &crate::error::Error) {
    doc.push_structured_warning_once(Warning {
        category: WarningCategory::ContentSkipped,
        page: Some(page),
        message: format!(
            "the page cannot be drawn, and its drawings are not in the Office document: {error}"
        ),
        spec_section: None,
    });
}

/// `text` without the characters that an XML 1.0 document cannot hold, not even as
/// references: most control characters, and U+FFFE and U+FFFF, which a `/ToUnicode` may
/// name for a glyph that stands for nothing.
pub(crate) fn xml_text(text: &str) -> Cow<'_, str> {
    if text.chars().all(is_xml_char) {
        return Cow::Borrowed(text);
    }
    Cow::Owned(text.chars().filter(|&c| is_xml_char(c)).collect())
}

pub(crate) fn is_xml_char(c: char) -> bool {
    matches!(c, '\t' | '\n' | '\r' | ' '..='\u{FFFD}' | '\u{10000}'..)
}

/// How far, in points, the first letter of a span may be from its corner.
const MAX_ORIGIN_DISTANCE: f32 = 5.0;

/// More letters than stand in one square of any page that can be read.
const MOST_IN_A_SQUARE: usize = 1024;

/// Drops the spans of turned text, such as a stamp along the edge of a page: placed by
/// their boxes they would be set level across it. A span is as turned as the letter that
/// stands nearest to its corner.
///
/// Where most letters are turned, their angles are not believed.
pub(crate) fn drop_turned_spans(spans: &mut Vec<TextSpan>, chars: &[TextChar]) {
    let is_level = |c: &TextChar| c.rotation_degrees.abs() < 5.0;
    let level = chars.iter().filter(|c| is_level(c)).count();
    if level == chars.len() || level * 4 < chars.len() * 3 {
        return;
    }
    // The letters by the square, as wide as they may be away, that they stand in.
    let square = |x: f32, y: f32| {
        let of = |v: f32| (v / MAX_ORIGIN_DISTANCE).floor() as i32;
        (of(x), of(y))
    };
    let mut squares: HashMap<(i32, i32), Vec<(usize, &TextChar)>> = HashMap::new();
    for (i, c) in chars.iter().enumerate() {
        if c.origin_x.is_finite() && c.origin_y.is_finite() {
            let letters = squares.entry(square(c.origin_x, c.origin_y)).or_default();
            if letters.len() < MOST_IN_A_SQUARE {
                letters.push((i, c));
            }
        }
    }
    spans.retain(|span| {
        let (x, y) = (span.bbox.x, span.bbox.y);
        let (column, row) = square(x, y);
        let around = (-1..=1).flat_map(|i| (-1..=1).map(move |j| (i, j)));
        let nearest = around
            .filter_map(|(i, j)| squares.get(&(column.saturating_add(i), row.saturating_add(j))))
            .flatten()
            .map(|&(i, c)| ((c.origin_x - x).powi(2) + (c.origin_y - y).powi(2), i, c))
            .filter(|&(distance, _, _)| distance <= MAX_ORIGIN_DISTANCE * MAX_ORIGIN_DISTANCE)
            .min_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        !nearest.is_some_and(|(_, _, c)| c.rotation_degrees.abs() >= 5.0)
    });
}

#[cfg(all(test, feature = "office"))]
#[path = "_tests/office_export__tests.rs"]
mod tests;
