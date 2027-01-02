//! What one conversion of an Office document may spend.
//!
//! An Office file is a zip of XML: a few kilobytes of it can state hundreds of
//! thousands of paragraphs, or name one picture on every page. What is made of them
//! stays in memory until the PDF is written, so each kind has a limit here.

use crate::error::{Error, Result};
use crate::geometry::Rect;
use crate::limits::Allowance;
use crate::writer::{DocumentBuilder, EmbeddedFont, FluentPageBuilder, ImageData, ImageFormat};
use office_oxide::options::ParseOptions;
use office_oxide::{Document, DocumentFormat};
use std::cell::RefCell;
use std::collections::{HashMap, HashSet};

/// How many times its own size a package may inflate to. The XML of an Office file
/// deflates to between a fifth and a thirtieth.
const MAX_INFLATION: u64 = 100;

/// What a package may inflate to however small it is: a screen's picture that is mostly
/// of one colour and was pasted without a compression of its own is some megabytes of
/// a few kilobytes.
const ALWAYS_INFLATED: u64 = 256 << 20;

/// How many pages a document may have however small it is.
const ALWAYS_PAGES: usize = 20_000;

/// A document may have a page for each so many bytes of its file, past
/// [`ALWAYS_PAGES`]: a page of a worksheet of short numbers takes some hundred.
const BYTES_PER_PAGE: usize = 16;

/// What the fonts of a document may hold: their programs, and what their `cmap`s map.
const MAX_FONT_BYTES: usize = 512 << 20;

/// What the repeated placements of pictures may hold.
const MAX_REPEATED_PICTURE_BYTES: usize = 1 << 30;

/// The longest font name that is carried into the PDF, which is kept with each line of
/// text. No name in a PDF is to be longer (ISO 32000-1:2008, Annex C).
pub(super) const MAX_FACE_NAME_BYTES: usize = 127;

/// Reads the document in `bytes`.
pub(super) fn open(bytes: &[u8], format: DocumentFormat) -> Result<Document> {
    open_within(ALWAYS_INFLATED, bytes, format)
}

/// [`open`], where a package may always inflate to `always` bytes.
fn open_within(always: u64, bytes: &[u8], format: DocumentFormat) -> Result<Document> {
    let mut options = ParseOptions::default();
    let most = (bytes.len() as u64)
        .saturating_mul(MAX_INFLATION)
        .max(always);
    options.limits.package_bytes = options.limits.package_bytes.min(most);
    let reader = std::io::Cursor::new(bytes.to_vec());
    Document::from_reader_with(reader, format, &options).map_err(|e| {
        let format = format!("{format:?}").to_uppercase();
        Error::InvalidOperation(format!("{format} parse: {e}"))
    })
}

/// The most pages a document of `bytes` bytes is converted to.
pub(super) fn most_pages(bytes: usize) -> usize {
    ALWAYS_PAGES.max(bytes / BYTES_PER_PAGE)
}

/// Registers those of `fonts` that text can be written in, and tells their names.
///
/// Left out are programs that do not parse, such as Type 1 ones, and those with no
/// usable Unicode `cmap`, as the subsets of a PDF's CID fonts: text in them would be
/// drawn with glyph 0. It is written in one of the standard 14 fonts instead.
pub(super) fn register_fonts(
    builder: DocumentBuilder,
    fonts: &[(String, Vec<u8>)],
) -> (DocumentBuilder, HashSet<String>) {
    register_fonts_within(&Allowance::of(MAX_FONT_BYTES), builder, fonts)
}

/// What is counted for a font besides its bytes: the time that reading it takes.
const LEAST_PER_OFFICE_FONT: usize = 512 << 10;

fn register_fonts_within(
    left: &Allowance,
    mut builder: DocumentBuilder,
    fonts: &[(String, Vec<u8>)],
) -> (DocumentBuilder, HashSet<String>) {
    let mut registered = HashSet::new();
    for (name, data) in fonts {
        if name.len() > MAX_FACE_NAME_BYTES {
            log::warn!("a font with a name of {} bytes is left out", name.len());
            continue;
        }
        let font = match EmbeddedFont::from_data(Some(name.clone()), data.clone()) {
            Ok(font) if font.has_usable_unicode_cmap() => font,
            Ok(_) => {
                log::warn!("the font {name} is left out: it has no Unicode cmap");
                continue;
            },
            Err(e) => {
                log::warn!("the font {name} is left out: {e}");
                continue;
            },
        };
        if !left.take(font.heap_bytes() + LEAST_PER_OFFICE_FONT) {
            log::warn!("the fonts from {name} on are left out: they take too much memory");
            break;
        }
        builder = builder.register_embedded_font(name.clone(), font);
        registered.insert(name.clone());
    }
    (builder, registered)
}

/// What a conversion has drawn so far.
pub(super) struct Drawn {
    /// The pictures read, by their bytes in the source.
    pictures: HashMap<Vec<u8>, ImageData>,
    repeated: Allowance,
}

impl Default for Drawn {
    fn default() -> Self {
        Self {
            pictures: HashMap::new(),
            repeated: Allowance::of(MAX_REPEATED_PICTURE_BYTES),
        }
    }
}

thread_local! {
    /// Of the conversion this thread is in; see [`super::with_registered_fonts_full`].
    pub(super) static DRAWN: RefCell<Drawn> = RefCell::default();
}

/// Draws the picture in `bytes` over `rect`. A picture is read once, however often it
/// is placed; one placed more often than there is memory for is left out from then on,
/// which is said once.
pub(super) fn place_picture<'a>(
    page: FluentPageBuilder<'a>,
    bytes: &[u8],
    rect: Rect,
) -> Result<FluentPageBuilder<'a>> {
    let image = DRAWN.with(|drawn| drawn.borrow_mut().picture(bytes))?;
    Ok(match image {
        Some(image) => page.image_with(image, rect),
        None => page,
    })
}

impl Drawn {
    /// The picture in `bytes`; `None` when it was drawn before and there is no memory for
    /// another copy of it.
    fn picture(&mut self, bytes: &[u8]) -> Result<Option<ImageData>> {
        if let Some(image) = self.pictures.get(bytes) {
            let size = image.data.len() + image.soft_mask.as_ref().map_or(0, Vec::len);
            let was_spent = self.repeated.is_spent();
            if self.repeated.take(size) {
                return Ok(Some(image.clone()));
            }
            if !was_spent {
                crate::extractors::warnings::report_content_skipped(format!(
                    "the document's repeated pictures take more than \
                     {MAX_REPEATED_PICTURE_BYTES} bytes; the rest of them are left out"
                ));
            }
            return Ok(None);
        }
        let image = ImageData::from_bytes(bytes).map_err(|e| Error::Image(e.to_string()))?;
        // A JPEG is taken as it is, so reading it again costs nothing but its copy. The
        // document that was read holds one for each place too, and has its own limit.
        if image.format != ImageFormat::Jpeg {
            self.pictures.insert(bytes.to_vec(), image.clone());
        }
        Ok(Some(image))
    }
}

#[cfg(test)]
#[path = "_tests/conversion__tests.rs"]
mod tests;
