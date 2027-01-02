//! Painting — emit PDF content streams from a [`PaginatedDocument`].
//!
//! This is the bridge between layout and pagination (geometry) and
//! PDF emission (`pdf_oxide::writer`). PAINT walks each page
//! fragment, resolves box styles to colours/fonts, and emits draw
//! commands via the existing ContentStreamBuilder primitives.
//!
//! What it paints:
//! - Background colours and borders (each side in its width and colour) of
//!   boxes, the parts of inline elements on each line, and the collapsed
//!   borders of tables.
//! - Boxes in stacking order: `z-index` makes stacking contexts (CSS 2.1
//!   Appendix E).
//! - Text content from `BoxKind::Text` rendered via the registered
//!   embedded font (falls back to Helvetica Base-14 if no font is
//!   registered).
//! - Y-flip from HTML top-down → PDF bottom-up applied once at page
//!   emission so all internal coordinates stay top-down.
//!
//! Out of scope (lands when caller wires them up):
//! - Gradients (`shading.rs` is ready in writer/ but not wired in).
//! - Shadows + opacity via ExtGState soft masks.
//! - Transforms (`cm` operator already in ContentStreamBuilder).

use crate::elements::{
    ColorSpace as ElemColorSpace, ContentElement, ImageContent, ImageFormat as ElemImageFormat,
};
use crate::geometry::Rect;
use crate::html_css::css::{parse_color, parse_property, CalcContext, ComputedStyles, Value};
use crate::html_css::layout::{
    border_sides, BorderSide, BorderStyle, BoxKind, BoxTree, CollapsedBorder,
};
use crate::html_css::paginate::{PageFragment, PaginatedDocument};
use crate::writer::{ImageData, PageBuilder, PdfWriter};

/// Read `opacity: <number>` from a [`ComputedStyles`]. Returns `1.0`
/// (fully opaque) when the property is absent or unparseable. Values
/// are clamped to `[0, 1]` per CSS Color L4 §3.2.
pub fn opacity_for(styles: &ComputedStyles<'_>) -> f32 {
    let Some(rv) = styles.get("opacity") else {
        return 1.0;
    };
    use crate::html_css::css::parser::ComponentValue;
    use crate::html_css::css::tokenizer::Token;
    for cv in &rv.value {
        if let ComponentValue::Token(token) = cv {
            match token {
                Token::Number(n) => return (n.value as f32).clamp(0.0, 1.0),
                Token::Percentage(n) => return ((n.value as f32) / 100.0).clamp(0.0, 1.0),
                _ => {},
            }
        }
    }
    1.0
}

/// Read `transform: translate*(…)` from a [`ComputedStyles`] and return
/// the resulting `(dx, dy)` in CSS pixels. Other transform functions
/// (scale, rotate, matrix, skew) are not applied. Absent / `none` / unsupported → `(0.0, 0.0)`.
pub fn translate_offset_for(styles: &ComputedStyles<'_>) -> (f32, f32) {
    let Some(rv) = styles.get("transform") else {
        return (0.0, 0.0);
    };
    use crate::html_css::css::parser::ComponentValue;
    use crate::html_css::css::tokenizer::Token;
    let mut dx = 0.0;
    let mut dy = 0.0;
    for cv in &rv.value {
        let ComponentValue::Function { name, body } = cv else {
            continue;
        };
        let lower = name.to_ascii_lowercase();
        // Collect numeric (value, is_length) tuples separated by commas.
        let mut parts: Vec<f32> = Vec::new();
        for inner in body.iter() {
            if let ComponentValue::Token(t) = inner {
                // A length is in px whatever its unit; a value that is not
                // finite, or a unit that is not a length, moves nothing.
                let found = match t {
                    Token::Dimension { value, unit } => crate::html_css::css::Unit::parse(unit)
                        .map(|u| {
                            u.to_px(
                                value.value as f32,
                                &crate::html_css::css::CalcContext::default(),
                            )
                        }),
                    Token::Number(n) => Some(n.value as f32),
                    _ => None,
                };
                if let Some(v) = found.filter(|v| v.is_finite()) {
                    parts.push(v);
                }
            }
        }
        match lower.as_str() {
            "translatex" => {
                if let Some(&v) = parts.first() {
                    dx += v;
                }
            },
            "translatey" => {
                if let Some(&v) = parts.first() {
                    dy += v;
                }
            },
            "translate" => {
                if let Some(&v) = parts.first() {
                    dx += v;
                }
                if let Some(&v) = parts.get(1) {
                    dy += v;
                }
            },
            _ => {},
        }
    }
    (dx, dy)
}

/// Decode an HTML `<img src=…>` value to a raw image byte buffer.
///
/// The current implementation supports inline `data:` URIs only (both `;base64,` and
/// percent-encoded plain payloads); external URLs and filesystem
/// paths return `None`. Whoever drives `paint_document` is free to
/// resolve those themselves and hand `PaintImage { data }` directly
/// via the `image_for` callback.
pub fn decode_image_src(src: &str) -> Option<Vec<u8>> {
    let trimmed = src.trim();
    let rest = trimmed.strip_prefix("data:")?;
    // `data:[<mediatype>][;base64],<data>` — we don't care about the
    // mediatype since `ImageData::from_bytes` sniffs the magic bytes.
    let comma = rest.find(',')?;
    let meta = &rest[..comma];
    let payload = &rest[comma + 1..];
    if meta.split(';').any(|s| s.eq_ignore_ascii_case("base64")) {
        use base64::Engine as _;
        base64::engine::general_purpose::STANDARD
            .decode(payload.as_bytes())
            .ok()
    } else {
        // Percent-encoded plain data. Decode %XX triples to bytes;
        // everything else passes through as-is.
        let mut out = Vec::with_capacity(payload.len());
        let bytes = payload.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            if bytes[i] == b'%' && i + 2 < bytes.len() {
                let hi = (bytes[i + 1] as char).to_digit(16)?;
                let lo = (bytes[i + 2] as char).to_digit(16)?;
                out.push(((hi << 4) | lo) as u8);
                i += 3;
            } else {
                out.push(bytes[i]);
                i += 1;
            }
        }
        Some(out)
    }
}

/// How many pixels the `<img>` data URIs of one conversion may decode in
/// total (**ours, not the specification's**: HTML sets no such limit).
///
/// Each image is capped on its own by the decoder (512 MiB of pixels), but a
/// document of many images each under that cap decodes them one after the
/// other and holds each one's recompressed data until the PDF is written; a
/// few dozen 8000 x 8000 images exhaust memory and time. 2^28 pixels (a
/// 16 384 x 16 384 image, or about 20 photographs of 12 megapixels) is far
/// more than a document that is meant to be printed carries.
pub(crate) const MAX_TOTAL_IMAGE_PIXELS: u64 = 1 << 28;

/// The running total of pixels the `<img>` sources of one conversion take
/// (a JPEG is embedded as it is, but is charged the same, which only errs on
/// the cautious side).
///
/// An image that would take the total past [`MAX_TOTAL_IMAGE_PIXELS`] is
/// refused ([`ImageBudget::admit`] is `false`) and [`ImageBudget::check`]
/// then reports the conversion as failed: the box is never silently left
/// empty while the rest of the document looks complete.
#[derive(Debug, Default)]
pub(crate) struct ImageBudget {
    used: std::cell::Cell<u64>,
    refused: std::cell::Cell<Option<u64>>,
}

impl ImageBudget {
    /// An empty budget.
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Take the pixels of the image in `bytes` (PNG or JPEG) from the budget.
    /// `false` when they do not fit. An image whose header cannot be read
    /// counts as no pixels here; the decoder then rejects it on its own.
    pub(crate) fn admit(&self, bytes: &[u8]) -> bool {
        // After a refusal the conversion fails, so no later image is decoded.
        if self.refused.get().is_some() {
            return false;
        }
        let Some(pixels) = image_pixels(bytes) else {
            return true;
        };
        let total = self.used.get().saturating_add(pixels);
        if total > MAX_TOTAL_IMAGE_PIXELS {
            self.refused.set(Some(total));
            return false;
        }
        self.used.set(total);
        true
    }

    /// `Err` when an image was refused for the budget.
    pub(crate) fn check(&self) -> crate::Result<()> {
        match self.refused.get() {
            None => Ok(()),
            Some(total) => Err(crate::Error::InvalidOperation(format!(
                "the <img> data URIs would take the conversion to {total} pixels, more than the \
                 {MAX_TOTAL_IMAGE_PIXELS} a conversion accepts"
            ))),
        }
    }
}

/// `width * height` read from the header of a PNG or JPEG, without decoding.
/// Other formats are not decoded by the writer, so they cost nothing here.
fn image_pixels(bytes: &[u8]) -> Option<u64> {
    let (w, h) = image_dimensions(bytes)?;
    Some(u64::from(w) * u64::from(h))
}

/// The size in pixels read from the header of a PNG or JPEG, without
/// decoding it; `None` for another format, which the writer does not embed.
pub(crate) fn image_dimensions(bytes: &[u8]) -> Option<(u32, u32)> {
    let reader = image::ImageReader::new(std::io::Cursor::new(bytes))
        .with_guessed_format()
        .ok()?;
    if !matches!(reader.format(), Some(image::ImageFormat::Png | image::ImageFormat::Jpeg)) {
        return None;
    }
    reader.into_dimensions().ok()
}

/// Opaque handle returned by the `image_for` callback. The API layer
/// decodes each `<img>` source (data-URI / file path / raw bytes) into
/// one of these; PAINT just places it.
#[derive(Debug, Clone)]
pub struct PaintImage {
    /// Decoded image ready for embedding.
    pub data: ImageData,
}

/// Most bytes of `::before` and `::after` text painted into a document. The
/// stylesheet states it once and every element it matches repeats it.
const MAX_GENERATED_TEXT_BYTES: usize = 16 * 1024 * 1024;

/// The generated content of a box, which belongs to the box and not to each of
/// the pages it reaches: the marker and `::before` are painted where the box
/// starts and `::after` where it ends.
struct GeneratedContent {
    /// The first and last page each box is painted on.
    pages: std::collections::HashMap<u32, (usize, usize)>,
    /// How many more bytes of text are painted.
    left: usize,
}

impl GeneratedContent {
    fn of(doc: &PaginatedDocument) -> Self {
        let mut pages = std::collections::HashMap::new();
        for page in &doc.pages {
            for painted in &page.boxes {
                pages
                    .entry(painted.box_id)
                    .or_insert((page.page_index, page.page_index))
                    .1 = page.page_index;
            }
        }
        Self {
            pages,
            left: MAX_GENERATED_TEXT_BYTES,
        }
    }

    fn starts_on(&self, box_id: u32, page: usize) -> bool {
        self.pages.get(&box_id).is_some_and(|pages| pages.0 == page)
    }

    fn ends_on(&self, box_id: u32, page: usize) -> bool {
        self.pages.get(&box_id).is_some_and(|pages| pages.1 == page)
    }

    /// As much of `text` as is still painted.
    fn take<'t>(&mut self, text: &'t str) -> &'t str {
        let taken = crate::utils::safe_prefix(text, self.left);
        self.left -= taken.len();
        if taken.len() < text.len() {
            crate::html_css::layout::taffy_style::warn_once(
                "the document has more generated content (::before, ::after) than is painted; \
                 the rest is left out"
                    .into(),
            );
        }
        taken
    }
}

/// Emit `doc` to `writer`, one page per [`PageFragment`].
///
/// `style_for` returns the cascaded computed style for a given box id
/// (the API layer wires this from the cascade output).
/// `font_resource_name` is the registered embedded-font resource name
/// returned by `PdfWriter::register_embedded_font` — every text box
/// uses it for now.
pub fn paint_document<'sty>(
    writer: &mut PdfWriter,
    doc: &PaginatedDocument,
    tree: &BoxTree,
    style_for: impl Fn(u32) -> Option<ComputedStyles<'sty>>,
    font_resource_name: &str,
    font_size_px: f32,
    link_href_for: impl Fn(u32) -> Option<String>,
    marker_for: impl Fn(u32) -> Option<String>,
    font_for_box: impl Fn(u32) -> Option<String>,
    pseudo_before_for: impl Fn(u32) -> Option<String>,
    pseudo_after_for: impl Fn(u32) -> Option<String>,
    image_for: impl Fn(u32) -> Option<PaintImage>,
) {
    // The styles of a box are asked for by every box below it, and a tall box is painted
    // on each page it reaches, so each is taken from the caller once.
    let style_cache: std::cell::RefCell<
        std::collections::HashMap<u32, Option<std::rc::Rc<ComputedStyles<'sty>>>>,
    > = std::cell::RefCell::new(std::collections::HashMap::new());
    let cached = |id: u32| -> Option<std::rc::Rc<ComputedStyles<'sty>>> {
        style_cache
            .borrow_mut()
            .entry(id)
            .or_insert_with(|| style_for(id).map(std::rc::Rc::new))
            .clone()
    };
    let canvas = canvas_background(tree, &cached);
    let mut memo = PaintMemo::default();
    let mut found = FoundText::new();
    let mut generated = GeneratedContent::of(doc);
    for page in &doc.pages {
        let mut page_builder =
            writer.add_page(doc.config.width_px * PT_PER_PX, doc.config.height_px * PT_PER_PX);
        paint_page(
            &mut PxPage {
                inner: &mut page_builder,
            },
            page,
            tree,
            doc.config.width_px,
            doc.config.height_px,
            doc.config.margin_px.left,
            doc.config.margin_px.top,
            canvas,
            &cached,
            &mut memo,
            &mut found,
            font_resource_name,
            font_size_px,
            &link_href_for,
            &marker_for,
            &font_for_box,
            &pseudo_before_for,
            &pseudo_after_for,
            &mut generated,
            &image_for,
            doc,
        );
    }
}

/// Points per CSS px: 1in = 96px = 72pt (CSS Values 4 §6.2).
const PT_PER_PX: f32 = 0.75;

/// A page drawn in CSS px. Layout measures in px and PDF in points, so every
/// coordinate and size is converted here, once, on its way to the writer.
struct PxPage<'p, 'w> {
    inner: &'p mut PageBuilder<'w>,
}

impl PxPage<'_, '_> {
    fn rect(x: f32, y: f32, width: f32, height: f32) -> Rect {
        Rect::new(x * PT_PER_PX, y * PT_PER_PX, width * PT_PER_PX, height * PT_PER_PX)
    }

    #[allow(clippy::too_many_arguments)]
    fn fill_rect_colored(&mut self, x: f32, y: f32, w: f32, h: f32, r: f32, g: f32, b: f32) {
        let pt = Self::rect(x, y, w, h);
        self.inner
            .fill_rect_colored(pt.x, pt.y, pt.width, pt.height, r, g, b);
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_hline_colored(
        &mut self,
        x: f32,
        y: f32,
        w: f32,
        thickness: f32,
        r: f32,
        g: f32,
        b: f32,
    ) {
        self.inner.draw_hline_colored(
            x * PT_PER_PX,
            y * PT_PER_PX,
            w * PT_PER_PX,
            thickness * PT_PER_PX,
            r,
            g,
            b,
        );
    }

    fn set_fill_color(&mut self, r: f32, g: f32, b: f32) {
        self.inner.set_fill_color(r, g, b);
    }

    fn begin_synthetic_bold(&mut self, width: f32, r: f32, g: f32, b: f32) {
        self.inner.begin_synthetic_bold(width * PT_PER_PX, r, g, b);
    }

    fn end_synthetic_bold(&mut self) {
        self.inner.end_synthetic_bold();
    }

    fn add_embedded_text(&mut self, text: &str, x: f32, y: f32, font: &str, size: f32) {
        self.inner
            .add_embedded_text(text, x * PT_PER_PX, y * PT_PER_PX, font, size * PT_PER_PX);
    }

    #[cfg(feature = "system-fonts")]
    fn add_shaped_embedded_text(
        &mut self,
        text: &str,
        x: f32,
        y: f32,
        font: &str,
        size: f32,
        direction: crate::writer::ShapeDirection,
    ) {
        self.inner.add_shaped_embedded_text(
            text,
            x * PT_PER_PX,
            y * PT_PER_PX,
            font,
            size * PT_PER_PX,
            direction,
        );
    }

    fn link(&mut self, rect: Rect, href: String) {
        self.inner
            .link(Self::rect(rect.x, rect.y, rect.width, rect.height), href);
    }

    fn add_image(&mut self, mut image: ImageContent) {
        let b = image.bbox;
        image.bbox = Self::rect(b.x, b.y, b.width, b.height);
        self.inner.add_element(&ContentElement::Image(image));
    }
}

/// CSS 2.1 §14.2 / CSS Backgrounds 3 §3.11.2 canvas background
/// propagation: the root element's `background-color` is propagated to
/// the page canvas; if the root's is transparent/absent, the `body`
/// element's is used. Returns the opaque RGB to paint over the whole
/// page, or `None` if both are transparent/absent.
fn canvas_background<'sty>(
    tree: &BoxTree,
    style_for: &impl Fn(u32) -> Option<std::rc::Rc<ComputedStyles<'sty>>>,
) -> Option<(f32, f32, f32)> {
    fn bg_of(styles: &ComputedStyles<'_>) -> Option<(f32, f32, f32)> {
        let rv = styles.get("background-color")?;
        let color = parse_color(&rv.value, "background-color").ok()?;
        (color.a > 0.01).then_some((color.r, color.g, color.b))
    }
    let first_element_child = |id: u32| {
        tree.get(id)
            .children
            .iter()
            .copied()
            .find(|&c| tree.get(c).element.is_some())
    };
    let tag_is = |id: u32, name: &str| tree.get(id).tag.as_deref() == Some(name);
    // `BoxTree::ROOT` is the anonymous initial containing block; the root
    // element's box is its first element child. Only `html` and `body`
    // propagate (CSS 2.1 §14.2): a fragment parsed without them has a
    // paragraph there, whose background is its own.
    let root = first_element_child(BoxTree::ROOT)?;
    if tag_is(root, "html") {
        if let Some(rgb) = style_for(root).as_deref().and_then(bg_of) {
            return Some(rgb);
        }
        let body = tree
            .get(root)
            .children
            .iter()
            .copied()
            .find(|&c| tag_is(c, "body"))?;
        return style_for(body).as_deref().and_then(bg_of);
    }
    if tag_is(root, "body") {
        return style_for(root).as_deref().and_then(bg_of);
    }
    None
}

/// What each text box looks like, which is found by walking its ancestors, so it is found
/// once per box however many pieces it has; `None` for one that is not shown.
type FoundText =
    std::collections::HashMap<u32, Option<((f32, f32), TextLook, Option<String>, Option<String>)>>;

fn paint_page<'sty>(
    page_builder: &mut PxPage<'_, '_>,
    fragment: &PageFragment,
    tree: &BoxTree,
    page_width_px: f32,
    page_height_px: f32,
    margin_left: f32,
    margin_top: f32,
    canvas: Option<(f32, f32, f32)>,
    cached: &impl Fn(u32) -> Option<std::rc::Rc<ComputedStyles<'sty>>>,
    memo: &mut PaintMemo,
    found: &mut FoundText,
    font_resource_name: &str,
    font_size_px: f32,
    link_href_for: &impl Fn(u32) -> Option<String>,
    marker_for: &impl Fn(u32) -> Option<String>,
    font_for_box: &impl Fn(u32) -> Option<String>,
    pseudo_before_for: &impl Fn(u32) -> Option<String>,
    pseudo_after_for: &impl Fn(u32) -> Option<String>,
    generated: &mut GeneratedContent,
    image_for: &impl Fn(u32) -> Option<PaintImage>,
    doc: &PaginatedDocument,
) {
    let in_lines = &doc.in_lines;
    // CSS 2.1 §14.2 / CSS Backgrounds 3 §3.11.2 — canvas background
    // propagation: the root element's `background-color` (or, if that
    // is transparent, the `body` element's) is propagated to the page
    // canvas and painted over the *entire* page, under all content.
    if let Some((r, g, b)) = canvas {
        page_builder.fill_rect_colored(0.0, 0.0, page_width_px, page_height_px, r, g, b);
    }
    for item in paint_order(fragment, tree, cached) {
        let pb = match item {
            PaintItem::Box(i) => &fragment.boxes[i],
            PaintItem::Line(i) => {
                paint_line(
                    page_builder,
                    &fragment.text_lines[i],
                    tree,
                    cached,
                    memo,
                    found,
                    page_height_px,
                    margin_left,
                    margin_top,
                    font_resource_name,
                    font_size_px,
                    font_for_box,
                    link_href_for,
                );
                continue;
            },
        };
        let node = tree.get(pb.box_id);
        // CSS `opacity` + `transform: translate*(…)`. Translate is applied as
        // a pre-paint offset (correct for all leaf emissions — text, images,
        // links); opacity <= 0.01 on ANY ancestor skips the box entirely, so
        // text children of a hidden element stay invisible too.
        let Some((tx, ty)) = ancestor_effects(memo, tree, cached, pb.box_id) else {
            continue;
        };
        // Convert top-down (HTML) y to bottom-up (PDF) y.
        let abs_x = margin_left + pb.local.x + tx;
        let abs_top_y = margin_top + pb.local.y + ty;
        let pdf_y = page_height_px - abs_top_y - pb.local.height;

        // An inline element is painted from the parts of it its lines hold
        // (under each line's text). One that is in no line (the inline child
        // of a flex container, say) has only a placeholder extent here, so its
        // background, border or generated text would be painted in the wrong
        // place: they are left out, and that is said.
        let inline_element = node.element.is_some()
            && matches!(node.outside, crate::html_css::layout::DisplayOutside::Inline)
            && matches!(node.inside, crate::html_css::layout::DisplayInside::Flow)
            && !matches!(node.tag.as_deref(), Some("img" | "svg" | "canvas" | "video"));
        let placeholder = inline_element && !in_lines.contains(&pb.box_id);
        if placeholder {
            if let Some(styles) = cached(pb.box_id) {
                let decorated = styles.get("background-color").is_some()
                    || border_sides(&styles, &CalcContext::default())
                        .iter()
                        .any(|b| b.width > 0.0);
                if decorated {
                    crate::html_css::layout::taffy_style::warn_once(
                        "the background or border of an inline element is not painted: it has no \
                         box of its own in this layout"
                            .into(),
                    );
                }
            }
        }

        // Fill background-color if any.
        if let Some(styles) = node
            .element
            .filter(|_| !inline_element)
            .and_then(|_| cached(pb.box_id))
        {
            if let Some(rv) = styles.get("background-color") {
                if let Ok(color) = parse_color(&rv.value, "background-color") {
                    if color.a > 0.01 && pb.local.width > 0.0 && pb.local.height > 0.0 {
                        page_builder.fill_rect_colored(
                            abs_x,
                            pdf_y,
                            pb.local.width,
                            pb.local.height,
                            color.r,
                            color.g,
                            color.b,
                        );
                    }
                }
            }
            // Borders: each side in its width and colour (CSS Backgrounds 3
            // §3); a cell of a collapsed table draws the border that won
            // where it meets its neighbours, and the table none of its own.
            let current = text_look(memo, tree, cached, pb.box_id, font_size_px)
                .color
                .unwrap_or([0.0, 0.0, 0.0]);
            let area = (abs_x, abs_top_y, pb.local.width, pb.local.height);
            if let Some(cell) = doc.collapsed.get(&pb.box_id) {
                paint_collapsed_border(page_builder, page_height_px, area, cell, current);
            } else if !doc.collapsed_tables.contains(&pb.box_id) {
                let sides = border_sides(&styles, &CalcContext::default());
                paint_border(page_builder, page_height_px, area, &sides, [true; 4], current);
            }
        }

        let box_font = font_for_box(pb.box_id);
        let box_font_name: &str = box_font.as_deref().unwrap_or(font_resource_name);

        // Per-element CSS properties — walk up to the nearest ancestor
        // with each declaration, falling back to sensible defaults.
        let look = text_look(memo, tree, cached, pb.box_id, font_size_px);
        let box_font_size_px = look.size;

        // List marker — bullet or number drawn at the top-left of the
        // <li> box, offset into the gutter to the left of the content.
        let starts_here = generated.starts_on(pb.box_id, fragment.page_index);
        let marker = starts_here.then(|| marker_for(pb.box_id)).flatten();
        if let Some(marker) = marker {
            if !marker.is_empty() {
                let marker_pdf_y = page_height_px - abs_top_y - box_font_size_px;
                let marker_x = (abs_x - box_font_size_px * 1.2).max(0.0);
                page_builder.add_embedded_text(
                    &marker,
                    marker_x,
                    marker_pdf_y,
                    box_font_name,
                    box_font_size_px,
                );
            }
        }

        // Link annotation — paint a clickable rect over the box if
        // the API layer says its DOM element is an `<a href=…>`.
        if let Some(href) = link_href_for(pb.box_id) {
            if !href.is_empty()
                && pb.local.width > 0.0
                && pb.local.height > 0.0
                && !in_lines.contains(&pb.box_id)
            {
                page_builder.link(Rect::new(abs_x, pdf_y, pb.local.width, pb.local.height), href);
            }
        }

        // <img> element — emit ImageContent at the box's placed rect.
        // The API layer decodes `src` (data-URI / file path) into a
        // PaintImage; PAINT just places it. Width/height follow the
        // box geometry from layout so CSS width/height + intrinsic
        // aspect already flowed through.
        if node.element.is_some() {
            if let Some(img) = image_for(pb.box_id) {
                let width = if pb.local.width > 0.0 {
                    pb.local.width
                } else {
                    img.data.width as f32
                };
                let height = if pb.local.height > 0.0 {
                    pb.local.height
                } else {
                    img.data.height as f32
                };
                let img_pdf_y = page_height_px - abs_top_y - height;
                let content = ImageContent {
                    bbox: Rect::new(abs_x, img_pdf_y, width, height),
                    format: match img.data.format {
                        crate::writer::ImageFormat::Jpeg => ElemImageFormat::Jpeg,
                        crate::writer::ImageFormat::Png => ElemImageFormat::Png,
                        crate::writer::ImageFormat::Raw => ElemImageFormat::Raw,
                    },
                    data: img.data.data.clone(),
                    width: img.data.width,
                    height: img.data.height,
                    bits_per_component: img.data.bits_per_component,
                    color_space: match img.data.color_space {
                        crate::writer::ColorSpace::DeviceGray => ElemColorSpace::Gray,
                        crate::writer::ColorSpace::DeviceRGB => ElemColorSpace::RGB,
                        crate::writer::ColorSpace::DeviceCMYK => ElemColorSpace::CMYK,
                    },
                    reading_order: None,
                    alt_text: None,
                    horizontal_dpi: None,
                    vertical_dpi: None,
                    // Carry the PNG alpha / soft-mask forward so the
                    // writer can emit a real /SMask XObject; without
                    // this the transparency is silently dropped.
                    soft_mask: img.data.soft_mask.clone(),
                    matrix: None,
                    is_artifact: false,
                    colour_data: None,
                };
                page_builder.add_image(content);
            }
        }

        // ::before / ::after generated content. For the first
        // cut we place the generated text at the top-left (before) and
        // bottom-left (after) of the host box. A real inline-box
        // generator would splice them into the inline formatter's run
        // list — this is good enough to visualise content declarations
        // and to satisfy e2e assertions that check for the string.
        if placeholder
            && (pseudo_before_for(pb.box_id).is_some() || pseudo_after_for(pb.box_id).is_some())
        {
            crate::html_css::layout::taffy_style::warn_once(
                "generated content (::before, ::after) of an inline element is not painted: it \
                 has no box of its own in this layout"
                    .into(),
            );
        }
        let generates = node.element.is_some() && !inline_element;
        if generates && starts_here {
            if let Some(before) = pseudo_before_for(pb.box_id) {
                let before = generated.take(&before);
                if !before.is_empty() {
                    let y = page_height_px - abs_top_y - box_font_size_px;
                    page_builder.add_embedded_text(
                        before,
                        abs_x,
                        y,
                        box_font_name,
                        box_font_size_px,
                    );
                }
            }
        }
        if generates && generated.ends_on(pb.box_id, fragment.page_index) {
            if let Some(after) = pseudo_after_for(pb.box_id) {
                let after = generated.take(&after);
                if !after.is_empty() {
                    let y = page_height_px - abs_top_y - pb.local.height;
                    page_builder.add_embedded_text(
                        after,
                        abs_x,
                        y,
                        box_font_name,
                        box_font_size_px,
                    );
                }
            }
        }

        // Text content. Text set in a block's lines is painted from the lines.
        if let BoxKind::Text(s) = &node.kind {
            if !s.trim().is_empty() && !in_lines.contains(&pb.box_id) {
                // A text box that no line holds is placed at the top of its
                // box, its baseline a font size below.
                let text_pdf_y = page_height_px - abs_top_y - box_font_size_px;
                paint_text_run(
                    page_builder,
                    s,
                    abs_x,
                    text_pdf_y,
                    pb.local.width.max(box_font_size_px * 0.5),
                    box_font_size_px,
                    box_font_name,
                    &look,
                );
            }
        }
    }
}

/// One thing [`paint_page`] paints: a box of the page, or a line of text.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PaintItem {
    Box(usize),
    Line(usize),
}

/// The `z-index` of a box that it applies to: a positioned box, or an item
/// of a flex or grid container (CSS 2.1 §9.9.1, CSS Flexbox 1 §4.3). Such a
/// box makes a stacking context; `auto` makes none.
fn stacking_z<'sty>(
    tree: &BoxTree,
    style_for: &impl Fn(u32) -> Option<std::rc::Rc<ComputedStyles<'sty>>>,
    id: u32,
) -> Option<i32> {
    use crate::html_css::css::parser::ComponentValue;
    use crate::html_css::css::tokenizer::Token;
    let node = tree.get(id);
    node.element?;
    let styles = style_for(id)?;
    let z = styles
        .get("z-index")?
        .value
        .iter()
        .find_map(|cv| match cv {
            ComponentValue::Token(Token::Number(n)) if n.is_integer => {
                Some(n.value.clamp(i32::MIN as f64, i32::MAX as f64) as i32)
            },
            _ => None,
        })?;
    let positioned = styles.get("position").is_some_and(|rv| {
        rv.value.iter().any(|cv| {
            matches!(cv, ComponentValue::Token(Token::Ident(s))
                if ["relative", "absolute", "fixed", "sticky"].iter().any(|k| s.eq_ignore_ascii_case(k)))
        })
    });
    let item = node.parent.is_some_and(|p| {
        matches!(
            tree.get(p).inside,
            crate::html_css::layout::DisplayInside::Flex
                | crate::html_css::layout::DisplayInside::Grid
        )
    });
    (positioned || item).then_some(z)
}

/// Whether a box floats: `float` other than `none`, and not positioned
/// absolutely (CSS 2.1 §9.7).
fn box_floats<'sty>(
    tree: &BoxTree,
    style_for: &impl Fn(u32) -> Option<std::rc::Rc<ComputedStyles<'sty>>>,
    id: u32,
) -> bool {
    if tree.get(id).element.is_none() {
        return false;
    }
    let Some(styles) = style_for(id) else {
        return false;
    };
    let word = |prop: &str| {
        styles.get(prop).and_then(|rv| {
            rv.value.iter().find_map(|cv| match cv {
                crate::html_css::css::parser::ComponentValue::Token(
                    crate::html_css::css::tokenizer::Token::Ident(s),
                ) => Some(s.to_ascii_lowercase()),
                _ => None,
            })
        })
    };
    matches!(word("float").as_deref(), Some("left" | "right"))
        && !matches!(word("position").as_deref(), Some("absolute" | "fixed"))
}

/// The order the boxes and lines of a page are painted in (CSS 2.1 Appendix
/// E, for the stacking contexts `z-index` makes): within a stacking context,
/// its own box, then the contexts in it of negative `z-index`, then its
/// other boxes and its lines, then the contexts of zero or positive
/// `z-index`, each in order of `z-index` and then of the document. With no
/// stacking context on the page, every box in document order and then every
/// line.
fn paint_order<'sty>(
    fragment: &PageFragment,
    tree: &BoxTree,
    style_for: &impl Fn(u32) -> Option<std::rc::Rc<ComputedStyles<'sty>>>,
) -> Vec<PaintItem> {
    use std::collections::HashMap;
    // The stacking context each box is in: the nearest of itself and its
    // ancestors that makes one; `None` is the page's.
    let mut context: HashMap<u32, Option<u32>> = HashMap::new();
    let mut z: HashMap<u32, i32> = HashMap::new();
    let mut context_of = |id: u32, context: &mut HashMap<u32, Option<u32>>| -> Option<u32> {
        let mut chain: Vec<u32> = Vec::new();
        let mut cur = Some(id);
        let mut found: Option<u32> = None;
        while let Some(b) = cur {
            if let Some(&known) = context.get(&b) {
                found = known;
                break;
            }
            chain.push(b);
            if let Some(level) = stacking_z(tree, style_for, b) {
                z.insert(b, level);
                found = Some(b);
                break;
            }
            cur = tree.get(b).parent;
        }
        for b in chain {
            context.insert(b, found);
        }
        found
    };
    let box_context: Vec<Option<u32>> = fragment
        .boxes
        .iter()
        .map(|pb| context_of(pb.box_id, &mut context))
        .collect();
    let line_context: Vec<Option<u32>> = fragment
        .text_lines
        .iter()
        .map(|l| context_of(l.block, &mut context))
        .collect();
    // Floats, with what is in them, are painted after the other blocks of
    // their stacking context and before its lines (Appendix E, steps 4, 5
    // and 7).
    let mut floating: HashMap<u32, bool> = HashMap::new();
    let mut in_float = |id: u32| -> bool {
        let mut chain: Vec<u32> = Vec::new();
        let mut cur = Some(id);
        let mut found = false;
        while let Some(b) = cur {
            if let Some(&known) = floating.get(&b) {
                found = known;
                break;
            }
            chain.push(b);
            if box_floats(tree, style_for, b) {
                found = true;
                break;
            }
            cur = tree.get(b).parent;
        }
        for b in chain {
            floating.insert(b, found);
        }
        found
    };
    let box_order: Vec<usize> = {
        let floats: Vec<bool> = fragment
            .boxes
            .iter()
            .map(|pb| in_float(pb.box_id))
            .collect();
        (0..fragment.boxes.len())
            .filter(|&i| !floats[i])
            .chain((0..fragment.boxes.len()).filter(|&i| floats[i]))
            .collect()
    };
    if box_context.iter().chain(&line_context).all(Option::is_none) {
        return box_order
            .into_iter()
            .map(PaintItem::Box)
            .chain((0..fragment.text_lines.len()).map(PaintItem::Line))
            .collect();
    }
    let mut own: HashMap<Option<u32>, (Vec<usize>, Vec<usize>)> = HashMap::new();
    for &i in &box_order {
        own.entry(box_context[i]).or_default().0.push(i);
    }
    for (i, c) in line_context.iter().enumerate() {
        own.entry(*c).or_default().1.push(i);
    }
    // The context each context is in, for every context with something here
    // and each one around it.
    let mut children: HashMap<Option<u32>, Vec<u32>> = HashMap::new();
    let mut seen: std::collections::HashSet<u32> = std::collections::HashSet::new();
    let mut pending: Vec<u32> = own.keys().filter_map(|c| *c).collect();
    while let Some(c) = pending.pop() {
        if !seen.insert(c) {
            continue;
        }
        let outer = tree.get(c).parent.and_then(|p| context_of(p, &mut context));
        children.entry(outer).or_default().push(c);
        if let Some(o) = outer {
            pending.push(o);
        }
    }
    let mut order: Vec<PaintItem> =
        Vec::with_capacity(fragment.boxes.len() + fragment.text_lines.len());
    // Depth-first, with an explicit stack: `Enter` paints a context.
    enum Step {
        Enter(Option<u32>),
        Rest(Option<u32>),
    }
    let sorted = |c: Option<u32>, negative: bool| -> Vec<u32> {
        let mut v: Vec<u32> = children
            .get(&c)
            .map(|v| {
                v.iter()
                    .copied()
                    .filter(|d| (z.get(d).copied().unwrap_or(0) < 0) == negative)
                    .collect()
            })
            .unwrap_or_default();
        v.sort_by_key(|d| (z.get(d).copied().unwrap_or(0), *d));
        v
    };
    let mut stack: Vec<Step> = vec![Step::Enter(None)];
    while let Some(step) = stack.pop() {
        match step {
            Step::Enter(c) => {
                let (boxes, _) = own.get(&c).cloned().unwrap_or_default();
                // The context's own box comes first.
                if let Some(id) = c {
                    for &i in &boxes {
                        if fragment.boxes[i].box_id == id {
                            order.push(PaintItem::Box(i));
                        }
                    }
                }
                stack.push(Step::Rest(c));
                for d in sorted(c, true).into_iter().rev() {
                    stack.push(Step::Enter(Some(d)));
                }
            },
            Step::Rest(c) => {
                let (boxes, lines) = own.get(&c).cloned().unwrap_or_default();
                for i in boxes {
                    if c != Some(fragment.boxes[i].box_id) {
                        order.push(PaintItem::Box(i));
                    }
                }
                order.extend(lines.into_iter().map(PaintItem::Line));
                for d in sorted(c, false).into_iter().rev() {
                    stack.push(Step::Enter(Some(d)));
                }
            },
        }
    }
    order
}

/// Fill a rectangle given top-down in px.
#[allow(clippy::too_many_arguments)]
fn fill_top_down(
    page_builder: &mut PxPage<'_, '_>,
    page_height_px: f32,
    x: f32,
    top: f32,
    w: f32,
    h: f32,
    rgb: [f32; 3],
) {
    if w > 0.0 && h > 0.0 {
        page_builder.fill_rect_colored(x, page_height_px - top - h, w, h, rgb[0], rgb[1], rgb[2]);
    }
}

/// The colour a border side is drawn in: its own, or the box's text colour
/// for `currentColor`; `None` when it is transparent.
fn side_color(side: &BorderSide, current: [f32; 3]) -> Option<[f32; 3]> {
    match side.color {
        Some([r, g, b, a]) => (a > 0.01).then_some([r, g, b]),
        None => Some(current),
    }
}

/// Say, once, that a border style other than solid is drawn solid.
fn warn_style(side: &BorderSide) {
    if side.style != BorderStyle::Solid {
        crate::html_css::layout::taffy_style::warn_once(format!(
            "border-style: {} is painted solid",
            side.style.name()
        ));
    }
}

/// Paint the border of the border box `(x, top, width, height)` (px, top-down):
/// each side, `[top, right, bottom, left]`, that `draw` asks for and that has
/// a width, as a band of its width inside the box.
fn paint_border(
    page_builder: &mut PxPage<'_, '_>,
    page_height_px: f32,
    (x, top, w, h): (f32, f32, f32, f32),
    sides: &[BorderSide; 4],
    draw: [bool; 4],
    current: [f32; 3],
) {
    for (i, side) in sides.iter().enumerate() {
        if !draw[i] || side.width <= 0.0 || !side.style.is_visible() {
            continue;
        }
        let Some(rgb) = side_color(side, current) else {
            continue;
        };
        warn_style(side);
        let bw = side.width;
        let (rx, ry, rw, rh) = match i {
            0 => (x, top, w, bw.min(h)),
            1 => (x + w - bw.min(w), top, bw.min(w), h),
            2 => (x, top + h - bw.min(h), w, bw.min(h)),
            _ => (x, top, bw.min(w), h),
        };
        fill_top_down(page_builder, page_height_px, rx, ry, rw, rh, rgb);
    }
}

/// Paint the collapsed border of a table cell whose border box is
/// `(x, top, width, height)`: the border of each edge is centred on it and
/// drawn once, by the cell below it or to its right — so a cell draws its top
/// and left edges, and its bottom and right ones where they are the table's.
fn paint_collapsed_border(
    page_builder: &mut PxPage<'_, '_>,
    page_height_px: f32,
    (x, top, w, h): (f32, f32, f32, f32),
    cell: &CollapsedBorder,
    current: [f32; 3],
) {
    for (i, side) in cell.sides.iter().enumerate() {
        let draws = i == 0 || i == 3 || cell.outer[i];
        if !draws || side.width <= 0.0 || !side.style.is_visible() {
            continue;
        }
        let Some(rgb) = side_color(side, current) else {
            continue;
        };
        warn_style(side);
        let (bw, half) = (side.width, side.width / 2.0);
        // A horizontal edge reaches across the half of the vertical edges at
        // its ends, so the corners where borders meet are filled.
        let (left, right) = (cell.sides[3].width / 2.0, cell.sides[1].width / 2.0);
        let (rx, ry, rw, rh) = match i {
            0 => (x - left, top - half, w + left + right, bw),
            1 => (x + w - half, top, bw, h),
            2 => (x - left, top + h - half, w + left + right, bw),
            _ => (x - half, top, bw, h),
        };
        fill_top_down(page_builder, page_height_px, rx, ry, rw, rh, rgb);
    }
}

/// Paint one line of text: the background and border of each part of an
/// inline element on it, then each piece of text from the point the inline
/// formatter put it, in the font, colour and decoration of the text box it
/// comes from.
#[allow(clippy::too_many_arguments)]
fn paint_line<'sty>(
    page_builder: &mut PxPage<'_, '_>,
    line: &crate::html_css::layout::TextLine,
    tree: &BoxTree,
    cached: &impl Fn(u32) -> Option<std::rc::Rc<ComputedStyles<'sty>>>,
    memo: &mut PaintMemo,
    found: &mut std::collections::HashMap<
        u32,
        Option<((f32, f32), TextLook, Option<String>, Option<String>)>,
    >,
    page_height_px: f32,
    margin_left: f32,
    margin_top: f32,
    font_resource_name: &str,
    font_size_px: f32,
    font_for_box: &impl Fn(u32) -> Option<String>,
    link_href_for: &impl Fn(u32) -> Option<String>,
) {
    for f in &line.boxes {
        let Some((tx, ty)) = ancestor_effects(memo, tree, cached, f.source) else {
            continue;
        };
        let Some(styles) = cached(f.source) else {
            continue;
        };
        let sides = border_sides(&styles, &CalcContext::default());
        let (pad_top, pad_bottom) = crate::html_css::layout::taffy_style::vertical_padding(
            &styles,
            &CalcContext::default(),
        );
        let top = margin_top + line.y + f.top + ty - pad_top - sides[0].width;
        let height = f.height + pad_top + pad_bottom + sides[0].width + sides[2].width;
        let x = margin_left + f.x + tx;
        if let Some(rv) = styles.get("background-color") {
            if let Ok(color) = parse_color(&rv.value, "background-color") {
                if color.a > 0.01 {
                    fill_top_down(
                        page_builder,
                        page_height_px,
                        x,
                        top,
                        f.width,
                        height,
                        [color.r, color.g, color.b],
                    );
                }
            }
        }
        let current = text_look(memo, tree, cached, f.source, font_size_px)
            .color
            .unwrap_or([0.0, 0.0, 0.0]);
        paint_border(
            page_builder,
            page_height_px,
            (x, top, f.width, height),
            &sides,
            [true, f.last, true, f.first],
            current,
        );
    }
    for piece in &line.pieces {
        if piece.text.trim().is_empty() {
            continue;
        }
        let entry = found.entry(piece.source).or_insert_with(|| {
            let effects = ancestor_effects(memo, tree, cached, piece.source)?;
            Some((
                effects,
                text_look(memo, tree, cached, piece.source, font_size_px),
                font_for_box(piece.source),
                link_href_for(piece.source),
            ))
        });
        let Some(((tx, ty), look, font, href)) = entry.as_ref() else {
            continue;
        };
        let font_name: &str = font.as_deref().unwrap_or(font_resource_name);
        let abs_x = margin_left + piece.x + tx;
        let abs_top_y = margin_top + line.y + ty;
        paint_text_run(
            page_builder,
            &piece.text,
            abs_x,
            page_height_px - abs_top_y - line.baseline,
            piece.width,
            piece.font_size_px,
            font_name,
            look,
        );
        if let Some(href) = href {
            if !href.is_empty() && piece.width > 0.0 {
                page_builder.link(
                    Rect::new(
                        abs_x,
                        page_height_px - abs_top_y - line.height,
                        piece.width,
                        line.height,
                    ),
                    href.clone(),
                );
            }
        }
    }
}

/// Whether the box is painted at all, and how far its ancestors' `transform:
/// translate*(…)` moves it: `None` when it or an ancestor has an `opacity` of
/// 0.01 or less.
fn ancestor_effects<'sty>(
    memo: &mut PaintMemo,
    tree: &BoxTree,
    style_for: &impl Fn(u32) -> Option<std::rc::Rc<ComputedStyles<'sty>>>,
    id: u32,
) -> Option<(f32, f32)> {
    if let Some(found) = memo.effects.get(&id) {
        return *found;
    }
    // The box's own declarations over what it inherits from its parent: a
    // hidden ancestor hides it, and the nearest translate wins.
    let mut out = match tree.get(id).parent {
        Some(parent) => ancestor_effects(memo, tree, style_for, parent),
        None => Some((0.0, 0.0)),
    };
    if out.is_some() && tree.get(id).element.is_some() {
        if let Some(styles) = style_for(id) {
            if opacity_for(&styles) <= 0.01 {
                out = None;
            } else {
                let (dx, dy) = translate_offset_for(&styles);
                if dx != 0.0 || dy != 0.0 {
                    out = Some((dx, dy));
                }
            }
        }
    }
    memo.effects.insert(id, out);
    out
}

/// What is found about a box by walking its ancestors, kept per box so that
/// a document of many boxes under a deep nesting does not walk the nesting
/// once per box.
#[derive(Default)]
struct PaintMemo {
    effects: std::collections::HashMap<u32, Option<(f32, f32)>>,
    looks: std::collections::HashMap<u32, TextLook>,
}

/// How the text of a box looks: found by walking up to the nearest ancestor
/// that declares each property.
#[derive(Clone)]
struct TextLook {
    /// Font size in px.
    size: f32,
    /// Fill colour, unless it is plain black.
    color: Option<[f32; 3]>,
    /// `font-weight` of 600 or more.
    bold: bool,
    /// Bit 0 underline, bit 1 line-through, bit 2 overline.
    decoration: u8,
}

fn text_look<'sty>(
    memo: &mut PaintMemo,
    tree: &BoxTree,
    style_for: &impl Fn(u32) -> Option<std::rc::Rc<ComputedStyles<'sty>>>,
    id: u32,
    default_size_px: f32,
) -> TextLook {
    use crate::html_css::css::parser::ComponentValue;
    use crate::html_css::css::tokenizer::Token;
    if let Some(found) = memo.looks.get(&id) {
        return found.clone();
    }
    // What the parent has, with this box's own declarations over it.
    let mut look = match tree.get(id).parent {
        Some(parent) => text_look(memo, tree, style_for, parent, default_size_px),
        None => TextLook {
            size: default_size_px,
            color: None,
            bold: false,
            decoration: 0,
        },
    };
    if let Some(styles) = style_for(id) {
        // font-size
        // The same resolution layout used to size the lines: against the
        // parent's size, and a value that is not a finite positive length is
        // no declaration.
        if let Some(px) = crate::html_css::layout::taffy_style::declared_font_size(
            &styles,
            look.size,
            &crate::html_css::css::CalcContext::default(),
        ) {
            look.size = px;
        }
        // color (RGB, default black)
        if let Some(rv) = styles.get("color") {
            if let Ok(c) = parse_color(&rv.value, "color") {
                // Only override when not plain black (avoid no-op ops)
                look.color = (c.r != 0.0 || c.g != 0.0 || c.b != 0.0).then_some([c.r, c.g, c.b]);
            }
        }
        // font-weight: 600 or more is bold. With no heavier face to switch
        // to, the glyphs are synthesised bold — filled and stroked (`2 Tr`,
        // §9.3.6) with a line a few hundredths of an em wide — as readers do
        // for a font that has no bold; a `font-weight: bold` rule otherwise
        // painted the same glyphs as normal weight.
        if let Some(rv) = styles.get("font-weight") {
            for cv in &rv.value {
                match cv {
                    ComponentValue::Token(Token::Ident(word)) => {
                        look.bold = matches!(word.to_lowercase().as_str(), "bold" | "bolder");
                        break;
                    },
                    ComponentValue::Token(Token::Number(n)) => {
                        look.bold = n.value >= 600.0;
                        break;
                    },
                    _ => {},
                }
            }
        }
        // text-decoration-line (underline / line-through / overline)
        let mut flags: u8 = 0;
        for prop in &["text-decoration", "text-decoration-line"] {
            if let Some(rv) = styles.get(prop) {
                for cv in &rv.value {
                    if let ComponentValue::Token(Token::Ident(word)) = cv {
                        match word.to_lowercase().as_str() {
                            "underline" => flags |= 1,
                            "line-through" => flags |= 2,
                            "overline" => flags |= 4,
                            _ => {},
                        }
                    }
                }
                if flags != 0 {
                    break;
                }
            }
        }
        if flags != 0 {
            look.decoration = flags;
        }
    }
    memo.looks.insert(id, look.clone());
    look
}

/// Paint one run of text with its baseline at `baseline_pdf_y` (PDF
/// coordinates, in px) and its decoration across `width`.
#[allow(clippy::too_many_arguments)]
fn paint_text_run(
    page_builder: &mut PxPage<'_, '_>,
    text: &str,
    x: f32,
    baseline_pdf_y: f32,
    width: f32,
    size: f32,
    font_name: &str,
    look: &TextLook,
) {
    // Apply CSS color before emitting text.
    if let Some([r, g, b]) = look.color {
        page_builder.set_fill_color(r, g, b);
    }
    if look.bold {
        let [r, g, b] = look.color.unwrap_or([0.0, 0.0, 0.0]);
        page_builder.begin_synthetic_bold(size * 0.03, r, g, b);
    }

    #[cfg(feature = "system-fonts")]
    let routed_shaped = crate::text::bidi::paragraph_is_rtl(text) && {
        page_builder.add_shaped_embedded_text(
            text,
            x,
            baseline_pdf_y,
            font_name,
            size,
            crate::writer::ShapeDirection::Rtl,
        );
        true
    };
    #[cfg(not(feature = "system-fonts"))]
    let routed_shaped = false;
    if !routed_shaped {
        page_builder.add_embedded_text(text, x, baseline_pdf_y, font_name, size);
    }

    if look.bold {
        page_builder.end_synthetic_bold();
    }
    // Reset fill color to black after colored text.
    if look.color.is_some() {
        page_builder.set_fill_color(0.0, 0.0, 0.0);
    }

    // text-decoration: underline / line-through / overline.
    // Stroke color follows the text color (or black).
    let [dr, dg, db] = look.color.unwrap_or([0.0, 0.0, 0.0]);
    let line_thickness = (size * 0.07).max(0.5);
    // underline: ~0.15 em below the baseline
    if look.decoration & 1 != 0 {
        page_builder.draw_hline_colored(
            x,
            baseline_pdf_y - size * 0.15,
            width,
            line_thickness,
            dr,
            dg,
            db,
        );
    }
    // line-through: ~0.35 em above the baseline (≈ mid-x-height)
    if look.decoration & 2 != 0 {
        page_builder.draw_hline_colored(
            x,
            baseline_pdf_y + size * 0.35,
            width,
            line_thickness,
            dr,
            dg,
            db,
        );
    }
    // overline: at the ascender (~0.9 em above baseline)
    if look.decoration & 4 != 0 {
        page_builder.draw_hline_colored(
            x,
            baseline_pdf_y + size * 0.9,
            width,
            line_thickness,
            dr,
            dg,
            db,
        );
    }
}

// ─────────────────────────────────────────────────────────────────────
// Helper for the API layer — read effective body font size from a
// ComputedStyles, falling back to a sensible default.
// ─────────────────────────────────────────────────────────────────────

/// Resolve a body-text `font-size` from the root computed styles. Used
/// by the API layer as a default when the user doesn't set one explicitly.
pub fn resolve_root_font_size_px(root_styles: Option<&ComputedStyles<'_>>) -> f32 {
    let Some(styles) = root_styles else {
        return 16.0;
    };
    let Some(rv) = styles.get("font-size") else {
        return 16.0;
    };
    match parse_property("font-size", &rv.value).ok() {
        Some(Value::Length(l)) => l
            .resolve(&crate::html_css::css::CalcContext::default())
            .unwrap_or(16.0),
        _ => 16.0,
    }
}

#[cfg(test)]
#[path = "_tests/paint__tests.rs"]
mod tests;
