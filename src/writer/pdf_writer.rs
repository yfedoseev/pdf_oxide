//! PDF document writer.
//!
//! Assembles complete PDF documents with proper structure:
//! header, body, xref table, and trailer.

use super::acroform::AcroFormBuilder;
use super::annotation_builder::{AnnotationBuilder, LinkAnnotation};
use super::content_stream::{ContentStreamBuilder, StructElemRecord};
use super::form_fields::{
    CheckboxWidget, ComboBoxWidget, FormFieldEntry, ListBoxWidget, PushButtonWidget,
    RadioButtonGroup, SignatureWidget, TextFieldWidget,
};
use super::freetext::FreeTextAnnotation;
use super::ink::InkAnnotation;
use super::object_serializer::{hoist_appearance_streams, ObjectSerializer};
use super::shape_annotations::{LineAnnotation, PolygonAnnotation, ShapeAnnotation};
use super::special_annotations::{
    CaretAnnotation, FileAttachmentAnnotation, FileAttachmentIcon, PopupAnnotation,
    RedactAnnotation,
};
use super::stamp::{StampAnnotation, StampType};
use super::text_annotations::TextAnnotation;
use super::text_markup::TextMarkupAnnotation;
use crate::annotation_types::{LineEndingStyle, TextAlignment, TextAnnotationIcon, TextMarkupType};
use crate::elements::ContentElement;
use crate::error::Result;
use crate::geometry::Rect;
use crate::object::{Object, ObjectRef};
use std::collections::HashMap;
use std::io::Write;

/// Configuration for PDF generation.
#[derive(Debug, Clone)]
pub struct PdfWriterConfig {
    /// PDF version (e.g., "1.7")
    pub version: String,
    /// Document title
    pub title: Option<String>,
    /// Document author
    pub author: Option<String>,
    /// Document subject
    pub subject: Option<String>,
    /// Document keywords
    pub keywords: Option<String>,
    /// Creator application
    pub creator: Option<String>,
    /// Whether to compress streams
    pub compress: bool,
    /// Document-level `/OpenAction` JavaScript — runs when the PDF is
    /// opened. None → no action dict in the catalog.
    pub open_action_script: Option<String>,
    /// When true, emit PDF/UA-1 tagged-PDF catalog entries:
    /// `/MarkInfo << /Marked true >>`, `/StructTreeRoot`, `/Lang`,
    /// `/ViewerPreferences << /DisplayDocTitle true >>`. F-1/F-2.
    pub tagged: bool,
    /// Natural language for the document catalog `/Lang` entry (e.g. "en-US").
    /// Required when `tagged` is true: a PDF/UA document without a language
    /// fails to finish with an error instead of being written. F-2.
    pub language: Option<String>,
    /// Custom-type → standard-type role mappings. Emitted in the
    /// StructTreeRoot `/RoleMap` dict when non-empty and `tagged` is true.
    /// Each entry is `(custom_tag, standard_tag)`. F-4.
    pub role_map: Vec<(String, String)>,
}

impl Default for PdfWriterConfig {
    fn default() -> Self {
        Self {
            version: "1.7".to_string(),
            title: None,
            author: None,
            subject: None,
            keywords: None,
            creator: Some("pdf_oxide".to_string()),
            compress: false, // Disable compression for now (requires flate2)
            open_action_script: None,
            tagged: false,
            language: None,
            role_map: Vec::new(),
        }
    }
}

impl PdfWriterConfig {
    /// Set document title.
    pub fn with_title(mut self, title: impl Into<String>) -> Self {
        self.title = Some(title.into());
        self
    }

    /// Set document author.
    pub fn with_author(mut self, author: impl Into<String>) -> Self {
        self.author = Some(author.into());
        self
    }

    /// Set document subject.
    pub fn with_subject(mut self, subject: impl Into<String>) -> Self {
        self.subject = Some(subject.into());
        self
    }

    /// Enable or disable stream compression.
    ///
    /// When enabled, content streams and embedded data will be compressed
    /// using FlateDecode (zlib/deflate) to reduce file size.
    pub fn with_compress(mut self, compress: bool) -> Self {
        self.compress = compress;
        self
    }

    /// Enable PDF/UA-1 tagged PDF mode.
    pub fn tagged_pdf_ua1(mut self) -> Self {
        self.tagged = true;
        self
    }

    /// Set the document natural language tag (e.g. `"en-US"`).
    pub fn with_language(mut self, lang: impl Into<String>) -> Self {
        self.language = Some(lang.into());
        self
    }
}

/// Something the writer noticed about a finished document that the caller
/// may want to act on.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum WriterWarning {
    /// A tagged document has no natural language. No longer produced: such a
    /// document now fails to finish (PDF/UA needs the language); the variant
    /// stays so existing matches keep compiling.
    MissingDocumentLanguage,
    /// A form field's value, caption or option has a character the field's
    /// WinAnsi font has no code for, so the field was written without an
    /// appearance stream (its value is kept; `/NeedAppearances` has a reader
    /// draw it).
    FormFieldAppearanceOmitted {
        /// The field's name.
        field: String,
        /// What could not be drawn.
        reason: String,
    },
}

/// Check that the object ids written (in ascending order) are exactly
/// `1..next_obj_id`, the entries the cross-reference table announces.
fn check_xref_covers_every_id(
    sorted_ids: impl Iterator<Item = u32>,
    next_obj_id: u32,
) -> Result<()> {
    let mut expected = 1u32;
    for id in sorted_ids {
        if id != expected {
            return Err(crate::error::Error::InvalidPdf(format!(
                "cross-reference table would be shifted: expected object {expected}, found \
                 object {id}"
            )));
        }
        expected += 1;
    }
    if expected != next_obj_id {
        return Err(crate::error::Error::InvalidPdf(format!(
            "cross-reference table would be shifted: objects {expected}..{next_obj_id} were \
             allocated but never written"
        )));
    }
    Ok(())
}

/// Whether `version` is a header version the standards define: `1.0` through
/// `1.7` (ISO 32000-1 §7.5.2) or `2.0` (ISO 32000-2). Nothing else is
/// accepted, so the text can never carry a line break into the header.
fn header_version_is_defined(version: &str) -> bool {
    version == "2.0" || pdf_minor_version(version).is_some_and(|minor| minor <= 7)
}

/// The minor number of a `1.N` header version, or `None` for any other text.
fn pdf_minor_version(version: &str) -> Option<u8> {
    match version.as_bytes() {
        [b'1', b'.', d @ b'0'..=b'9'] => Some(d - b'0'),
        _ => None,
    }
}

/// Compress data using Flate/Deflate compression.
///
/// Returns compressed bytes suitable for FlateDecode filter.
fn compress_data(data: &[u8]) -> std::io::Result<Vec<u8>> {
    use flate2::write::ZlibEncoder;
    use flate2::Compression;

    let mut encoder = ZlibEncoder::new(Vec::new(), Compression::default());
    encoder.write_all(data)?;
    encoder.finish()
}

/// A page being built.
pub struct PageBuilder<'a> {
    writer: &'a mut PdfWriter,
    page_index: usize,
}

impl<'a> PageBuilder<'a> {
    /// Add text to the page.
    pub fn add_text(
        &mut self,
        text: &str,
        x: f32,
        y: f32,
        font_name: &str,
        font_size: f32,
    ) -> &mut Self {
        let page = &mut self.writer.pages[self.page_index];
        page.content_builder
            .begin_text()
            .set_font(font_name, font_size)
            .text(text, x, y);
        self
    }

    /// Add Unicode text on a page using a previously-registered embedded
    /// TrueType font. The font must have been registered with
    /// [`PdfWriter::register_embedded_font`] first; the returned resource
    /// name is what `font_resource_name` should be (e.g. `"EF1"`).
    ///
    /// Glyph IDs are looked up via the font's `cmap` and buffered into
    /// a structured [`crate::writer::content_stream::ContentStreamOp::ShowEmbeddedText`]
    /// op carrying the font resource name. Hex emission is deferred to
    /// [`PdfWriter::finish`], which runs
    /// [`crate::fonts::subset_font_bytes`] on each embedded font and
    /// uses the resulting [`crate::fonts::GlyphRemapper`] to renumber
    /// every original GID in the content stream into its subset-local
    /// index — so `FontFile2`, `/W`, `ToUnicode`, and the content stream
    /// all agree on the subset GID space.
    pub fn add_embedded_text(
        &mut self,
        text: &str,
        x: f32,
        y: f32,
        font_resource_name: &str,
        font_size: f32,
    ) -> &mut Self {
        // `embedded_fonts` is keyed by the `EFn` resource name directly,
        // so no indirection through a name map. The builder cannot fail
        // mid-chain, so text in an unknown resource is kept as an error
        // that `finish` returns.
        let glyph_ids = self
            .writer
            .embedded_fonts
            .get_mut(font_resource_name)
            .map(|font| font.encode_string(text));
        let Some(glyph_ids) = glyph_ids else {
            self.writer
                .undrawn_text(text, font_resource_name, "is not a registered font");
            return self;
        };

        let page = &mut self.writer.pages[self.page_index];
        page.content_builder
            .begin_text()
            .set_font(font_resource_name, font_size)
            .embedded_text(font_resource_name, glyph_ids, x, y);
        self
    }

    /// Add Unicode text on a page using the harfrust shaper. Required
    /// for any complex script (Arabic, Hebrew, Devanagari) where
    /// `add_embedded_text`'s naive char→glyph cmap lookup produces
    /// the wrong glyphs (no contextual forms, no ligatures, no RTL
    /// reordering).
    ///
    /// `direction` controls visual reordering — pass
    /// [`crate::writer::font_shaping::Direction::Rtl`] for Arabic/
    /// Hebrew runs after BiDi segmentation.
    ///
    /// Text that cannot be drawn (an unknown resource, a face the shaper
    /// cannot read) is kept as an error that [`PdfWriter::finish`]
    /// returns, as with `add_embedded_text`.
    #[cfg(feature = "system-fonts")]
    pub fn add_shaped_embedded_text(
        &mut self,
        text: &str,
        x: f32,
        y: f32,
        font_resource_name: &str,
        font_size: f32,
        direction: super::font_shaping::Direction,
    ) -> &mut Self {
        let Some(font) = self.writer.embedded_fonts.get_mut(font_resource_name) else {
            self.writer
                .undrawn_text(text, font_resource_name, "is not a registered font");
            return self;
        };
        // Shape against the font's shared bytes: the shaper takes a
        // reference count, not a copy of the font program, and the owned
        // ShapedRun releases `font` before `encode_shaped_run` (&mut self).
        let face = std::sync::Arc::clone(font.font_data_shared());
        let Some(shaped) = super::font_shaping::shape_shared(text, face, direction) else {
            self.writer
                .undrawn_text(text, font_resource_name, "could not be shaped");
            return self;
        };
        // encode_shaped_run records (codepoint, glyph) pairs via the
        // shaper's cluster field so the ToUnicode CMap round-trips.
        let glyph_ids = font.encode_shaped_run(&shaped, text);

        let page = &mut self.writer.pages[self.page_index];
        page.content_builder
            .begin_text()
            .set_font(font_resource_name, font_size)
            .embedded_text(font_resource_name, glyph_ids, x, y);
        self
    }

    /// Add a content element to the page.
    ///
    /// Text elements whose `FontSpec.name` matches a font registered
    /// via `PdfWriter::register_embedded_font_as` are routed through
    /// `add_embedded_text` (Type-0 hex emission) so that CJK / Cyrillic
    /// / Greek / etc. render with the embedded subset. All other
    /// elements fall through to the default base-14 content-stream
    /// path.
    pub fn add_element(&mut self, element: &ContentElement) -> &mut Self {
        if let ContentElement::Text(t) = element {
            // `embedded_resource_for_user_name` returns `Option<&str>`
            // borrowing into the writer's own map — we clone once here
            // because `add_embedded_text` takes `&mut self.writer`
            // immediately after and the borrow rules won't let the
            // immutable ref survive the mutable call.
            let resource_name = self
                .writer
                .embedded_resource_for_user_name(&t.font.name)
                .map(String::from);
            if let Some(resource_name) = resource_name {
                // Emit the element's fill colour before the glyph run.
                // `add_embedded_text` is deliberately colour-agnostic (the
                // HTML painter sets/resets the fill colour around its calls),
                // so — unlike the base-14 `add_text_content` path, which
                // always emits `rg` from `style.color` — the requested colour
                // would otherwise be dropped and embedded-font text would
                // render in whatever fill colour was last set (default black).
                // The `rg` op just before `begin_text` is valid PDF: the
                // graphics-state colour carries across `BT`. No restore is
                // needed — every text element sets its own colour, matching
                // the base-14 branch's "always set explicitly" contract.
                let color = t.style.color;
                self.writer.pages[self.page_index]
                    .content_builder
                    .fill_color(color);
                self.add_embedded_text(&t.text, t.bbox.x, t.bbox.y, &resource_name, t.font.size);
                return self;
            }
        }
        let page = &mut self.writer.pages[self.page_index];
        page.content_builder.add_element(element);
        self
    }

    /// Add multiple content elements. Each element is routed through
    /// `add_element` so the embedded-font dispatch applies per-element.
    pub fn add_elements(&mut self, elements: &[ContentElement]) -> &mut Self {
        for element in elements {
            self.add_element(element);
        }
        self
    }

    /// Draw a rectangle on the page.
    pub fn draw_rect(&mut self, x: f32, y: f32, width: f32, height: f32) -> &mut Self {
        let page = &mut self.writer.pages[self.page_index];
        page.content_builder.end_text();
        page.content_builder.rect(x, y, width, height).stroke();
        self
    }

    /// Fill a rectangle with the given RGB color, then restore the fill color to black.
    pub fn fill_rect_colored(
        &mut self,
        x: f32,
        y: f32,
        width: f32,
        height: f32,
        r: f32,
        g: f32,
        b: f32,
    ) -> &mut Self {
        let page = &mut self.writer.pages[self.page_index];
        page.content_builder.end_text();
        page.content_builder
            .set_fill_color(r, g, b)
            .rect(x, y, width, height)
            .fill()
            .set_fill_color(0.0, 0.0, 0.0);
        self
    }

    /// Set the current fill (non-stroking) color. Affects subsequent text and fill ops.
    pub fn set_fill_color(&mut self, r: f32, g: f32, b: f32) -> &mut Self {
        let page = &mut self.writer.pages[self.page_index];
        page.content_builder.end_text();
        page.content_builder.set_fill_color(r, g, b);
        self
    }

    /// Paint the following text as synthetic bold: filled and stroked
    /// (`2 Tr`, ISO 32000-1:2008 §9.3.6) with a line `width` wide in the
    /// given colour. Undo with [`Self::end_synthetic_bold`].
    pub fn begin_synthetic_bold(&mut self, width: f32, r: f32, g: f32, b: f32) -> &mut Self {
        let page = &mut self.writer.pages[self.page_index];
        page.content_builder.end_text();
        page.content_builder.set_stroke_color(r, g, b);
        page.content_builder.set_line_width(width);
        page.content_builder.begin_text();
        page.content_builder.set_text_render_mode(2);
        self
    }

    /// Return to filled text after [`Self::begin_synthetic_bold`].
    pub fn end_synthetic_bold(&mut self) -> &mut Self {
        let page = &mut self.writer.pages[self.page_index];
        page.content_builder.begin_text();
        page.content_builder.set_text_render_mode(0);
        page.content_builder.end_text();
        self
    }

    /// Draw a horizontal line segment with the given RGB stroke color and thickness.
    pub fn draw_hline_colored(
        &mut self,
        x: f32,
        y: f32,
        width: f32,
        thickness: f32,
        r: f32,
        g: f32,
        b: f32,
    ) -> &mut Self {
        let page = &mut self.writer.pages[self.page_index];
        page.content_builder.end_text();
        page.content_builder
            .set_stroke_color(r, g, b)
            .set_line_width(thickness)
            .move_to(x, y)
            .line_to(x + width, y)
            .stroke()
            .set_stroke_color(0.0, 0.0, 0.0)
            .set_line_width(1.0);
        self
    }

    /// Add a link annotation to the page.
    ///
    /// # Arguments
    ///
    /// * `link` - The link annotation to add
    pub fn add_link(&mut self, link: LinkAnnotation) -> &mut Self {
        let page = &mut self.writer.pages[self.page_index];
        page.annotations.add_link(link);
        self
    }

    /// Add a URI link annotation to the page.
    ///
    /// # Arguments
    ///
    /// * `rect` - The clickable area in page coordinates
    /// * `uri` - The target URL
    pub fn link(&mut self, rect: Rect, uri: impl Into<String>) -> &mut Self {
        self.add_link(LinkAnnotation::uri(rect, uri))
    }

    /// Add an internal page link annotation.
    ///
    /// # Arguments
    ///
    /// * `rect` - The clickable area in page coordinates
    /// * `page` - The target page index (0-based)
    pub fn internal_link(&mut self, rect: Rect, page: usize) -> &mut Self {
        self.add_link(LinkAnnotation::goto_page(rect, page))
    }

    /// Add a text markup annotation.
    pub fn add_text_markup(&mut self, markup: TextMarkupAnnotation) -> &mut Self {
        let page = &mut self.writer.pages[self.page_index];
        page.annotations.add_text_markup(markup);
        self
    }

    /// Add a highlight annotation.
    ///
    /// # Arguments
    ///
    /// * `rect` - Bounding rectangle
    /// * `quad_points` - QuadPoints defining the text area (each is 8 f64 values)
    pub fn highlight(&mut self, rect: Rect, quad_points: Vec<[f64; 8]>) -> &mut Self {
        self.add_text_markup(TextMarkupAnnotation::highlight(rect, quad_points))
    }

    /// Add a highlight annotation from a simple rectangle.
    ///
    /// Generates QuadPoints automatically from the rectangle.
    pub fn highlight_rect(&mut self, rect: Rect) -> &mut Self {
        self.add_text_markup(TextMarkupAnnotation::from_rect(TextMarkupType::Highlight, rect))
    }

    /// Add an underline annotation.
    pub fn underline(&mut self, rect: Rect, quad_points: Vec<[f64; 8]>) -> &mut Self {
        self.add_text_markup(TextMarkupAnnotation::underline(rect, quad_points))
    }

    /// Add an underline annotation from a simple rectangle.
    pub fn underline_rect(&mut self, rect: Rect) -> &mut Self {
        self.add_text_markup(TextMarkupAnnotation::from_rect(TextMarkupType::Underline, rect))
    }

    /// Add a strikeout annotation.
    pub fn strikeout(&mut self, rect: Rect, quad_points: Vec<[f64; 8]>) -> &mut Self {
        self.add_text_markup(TextMarkupAnnotation::strikeout(rect, quad_points))
    }

    /// Add a strikeout annotation from a simple rectangle.
    pub fn strikeout_rect(&mut self, rect: Rect) -> &mut Self {
        self.add_text_markup(TextMarkupAnnotation::from_rect(TextMarkupType::StrikeOut, rect))
    }

    /// Add a squiggly underline annotation.
    pub fn squiggly(&mut self, rect: Rect, quad_points: Vec<[f64; 8]>) -> &mut Self {
        self.add_text_markup(TextMarkupAnnotation::squiggly(rect, quad_points))
    }

    /// Add a squiggly underline annotation from a simple rectangle.
    pub fn squiggly_rect(&mut self, rect: Rect) -> &mut Self {
        self.add_text_markup(TextMarkupAnnotation::from_rect(TextMarkupType::Squiggly, rect))
    }

    /// Add a text annotation (sticky note).
    pub fn add_text_note(&mut self, note: TextAnnotation) -> &mut Self {
        let page = &mut self.writer.pages[self.page_index];
        page.annotations.add_text_note(note);
        self
    }

    /// Add a sticky note annotation with default Note icon.
    ///
    /// # Arguments
    ///
    /// * `rect` - The position and size for the icon (typically 24x24)
    /// * `contents` - The text content of the note
    pub fn sticky_note(&mut self, rect: Rect, contents: impl Into<String>) -> &mut Self {
        self.add_text_note(TextAnnotation::note(rect, contents))
    }

    /// Add a comment annotation (speech bubble icon).
    pub fn comment(&mut self, rect: Rect, contents: impl Into<String>) -> &mut Self {
        self.add_text_note(TextAnnotation::comment(rect, contents))
    }

    /// Add a text annotation with a specific icon.
    ///
    /// # Arguments
    ///
    /// * `rect` - The position and size for the icon
    /// * `contents` - The text content of the note
    /// * `icon` - The icon to display
    pub fn text_note_with_icon(
        &mut self,
        rect: Rect,
        contents: impl Into<String>,
        icon: TextAnnotationIcon,
    ) -> &mut Self {
        self.add_text_note(TextAnnotation::new(rect, contents).with_icon(icon))
    }

    // ===== FreeText Annotation Methods =====

    /// Add a FreeText annotation.
    pub fn add_freetext(&mut self, freetext: FreeTextAnnotation) -> &mut Self {
        let page = &mut self.writer.pages[self.page_index];
        page.annotations.add_freetext(freetext);
        self
    }

    /// Add a text box annotation.
    ///
    /// # Arguments
    ///
    /// * `rect` - The position and size of the text box
    /// * `contents` - The text content
    pub fn textbox(&mut self, rect: Rect, contents: impl Into<String>) -> &mut Self {
        self.add_freetext(FreeTextAnnotation::new(rect, contents))
    }

    /// Add a text box with specific font and size.
    ///
    /// # Arguments
    ///
    /// * `rect` - The position and size of the text box
    /// * `contents` - The text content
    /// * `font` - Font name (Helvetica, Times, Courier)
    /// * `size` - Font size in points
    pub fn textbox_styled(
        &mut self,
        rect: Rect,
        contents: impl Into<String>,
        font: &str,
        size: f32,
    ) -> &mut Self {
        self.add_freetext(FreeTextAnnotation::new(rect, contents).with_font(font, size))
    }

    /// Add a centered text box.
    pub fn textbox_centered(&mut self, rect: Rect, contents: impl Into<String>) -> &mut Self {
        self.add_freetext(
            FreeTextAnnotation::new(rect, contents).with_alignment(TextAlignment::Center),
        )
    }

    /// Add a callout annotation (text box with leader line).
    ///
    /// # Arguments
    ///
    /// * `rect` - The position and size of the text box
    /// * `contents` - The text content
    /// * `callout_points` - Leader line coordinates [x1,y1, x2,y2] or [x1,y1, x2,y2, x3,y3]
    pub fn callout(
        &mut self,
        rect: Rect,
        contents: impl Into<String>,
        callout_points: Vec<f64>,
    ) -> &mut Self {
        self.add_freetext(FreeTextAnnotation::callout(rect, contents, callout_points))
    }

    /// Add a typewriter annotation (plain text without border).
    pub fn typewriter(&mut self, rect: Rect, contents: impl Into<String>) -> &mut Self {
        self.add_freetext(FreeTextAnnotation::typewriter(rect, contents))
    }

    // ===== Line Annotation Methods =====

    /// Add a Line annotation.
    pub fn add_line(&mut self, line: LineAnnotation) -> &mut Self {
        let page = &mut self.writer.pages[self.page_index];
        page.annotations.add_line(line);
        self
    }

    /// Add a simple line from start to end.
    pub fn line(&mut self, start: (f64, f64), end: (f64, f64)) -> &mut Self {
        self.add_line(LineAnnotation::new(start, end))
    }

    /// Add a line with an arrow at the end.
    pub fn arrow(&mut self, start: (f64, f64), end: (f64, f64)) -> &mut Self {
        self.add_line(LineAnnotation::arrow(start, end))
    }

    /// Add a double-headed arrow line.
    pub fn double_arrow(&mut self, start: (f64, f64), end: (f64, f64)) -> &mut Self {
        self.add_line(LineAnnotation::double_arrow(start, end))
    }

    /// Add a line with custom line endings.
    pub fn line_with_endings(
        &mut self,
        start: (f64, f64),
        end: (f64, f64),
        start_ending: LineEndingStyle,
        end_ending: LineEndingStyle,
    ) -> &mut Self {
        self.add_line(LineAnnotation::new(start, end).with_line_endings(start_ending, end_ending))
    }

    // ===== Shape Annotation Methods =====

    /// Add a Shape annotation.
    pub fn add_shape(&mut self, shape: ShapeAnnotation) -> &mut Self {
        let page = &mut self.writer.pages[self.page_index];
        page.annotations.add_shape(shape);
        self
    }

    /// Add a rectangle annotation.
    pub fn rectangle(&mut self, rect: Rect) -> &mut Self {
        self.add_shape(ShapeAnnotation::square(rect))
    }

    /// Add a filled rectangle annotation.
    pub fn rectangle_filled(
        &mut self,
        rect: Rect,
        stroke: (f32, f32, f32),
        fill: (f32, f32, f32),
    ) -> &mut Self {
        self.add_shape(
            ShapeAnnotation::square(rect)
                .with_stroke_color(stroke.0, stroke.1, stroke.2)
                .with_fill_color(fill.0, fill.1, fill.2),
        )
    }

    /// Add a circle/ellipse annotation.
    pub fn circle(&mut self, rect: Rect) -> &mut Self {
        self.add_shape(ShapeAnnotation::circle(rect))
    }

    /// Add a filled circle/ellipse annotation.
    pub fn circle_filled(
        &mut self,
        rect: Rect,
        stroke: (f32, f32, f32),
        fill: (f32, f32, f32),
    ) -> &mut Self {
        self.add_shape(
            ShapeAnnotation::circle(rect)
                .with_stroke_color(stroke.0, stroke.1, stroke.2)
                .with_fill_color(fill.0, fill.1, fill.2),
        )
    }

    // ===== Polygon/PolyLine Annotation Methods =====

    /// Add a Polygon or PolyLine annotation.
    pub fn add_polygon(&mut self, polygon: PolygonAnnotation) -> &mut Self {
        let page = &mut self.writer.pages[self.page_index];
        page.annotations.add_polygon(polygon);
        self
    }

    /// Add a closed polygon annotation.
    pub fn polygon(&mut self, vertices: Vec<(f64, f64)>) -> &mut Self {
        self.add_polygon(PolygonAnnotation::polygon(vertices))
    }

    /// Add a filled polygon annotation.
    pub fn polygon_filled(
        &mut self,
        vertices: Vec<(f64, f64)>,
        stroke: (f32, f32, f32),
        fill: (f32, f32, f32),
    ) -> &mut Self {
        self.add_polygon(
            PolygonAnnotation::polygon(vertices)
                .with_stroke_color(stroke.0, stroke.1, stroke.2)
                .with_fill_color(fill.0, fill.1, fill.2),
        )
    }

    /// Add an open polyline annotation.
    pub fn polyline(&mut self, vertices: Vec<(f64, f64)>) -> &mut Self {
        self.add_polygon(PolygonAnnotation::polyline(vertices))
    }

    // ===== Ink Annotation Methods =====

    /// Add an Ink annotation (freehand drawing).
    pub fn add_ink(&mut self, ink: InkAnnotation) -> &mut Self {
        let page = &mut self.writer.pages[self.page_index];
        page.annotations.add_ink(ink);
        self
    }

    /// Add a freehand stroke annotation.
    ///
    /// # Arguments
    ///
    /// * `stroke` - List of (x, y) points forming the stroke path
    pub fn ink(&mut self, stroke: Vec<(f64, f64)>) -> &mut Self {
        self.add_ink(InkAnnotation::with_stroke(stroke))
    }

    /// Add a freehand drawing with multiple strokes.
    ///
    /// # Arguments
    ///
    /// * `strokes` - List of strokes, each being a list of (x, y) points
    pub fn freehand(&mut self, strokes: Vec<Vec<(f64, f64)>>) -> &mut Self {
        self.add_ink(InkAnnotation::with_strokes(strokes))
    }

    /// Add a styled ink annotation.
    ///
    /// # Arguments
    ///
    /// * `stroke` - List of (x, y) points
    /// * `color` - RGB color tuple
    /// * `line_width` - Line width in points
    pub fn ink_styled(
        &mut self,
        stroke: Vec<(f64, f64)>,
        color: (f32, f32, f32),
        line_width: f32,
    ) -> &mut Self {
        self.add_ink(
            InkAnnotation::with_stroke(stroke)
                .with_stroke_color(color.0, color.1, color.2)
                .with_line_width(line_width),
        )
    }

    // ===== Stamp Annotation Methods =====

    /// Add a Stamp annotation.
    pub fn add_stamp(&mut self, stamp: StampAnnotation) -> &mut Self {
        let page = &mut self.writer.pages[self.page_index];
        page.annotations.add_stamp(stamp);
        self
    }

    /// Add a stamp annotation with the given type.
    ///
    /// # Arguments
    ///
    /// * `rect` - Position and size of the stamp
    /// * `stamp_type` - The type of stamp to display
    pub fn stamp(&mut self, rect: Rect, stamp_type: StampType) -> &mut Self {
        self.add_stamp(StampAnnotation::new(rect, stamp_type))
    }

    /// Add an "Approved" stamp.
    pub fn stamp_approved(&mut self, rect: Rect) -> &mut Self {
        self.add_stamp(StampAnnotation::approved(rect))
    }

    /// Add a "Draft" stamp.
    pub fn stamp_draft(&mut self, rect: Rect) -> &mut Self {
        self.add_stamp(StampAnnotation::draft(rect))
    }

    /// Add a "Confidential" stamp.
    pub fn stamp_confidential(&mut self, rect: Rect) -> &mut Self {
        self.add_stamp(StampAnnotation::confidential(rect))
    }

    /// Add a "Final" stamp.
    pub fn stamp_final(&mut self, rect: Rect) -> &mut Self {
        self.add_stamp(StampAnnotation::final_stamp(rect))
    }

    /// Add a "Not Approved" stamp.
    pub fn stamp_not_approved(&mut self, rect: Rect) -> &mut Self {
        self.add_stamp(StampAnnotation::not_approved(rect))
    }

    /// Add a "For Comment" stamp.
    pub fn stamp_for_comment(&mut self, rect: Rect) -> &mut Self {
        self.add_stamp(StampAnnotation::for_comment(rect))
    }

    /// Add a custom stamp.
    ///
    /// # Arguments
    ///
    /// * `rect` - Position and size of the stamp
    /// * `name` - Custom stamp name
    pub fn stamp_custom(&mut self, rect: Rect, name: impl Into<String>) -> &mut Self {
        self.add_stamp(StampAnnotation::custom(rect, name))
    }

    // ===== Popup Annotation Methods =====

    /// Add a Popup annotation.
    pub fn add_popup(&mut self, popup: PopupAnnotation) -> &mut Self {
        let page = &mut self.writer.pages[self.page_index];
        page.annotations.add_popup(popup);
        self
    }

    /// Add a popup window for annotations.
    pub fn popup(&mut self, rect: Rect, open: bool) -> &mut Self {
        self.add_popup(PopupAnnotation::new(rect).with_open(open))
    }

    // ===== Caret Annotation Methods =====

    /// Add a Caret annotation.
    pub fn add_caret(&mut self, caret: CaretAnnotation) -> &mut Self {
        let page = &mut self.writer.pages[self.page_index];
        page.annotations.add_caret(caret);
        self
    }

    /// Add a caret (text insertion marker).
    pub fn caret(&mut self, rect: Rect) -> &mut Self {
        self.add_caret(CaretAnnotation::new(rect))
    }

    /// Add a caret with paragraph symbol.
    pub fn caret_paragraph(&mut self, rect: Rect) -> &mut Self {
        self.add_caret(CaretAnnotation::paragraph(rect))
    }

    /// Add a caret with a comment.
    pub fn caret_with_comment(&mut self, rect: Rect, comment: impl Into<String>) -> &mut Self {
        self.add_caret(CaretAnnotation::new(rect).with_contents(comment))
    }

    // ===== FileAttachment Annotation Methods =====

    /// Add a FileAttachment annotation.
    pub fn add_file_attachment(&mut self, file: FileAttachmentAnnotation) -> &mut Self {
        let page = &mut self.writer.pages[self.page_index];
        page.annotations.add_file_attachment(file);
        self
    }

    /// Add a file attachment annotation.
    pub fn file_attachment(&mut self, rect: Rect, file_name: impl Into<String>) -> &mut Self {
        self.add_file_attachment(FileAttachmentAnnotation::new(rect, file_name))
    }

    /// Add a file attachment with paperclip icon.
    pub fn file_attachment_paperclip(
        &mut self,
        rect: Rect,
        file_name: impl Into<String>,
    ) -> &mut Self {
        self.add_file_attachment(
            FileAttachmentAnnotation::new(rect, file_name).with_icon(FileAttachmentIcon::Paperclip),
        )
    }

    // ===== Redact Annotation Methods =====

    /// Add a Redact annotation.
    pub fn add_redact(&mut self, redact: RedactAnnotation) -> &mut Self {
        let page = &mut self.writer.pages[self.page_index];
        page.annotations.add_redact(redact);
        self
    }

    /// Add a redact annotation.
    pub fn redact(&mut self, rect: Rect) -> &mut Self {
        self.add_redact(RedactAnnotation::new(rect))
    }

    /// Add a redact annotation with overlay text.
    pub fn redact_with_text(&mut self, rect: Rect, overlay_text: impl Into<String>) -> &mut Self {
        self.add_redact(RedactAnnotation::new(rect).with_overlay_text(overlay_text))
    }

    /// Mark the content that follows as layer `index` of the document's
    /// layers, until [`Self::end_layer`].
    pub fn begin_layer(&mut self, index: usize) -> &mut Self {
        self.writer.pages[self.page_index]
            .content_builder
            .begin_optional_content(index);
        self
    }

    /// Mark the content that follows as belonging to a combination of the
    /// document's layers (by index), combined by `policy`, until
    /// [`Self::end_layer`].
    pub fn begin_membership(
        &mut self,
        layers: Vec<usize>,
        policy: super::layers::VisibilityPolicy,
    ) -> &mut Self {
        self.writer.pages[self.page_index]
            .content_builder
            .begin_membership(layers, policy);
        self
    }

    /// End the innermost layer section.
    pub fn end_layer(&mut self) -> &mut Self {
        self.writer.pages[self.page_index]
            .content_builder
            .end_optional_content();
        self
    }

    /// Paint a shading dictionary clipped to `rect`; see
    /// [`ContentStreamBuilder::paint_shading_in_rect`](super::content_stream::ContentStreamBuilder::paint_shading_in_rect).
    pub fn paint_shading(&mut self, rect: crate::geometry::Rect, shading: Object) -> &mut Self {
        self.writer.pages[self.page_index]
            .content_builder
            .paint_shading_in_rect(rect.x, rect.y, rect.width, rect.height, shading);
        self
    }

    /// Set the page's `/Tabs` entry, declaring the tab-navigation
    /// order for form fields and annotations. `'R'` = row order (top-
    /// to-bottom, left-to-right), `'C'` = column order (left-to-right,
    /// top-to-bottom), `'S'` = structure order (requires tagged PDF —
    /// only meaningful once Bundle F lands). Bundle D-4.
    pub fn set_tab_order(&mut self, order: char) -> &mut Self {
        self.writer.pages[self.page_index].tab_order = Some(order);
        self
    }

    /// Set the page's transition (`/Trans`, ISO 32000-1 §12.4.4.1, Table 162):
    /// the effect a presentation shows when it moves to this page.
    pub fn set_page_transition(
        &mut self,
        transition: crate::presentation::PageTransition,
    ) -> &mut Self {
        self.writer.pages[self.page_index].transition = Some(transition);
        self
    }

    /// Set how long a presentation shows this page before it advances by
    /// itself (`/Dur`, §12.4.4.1), in seconds.
    ///
    /// Fails for a duration that is not a finite number of zero or more.
    pub fn set_page_duration(&mut self, seconds: f32) -> crate::error::Result<&mut Self> {
        if !(seconds.is_finite() && seconds >= 0.0) {
            return Err(crate::error::Error::InvalidOperation(format!(
                "a page duration is a number of seconds of zero or more, not {seconds}"
            )));
        }
        self.writer.pages[self.page_index].duration = Some(seconds);
        Ok(self)
    }

    /// Set the size of the page's default user space unit, in multiples of
    /// 1/72 inch (`/UserUnit`, PDF 1.6, Table 30). The page's width and
    /// height keep their numbers; they mean `unit` times as much.
    ///
    /// Fails for a unit that is not a finite positive number.
    pub fn set_user_unit(&mut self, unit: f32) -> crate::error::Result<&mut Self> {
        if !(unit.is_finite() && unit > 0.0) {
            return Err(crate::error::Error::InvalidOperation(format!(
                "a user unit is a positive number, not {unit}"
            )));
        }
        self.writer.pages[self.page_index].user_unit = Some(unit);
        Ok(self)
    }

    /// Set a JavaScript action to run when this page is opened (`/AA /O`).
    pub fn set_page_open_script(&mut self, script: impl Into<String>) -> &mut Self {
        self.writer.pages[self.page_index].page_open_script = Some(script.into());
        self
    }

    /// Set a JavaScript action to run when this page is closed (`/AA /C`).
    pub fn set_page_close_script(&mut self, script: impl Into<String>) -> &mut Self {
        self.writer.pages[self.page_index].page_close_script = Some(script.into());
        self
    }

    // ===== Form Field Methods =====

    /// Add a text field to the page.
    ///
    /// # Arguments
    ///
    /// * `field` - The text field widget to add
    pub fn add_text_field(&mut self, field: TextFieldWidget) -> &mut Self {
        let page_ref = ObjectRef::new(0, 0); // Will be resolved during finish()
        let entry = field.build_entry(page_ref);
        let appearance = field.appearance();
        self.writer
            .queue_normal_appearance(self.page_index, entry, appearance);
        self
    }

    /// Add a text field with builder pattern.
    pub fn text_field(&mut self, name: impl Into<String>, rect: Rect) -> &mut Self {
        self.add_text_field(TextFieldWidget::new(name, rect))
    }

    /// Add a checkbox to the page.
    ///
    /// # Arguments
    ///
    /// * `checkbox` - The checkbox widget to add
    pub fn add_checkbox(&mut self, checkbox: CheckboxWidget) -> &mut Self {
        let page_ref = ObjectRef::new(0, 0);
        let on_state = checkbox.export_value().to_string();
        let entry = checkbox.build_entry(page_ref);
        let rect = entry.rect;
        let page = &mut self.writer.pages[self.page_index];
        let field = page.form_fields.len();
        page.form_fields.push(entry);

        // Emit real appearance streams rather than relying on the reader to
        // synthesise from `/MK`. §12.5.5 (`pdf.md:26235`): "Each
        // appearance stream is a form XObject … a self-contained content stream
        // that shall be rendered inside the annotation rectangle." `/MK` is an
        // *appearance characteristics* dictionary — a reader **may** construct
        // from it, and a non-interactive consumer does not.
        let gen = crate::writer::form_fields::FormAppearanceGenerator::default();
        page.pending_appearances.push(PendingAppearance {
            field,
            states: vec![
                (on_state, gen.checkbox_on_appearance(rect, (0.0, 0.0, 0.0))),
                ("Off".to_string(), gen.checkbox_off_appearance(rect)),
            ],
            rect,
            single_font: None,
        });
        self
    }

    /// Add a checkbox with builder pattern.
    pub fn checkbox(&mut self, name: impl Into<String>, rect: Rect) -> &mut Self {
        self.add_checkbox(CheckboxWidget::new(name, rect))
    }

    /// Add a radio button group to the page.
    ///
    /// Note: All buttons in the group are added to this page.
    ///
    /// # Arguments
    ///
    /// * `group` - The radio button group to add
    pub fn add_radio_group(&mut self, group: RadioButtonGroup) -> &mut Self {
        let page_ref = ObjectRef::new(0, 0);
        let group_name = group.name().to_string();
        let (parent_dict, entries) = group.build_entries(page_ref);
        let page = &mut self.writer.pages[self.page_index];

        // Add the parent field entry (contains group name, value, flags)
        // The parent is a non-widget field that groups all radio buttons
        let parent_entry = FormFieldEntry {
            widget_dict: HashMap::new(), // Parent has no widget (not visible)
            field_dict: parent_dict,
            name: group.name().to_string(),
            rect: Rect::new(0.0, 0.0, 0.0, 0.0), // No visual representation
            field_type: "Btn".to_string(),
        };
        let parent_slot = page.form_fields.len();
        page.form_fields.push(parent_entry);

        // Add child widget entries (the actual radio buttons), each with its
        // own on/off appearance streams. A radio's on-state name is its
        // export value, exactly as for a checkbox; `/Off` is reserved.
        let gen = crate::writer::form_fields::FormAppearanceGenerator::default();
        let mut children = Vec::new();
        let mut pending = Vec::new();
        for entry in entries {
            let slot = page.form_fields.len();
            let rect = entry.rect;
            // The on state is this option's **export value**. `build_entries`
            // names each child `"{group}_{export}"`, so strip the prefix it
            // built rather than reading `/AS`, which is `Off` on every option
            // except the selected one — an unselected option still needs a real
            // on state to switch to.
            let prefix = format!("{}_", group_name);
            let on_state = entry
                .name
                .strip_prefix(&prefix)
                .unwrap_or(&entry.name)
                .to_string();
            children.push(slot);
            pending.push(PendingAppearance {
                field: slot,
                states: vec![
                    (on_state, gen.radio_on_appearance(rect, (0.0, 0.0, 0.0))),
                    ("Off".to_string(), gen.radio_off_appearance(rect)),
                ],
                rect,
                single_font: None,
            });
            page.form_fields.push(entry);
        }
        page.pending_appearances.extend(pending);
        // Record the relation so the serialiser can emit /Kids, /Parent, and
        // keep the non-annotation parent out of /Annots.
        page.radio_groups.push(RadioGroupLink {
            parent: parent_slot,
            children,
        });
        self
    }

    /// Add a combo box (dropdown) to the page.
    ///
    /// # Arguments
    ///
    /// * `combo` - The combo box widget to add
    pub fn add_combo_box(&mut self, combo: ComboBoxWidget) -> &mut Self {
        let page_ref = ObjectRef::new(0, 0);
        let entry = combo.build_entry(page_ref);
        let appearance = combo.appearance();
        self.writer
            .queue_normal_appearance(self.page_index, entry, appearance);
        self
    }

    /// Add a list box to the page.
    ///
    /// # Arguments
    ///
    /// * `list` - The list box widget to add
    pub fn add_list_box(&mut self, list: ListBoxWidget) -> &mut Self {
        let page_ref = ObjectRef::new(0, 0);
        let entry = list.build_entry(page_ref);
        let appearance = list.appearance();
        self.writer
            .queue_normal_appearance(self.page_index, entry, appearance);
        self
    }

    /// Add a push button to the page.
    ///
    /// # Arguments
    ///
    /// * `button` - The push button widget to add
    pub fn add_push_button(&mut self, button: PushButtonWidget) -> &mut Self {
        let page_ref = ObjectRef::new(0, 0);
        let entry = button.build_entry(page_ref);
        let appearance = button.appearance();
        self.writer
            .queue_normal_appearance(self.page_index, entry, appearance);
        self
    }

    /// Add an unsigned signature placeholder field to the page.
    pub fn add_signature_field(&mut self, widget: SignatureWidget) -> &mut Self {
        let page_ref = ObjectRef::new(0, 0);
        let entry = widget.build_entry(page_ref);
        let page = &mut self.writer.pages[self.page_index];
        page.form_fields.push(entry);
        self.writer.has_signature_fields = true;
        self
    }

    /// Convenience method: add an unsigned signature placeholder by name and rect.
    pub fn signature_field(&mut self, name: impl Into<String>, rect: Rect) -> &mut Self {
        self.add_signature_field(SignatureWidget::new(name, rect))
    }

    // ===== Generic Annotation Method =====

    /// Add any annotation type to the page.
    ///
    /// This is a generic method that accepts any type that can be converted
    /// to an Annotation enum, including all the specific annotation types.
    ///
    /// # Example
    ///
    /// ```ignore
    /// use pdf_oxide::writer::{LinkAnnotation, Annotation};
    /// use pdf_oxide::geometry::Rect;
    ///
    /// let link = LinkAnnotation::uri(
    ///     Rect::new(72.0, 720.0, 100.0, 12.0),
    ///     "https://example.com",
    /// );
    ///
    /// let mut writer = PdfWriter::new();
    /// let mut page = writer.add_page(612.0, 792.0);
    /// page.add_annotation(link);
    /// ```
    pub fn add_annotation<A: Into<super::annotation_builder::Annotation>>(
        &mut self,
        annotation: A,
    ) -> &mut Self {
        let page = &mut self.writer.pages[self.page_index];
        page.annotations.add_annotation(annotation);
        self
    }

    /// Finish building this page and return to the writer.
    pub fn finish(self) -> &'a mut PdfWriter {
        let page = &mut self.writer.pages[self.page_index];
        page.content_builder.end_text();
        self.writer
    }
}

/// Internal page data.
struct PageData {
    width: f32,
    height: f32,
    content_builder: ContentStreamBuilder,
    annotations: AnnotationBuilder,
    form_fields: Vec<FormFieldEntry>,
    /// Per-page `/Tabs` entry: None => reader default. `Some(c)` emits
    /// `/Tabs /c` where `c` is one of R (row), C (column), S (structure).
    /// Bundle D-4.
    tab_order: Option<char>,
    /// JavaScript to run when the page is navigated to (`/AA /O`).
    page_open_script: Option<String>,
    /// JavaScript to run when the page is navigated away from (`/AA /C`).
    page_close_script: Option<String>,
    /// The page's transition (`/Trans`).
    transition: Option<crate::presentation::PageTransition>,
    /// Seconds the page is shown before a presentation advances (`/Dur`).
    duration: Option<f32>,
    /// The page's user unit (`/UserUnit`).
    user_unit: Option<f32>,
    /// Appearance streams to emit for `form_fields` entries.
    ///
    /// `/AP /N` must reference **form XObjects**, and object ids are assigned in
    /// the serialiser — after the widget dictionaries are built — so the widget
    /// builders cannot produce the reference themselves. The content streams
    /// are generated here and wired up where the ids exist.
    pending_appearances: Vec<PendingAppearance>,
    /// Parent/child links between entries of `form_fields`.
    ///
    /// `FormFieldEntry` carries no relation, so a radio group's parent and its
    /// widgets were built independently and never linked: the parent had no
    /// `/Kids`, the widgets no `/Parent`, and the parent — not an annotation —
    /// was pushed into the page's `/Annots` along with a `/P` claiming a page.
    ///
    /// Recorded here as index pairs rather than added to `FormFieldEntry`,
    /// which has fourteen construction sites across every widget type and no
    /// business knowing about grouping.
    radio_groups: Vec<RadioGroupLink>,
}

impl PageData {
    /// Add a widget with its single normal appearance (§12.5.5), or with
    /// none when `appearance` is `None`; the stream is wired to `/AP /N`
    /// where object ids exist.
    fn push_widget(
        &mut self,
        entry: FormFieldEntry,
        appearance: Option<crate::writer::form_fields::WidgetAppearance>,
    ) {
        let field = self.form_fields.len();
        let rect = entry.rect;
        self.form_fields.push(entry);
        if let Some(appearance) = appearance {
            self.pending_appearances.push(PendingAppearance {
                field,
                states: vec![(String::new(), appearance.content)],
                rect,
                single_font: Some((appearance.font_resource, appearance.base_font)),
            });
        }
    }
}

/// Appearance streams for one widget, keyed by appearance state.
struct PendingAppearance {
    /// Index into the page's `form_fields`.
    field: usize,
    /// `(state name, content stream)` — e.g. `("Yes", "…")` and `("Off", "…")`.
    states: Vec<(String, String)>,
    /// The widget's rectangle, which becomes each stream's `/BBox`.
    rect: Rect,
    /// For a widget with one normal appearance (`/AP /N` is the stream
    /// itself, not a state dictionary): the resource name of the font the
    /// stream sets, declared in the stream's own `/Resources`.
    single_font: Option<(String, &'static str)>,
}

/// One radio group's position in a page's `form_fields` vector.
struct RadioGroupLink {
    /// Index of the non-widget parent field.
    parent: usize,
    /// Indices of the widget annotations it owns.
    children: Vec<usize>,
}

/// PDF document writer.
///
/// Builds a complete PDF document with pages, fonts, and content.
pub struct PdfWriter {
    config: PdfWriterConfig,
    /// XMP packet supplied by the caller through [`PdfWriter::set_xmp_metadata`]
    ///. `None` leaves the existing PDF/UA-only behaviour untouched.
    custom_xmp: Option<Vec<u8>>,
    pages: Vec<PageData>,
    /// Object ID counter
    next_obj_id: u32,
    /// Allocated objects (id -> object)
    objects: HashMap<u32, Object>,
    /// Font resources used (name -> object ref)
    fonts: HashMap<String, ObjectRef>,
    /// Registered embedded TrueType fonts, keyed by their `EFn`
    /// resource name. Keying by `EFn` (monotonic, guaranteed unique)
    /// instead of `EmbeddedFont::name` means two fonts with the same
    /// display name don't silently overwrite one another.
    ///
    /// Populated by [`PdfWriter::register_embedded_font`]; consumed in
    /// [`PdfWriter::finish`] where each font's five PDF objects are
    /// emitted and the Type-0 ref is added to every page's `/Font`
    /// resource dict.
    embedded_fonts: HashMap<String, super::font_manager::EmbeddedFont>,
    /// Insertion-order list of registered `EFn` resource names so
    /// [`PdfWriter::finish`] can iterate them in a stable, reproducible
    /// order (HashMap iteration would otherwise randomise the emitted
    /// font-object ordering across runs).
    embedded_font_order: Vec<String>,
    /// User-supplied font name (e.g. "NotoSansCJKtc") → `EFn` resource
    /// name. Lets the high-level `DocumentBuilder` / `PageBuilder`
    /// dispatch `ContentElement::Text` through `add_embedded_text`
    /// when the `FontSpec.name` matches a registered embedded font
    /// instead of silently falling back to Helvetica.
    user_font_to_resource: HashMap<String, String>,
    /// Counter for allocating `EFn` resource names.
    next_embedded_font_id: u32,
    /// AcroForm builder for interactive forms
    acroform: Option<AcroFormBuilder>,
    /// Set to true when at least one SignatureWidget is added; triggers
    /// SigFlags bit 1 (SignaturesExist) in the AcroForm dictionary.
    has_signature_fields: bool,
    /// Document outline (bookmarks). When set, `finish()` builds the
    /// outline tree against the emitted page refs and links it as
    /// `/Outlines` on the catalog. Bundle B-1.
    outline: Option<super::outline_builder::OutlineBuilder>,
    /// Page labels (Roman / Arabic / etc. numbering ranges). When set,
    /// `finish()` emits the built number-tree and links it as
    /// `/PageLabels` on the catalog. Bundle B-2.
    page_labels: Option<super::page_labels::PageLabelsBuilder>,
    /// Optional-content groups (layers), written with `/OCProperties`.
    layers: Option<super::layers::LayerBuilder>,
    /// Text a page builder was asked to draw and could not, one message
    /// each; `finish` fails when any is here.
    /// Named destinations (§12.3.2.3), by name: the page and how to fit it.
    named_destinations:
        std::collections::BTreeMap<String, (usize, super::outline_builder::FitMode)>,
    undrawn: Vec<String>,
    /// Things noticed while building, reported by `finish_with_warnings`.
    warnings: Vec<WriterWarning>,
    /// Whether `finish` packs the non-stream objects into compressed object
    /// streams and writes a cross-reference stream (§7.5.7, §7.5.8).
    object_streams: bool,
}

impl PdfWriter {
    /// Create a new PDF writer with default config.
    pub fn new() -> Self {
        Self::with_config(PdfWriterConfig::default())
    }

    /// Create a PDF writer with custom config.
    pub fn with_config(config: PdfWriterConfig) -> Self {
        Self {
            config,
            custom_xmp: None,
            pages: Vec::new(),
            next_obj_id: 1,
            objects: HashMap::new(),
            fonts: HashMap::new(),
            embedded_fonts: HashMap::new(),
            embedded_font_order: Vec::new(),
            user_font_to_resource: HashMap::new(),
            next_embedded_font_id: 1,
            acroform: None,
            has_signature_fields: false,
            outline: None,
            page_labels: None,
            layers: None,
            named_destinations: std::collections::BTreeMap::new(),
            undrawn: Vec::new(),
            warnings: Vec::new(),
            object_streams: false,
        }
    }

    /// Every named link goes to a registered name, and every registered name
    /// to a page that exists: a link that resolves nowhere is an error, not a
    /// dead link in the file.
    fn check_named_destinations(&self) -> Result<()> {
        for (name, (page, _)) in &self.named_destinations {
            if *page >= self.pages.len() {
                return Err(crate::error::Error::InvalidOperation(format!(
                    "named destination \"{name}\" goes to page {page}, and the document has {} \
                     page(s)",
                    self.pages.len()
                )));
            }
        }
        for (index, page) in self.pages.iter().enumerate() {
            for link in page.annotations.links() {
                if let super::annotation_builder::LinkAction::GoToNamed(name) = &link.action {
                    if !self.named_destinations.contains_key(name) {
                        return Err(crate::error::Error::InvalidOperation(format!(
                            "a link on page {index} goes to the named destination \"{name}\", \
                             which is not registered; add it with add_named_destination"
                        )));
                    }
                }
            }
            // A push button's go-to action names a destination the same way.
            for field in &page.form_fields {
                let Some(Object::Dictionary(action)) = field.widget_dict.get("A") else {
                    continue;
                };
                if action.get("S") != Some(&Object::Name("GoTo".to_string())) {
                    continue;
                }
                if let Some(Object::String(bytes)) = action.get("D") {
                    let name = crate::text_string::decode_text_string(bytes);
                    if !self.named_destinations.contains_key(&name) {
                        return Err(crate::error::Error::InvalidOperation(format!(
                            "button \"{}\" on page {index} goes to the named destination \
                             \"{name}\", which is not registered; add it with \
                             add_named_destination",
                            field.name
                        )));
                    }
                }
            }
        }
        Ok(())
    }

    /// The `/Names` dictionary entry for the named destinations: a `/Dests`
    /// name tree (§7.9.6) whose keys are the text strings a link names them
    /// by, in byte order.
    fn named_destinations_tree(&self, page_refs: &[ObjectRef]) -> Option<Object> {
        if self.named_destinations.is_empty() {
            return None;
        }
        let mut entries: Vec<(Vec<u8>, Object)> = self
            .named_destinations
            .iter()
            .filter_map(|(name, (page, fit))| {
                let key = match Object::text_string(name) {
                    Object::String(bytes) => bytes,
                    _ => return None,
                };
                let dest = super::outline_builder::destination_array(*page_refs.get(*page)?, fit);
                Some((key, dest))
            })
            .collect();
        entries.sort_by(|a, b| a.0.cmp(&b.0));
        let names = entries
            .into_iter()
            .flat_map(|(key, dest)| [Object::String(key), dest])
            .collect();
        let dests = HashMap::from([("Names".to_string(), Object::Array(names))]);
        Some(Object::Dictionary(HashMap::from([(
            "Dests".to_string(),
            Object::Dictionary(dests),
        )])))
    }

    /// Keep the failure to draw `text` in `resource` for `finish` to return.
    fn undrawn_text(&mut self, text: &str, resource: &str, why: &str) {
        let shown: String = text.chars().take(40).collect();
        let more = if text.chars().count() > 40 { "…" } else { "" };
        self.undrawn
            .push(format!("text {shown:?}{more} not drawn: font resource {resource} {why}"));
    }

    /// Attach a document outline (bookmarks) to be emitted during
    /// [`PdfWriter::finish`]. Replaces any previously-set outline.
    pub fn set_outline(&mut self, outline: super::outline_builder::OutlineBuilder) {
        self.outline = Some(outline);
    }

    /// Register the document's layers (optional-content groups, §8.11).
    /// `finish` writes one `/OCG` object per layer and the catalog's
    /// `/OCProperties`; pages mark content into them with
    /// [`PageBuilder::begin_layer`].
    pub fn set_layers(&mut self, layers: super::layers::LayerBuilder) {
        self.layers = Some(layers);
    }

    /// Register a named destination (§12.3.2.3): `name` goes to page
    /// `page_index` (0-based), fitted as `fit`. A link made with
    /// [`LinkAnnotation::goto_named`](super::LinkAnnotation::goto_named) to a
    /// name that is not registered makes [`finish`](Self::finish) fail; a
    /// destination past the last page does too.
    pub fn add_named_destination(
        &mut self,
        name: impl Into<String>,
        page_index: usize,
        fit: super::outline_builder::FitMode,
    ) -> &mut Self {
        self.named_destinations
            .insert(name.into(), (page_index, fit));
        self
    }

    /// Attach a `/PageLabels` number-tree (Roman numeral preface →
    /// Arabic body etc.) to be emitted during `finish`.
    pub fn set_page_labels(&mut self, labels: super::page_labels::PageLabelsBuilder) {
        self.page_labels = Some(labels);
    }

    /// Register an embedded TrueType font for use in content streams.
    ///
    /// Returns the resource name (e.g. `"EF1"`) that `add_embedded_text`
    /// should use. The font is consumed; `finish()` emits its five PDF
    /// objects (Type 0 / CIDFontType2 / FontDescriptor / FontFile2 stream
    /// / ToUnicode CMap stream — ISO 32000-1 §9.6.4 / §9.7.4 / §9.8 / §9.9
    /// / §9.10.2).
    ///
    /// The font's display name (used in PostScript/BaseFont fields) is
    /// taken from `EmbeddedFont::name`. Callers wanting a stable subset
    /// tag should track the resource name they get back and reuse it.
    pub fn register_embedded_font(&mut self, font: super::font_manager::EmbeddedFont) -> String {
        let resource_name = format!("EF{}", self.next_embedded_font_id);
        self.next_embedded_font_id += 1;
        self.embedded_fonts.insert(resource_name.clone(), font);
        self.embedded_font_order.push(resource_name.clone());
        resource_name
    }

    /// The embedded font registered under the `EFn` resource name
    /// [`Self::register_embedded_font`] returned, to measure text with.
    pub fn embedded_font(&self, resource_name: &str) -> Option<&super::font_manager::EmbeddedFont> {
        self.embedded_fonts.get(resource_name)
    }

    /// Register an embedded TrueType font under a user-visible name
    /// (e.g. `"NotoSansCJKtc"`). The name is what callers pass to
    /// `FluentPageBuilder::font(name, size)` / `FontSpec::name`; when
    /// a `ContentElement::Text` is dispatched, the `PageBuilder` looks
    /// up this map and routes matching elements through
    /// `add_embedded_text` (hex-encoded Type-0 emission) instead of the
    /// base-14 `map_font_name` fallback that silently collapses unknown
    /// names to `Helvetica`.
    ///
    /// Returns the `EFn` resource name for callers that want to mix
    /// low-level `add_embedded_text` calls with the high-level path.
    pub fn register_embedded_font_as(
        &mut self,
        user_name: impl Into<String>,
        font: super::font_manager::EmbeddedFont,
    ) -> String {
        let user_name = user_name.into();
        let resource_name = self.register_embedded_font(font);
        self.user_font_to_resource
            .insert(user_name, resource_name.clone());
        resource_name
    }

    /// Resolve a user-supplied font name (as stored in `FontSpec.name`)
    /// to its `EFn` resource name, if it was registered via
    /// `register_embedded_font_as`. Used by `PageBuilder::add_element`
    /// to decide whether `ContentElement::Text` should take the
    /// embedded-font path.
    ///
    /// Returns a borrow into the writer's own map so the dispatch
    /// path in `PageBuilder::add_element` doesn't allocate per text
    /// element — matters when a page has thousands of text runs
    /// coming through the HTML+CSS painter.
    pub(super) fn embedded_resource_for_user_name(&self, user_name: &str) -> Option<&str> {
        self.user_font_to_resource
            .get(user_name)
            .map(|s| s.as_str())
    }

    /// Allocate a new object ID.
    fn alloc_obj_id(&mut self) -> u32 {
        let id = self.next_obj_id;
        self.next_obj_id += 1;
        id
    }

    /// Add a page with the given dimensions.
    /// Attach an XMP metadata packet to the document.
    ///
    /// `XmpWriter` was public, documented and re-exported **twice** — from
    /// `writer` and again from `api`, the surface a user reads first — and had
    /// no path to a produced file: `git grep` found only the re-exports. This
    /// is that path.
    ///
    /// **No ISO 32000-1 clause requires a library to expose an XMP writer**, so
    /// none is cited for the API itself. §14.3.2 is relevant only in this
    /// narrow sense: it constrains a file that *has* XMP to keep it consistent
    /// with `/Info`, and without any way to write XMP a file this library
    /// produced could not satisfy that clause even in principle. That is why
    /// this one was worth wiring ahead of `LayerBuilder` and
    /// `LinearGradientBuilder`, which are feature gaps rather than
    /// conformance blockers.
    ///
    /// The packet is written as a `/Metadata` stream on the document catalog,
    /// `/Type /Metadata /Subtype /XML` per §14.3.2. A document built with
    /// `tagged` set already emits a PDF/UA packet; this replaces it, so a
    /// caller who supplies their own is not silently overridden.
    ///
    /// ```no_run
    /// # use pdf_oxide::writer::{PdfWriter, XmpWriter};
    /// let mut w = PdfWriter::new();
    /// w.set_xmp_metadata(XmpWriter::default_metadata().title("Report"));
    /// ```
    pub fn set_xmp_metadata(&mut self, xmp: crate::writer::XmpWriter) -> &mut Self {
        self.custom_xmp = Some(xmp.build_bytes());
        self
    }

    /// Write the document with compressed object streams.
    ///
    /// ISO 32000-1:2008 §7.5.7: from PDF 1.5 the objects that are not
    /// streams can be packed, a hundred to a stream, into object streams
    /// that are compressed as one, and §7.5.8 gives such a file a
    /// cross-reference stream in place of the table. Documents of many small
    /// objects (fields, annotations, structure elements) shrink by a third or
    /// more. The default is the classic layout, which every reader takes.
    ///
    /// [`finish`](Self::finish) fails when the header version is below 1.5,
    /// the first version that has the feature.
    pub fn set_object_streams(&mut self, enabled: bool) -> &mut Self {
        self.object_streams = enabled;
        self
    }

    /// Start a new page of the given size in points and return its builder.
    pub fn add_page(&mut self, width: f32, height: f32) -> PageBuilder<'_> {
        let page_index = self.pages.len();
        self.pages.push(PageData {
            width,
            height,
            content_builder: ContentStreamBuilder::new(),
            annotations: AnnotationBuilder::new(),
            form_fields: Vec::new(),
            tab_order: None,
            page_open_script: None,
            page_close_script: None,
            transition: None,
            duration: None,
            user_unit: None,
            radio_groups: Vec::new(),
            pending_appearances: Vec::new(),
        });
        PageBuilder {
            writer: self,
            page_index,
        }
    }

    /// Add a US Letter sized page (8.5" x 11").
    pub fn add_letter_page(&mut self) -> PageBuilder<'_> {
        self.add_page(612.0, 792.0)
    }

    /// Add an A4 sized page (210mm x 297mm).
    pub fn add_a4_page(&mut self) -> PageBuilder<'_> {
        self.add_page(595.0, 842.0)
    }

    /// Get a font reference, creating the font object if needed.
    fn get_font_ref(&mut self, font_name: &str) -> ObjectRef {
        if let Some(font_ref) = self.fonts.get(font_name) {
            return *font_ref;
        }

        let font_id = self.alloc_obj_id();
        let font_obj = ObjectSerializer::dict(vec![
            ("Type", ObjectSerializer::name("Font")),
            ("Subtype", ObjectSerializer::name("Type1")),
            ("BaseFont", ObjectSerializer::name(font_name)),
            ("Encoding", ObjectSerializer::name("WinAnsiEncoding")),
        ]);

        self.objects.insert(font_id, font_obj);
        let font_ref = ObjectRef::new(font_id, 0);
        self.fonts.insert(font_name.to_string(), font_ref);
        font_ref
    }

    /// Build the complete PDF document and report what the writer could not
    /// settle for the caller (see [`WriterWarning`]).
    ///
    /// Fails when a page builder was asked to draw text it could not, rather
    /// than returning a document without that text.
    pub fn finish_with_warnings(self) -> Result<(Vec<u8>, Vec<WriterWarning>)> {
        self.finish_inner()
    }

    /// Build the complete PDF document.
    ///
    /// Fails when a page builder was asked to draw text it could not, rather
    /// than returning a document without that text. Anything the writer
    /// noticed but could not settle is logged; use
    /// [`finish_with_warnings`](Self::finish_with_warnings) to receive it.
    pub fn finish(self) -> Result<Vec<u8>> {
        let (bytes, warnings) = self.finish_inner()?;
        for warning in &warnings {
            log::warn!("{warning:?}");
        }
        Ok(bytes)
    }

    /// Queue a widget whose appearance is generated. A value or caption the
    /// WinAnsi font cannot show leaves the widget without an `/AP` and
    /// records a warning (`/NeedAppearances` has a reader rebuild it,
    /// §12.7.2); a widget that cannot be drawn at all fails `finish`.
    fn queue_normal_appearance(
        &mut self,
        page_index: usize,
        entry: FormFieldEntry,
        appearance: std::result::Result<
            crate::writer::form_fields::WidgetAppearance,
            crate::writer::form_fields::AppearanceFault,
        >,
    ) {
        use crate::writer::form_fields::AppearanceFault;
        let name = entry.name.clone();
        let appearance = match appearance {
            Ok(a) => Some(a),
            Err(AppearanceFault::Unencodable(reason)) => {
                self.warnings
                    .push(WriterWarning::FormFieldAppearanceOmitted {
                        field: name,
                        reason,
                    });
                None
            },
            Err(AppearanceFault::Invalid(reason)) => {
                self.undrawn.push(format!("form field {name:?}: {reason}"));
                None
            },
        };
        self.pages[page_index].push_widget(entry, appearance);
    }

    /// A field's partial name `/T` "shall not contain a PERIOD character"
    /// (ISO 32000-1 §12.7.3.2): readers split a fully qualified name on it,
    /// so such a field could not be addressed.
    fn check_field_names(&self) -> Result<()> {
        for page in &self.pages {
            for entry in &page.form_fields {
                let r = entry.rect;
                if ![r.x, r.y, r.width, r.height].iter().all(|v| v.is_finite()) {
                    return Err(crate::error::Error::InvalidOperation(format!(
                        "form field {:?}: its rectangle is not finite",
                        entry.name
                    )));
                }
            }
        }
        for page in &self.pages {
            for entry in &page.form_fields {
                let partial = match entry.field_dict.get("T") {
                    Some(Object::String(bytes)) => crate::text_string::decode_text_string(bytes),
                    _ => continue,
                };
                if partial.contains('.') {
                    return Err(crate::error::Error::InvalidOperation(format!(
                        "form field {partial:?}: a partial field name cannot contain a period"
                    )));
                }
            }
        }
        Ok(())
    }

    fn finish_inner(mut self) -> Result<(Vec<u8>, Vec<WriterWarning>)> {
        let warnings: Vec<WriterWarning> = std::mem::take(&mut self.warnings);
        if !self.undrawn.is_empty() {
            return Err(crate::error::Error::InvalidOperation(self.undrawn.join("; ")));
        }
        self.check_named_destinations()?;
        self.check_field_names()?;
        let serializer = ObjectSerializer::compact();
        let mut output = Vec::new();
        let mut xref_offsets: Vec<(u32, usize)> = Vec::new();

        // PDF Header. ISO 32000-1 §7.5.2: `%PDF-1.N` with N from 0 to 7
        // (`2.0` in ISO 32000-2).
        // The version is a public string, so anything else (including text
        // with a line break in it) is refused rather than written.
        if !header_version_is_defined(&self.config.version) {
            return Err(crate::error::Error::UnsupportedVersion(format!(
                "{:?}: the header version must be 1.0 through 1.7, or 2.0",
                self.config.version
            )));
        }
        if self.object_streams
            && !matches!(self.config.version.as_str(), "1.5" | "1.6" | "1.7" | "2.0")
        {
            return Err(crate::error::Error::UnsupportedVersion(format!(
                "{:?}: object streams and cross-reference streams need PDF 1.5 or later",
                self.config.version
            )));
        }
        writeln!(output, "%PDF-{}", self.config.version)?;
        // Binary marker (recommended for binary content)
        output.extend_from_slice(b"%\xE2\xE3\xCF\xD3\n");

        // Register the full Latin Standard-14 set (all three families ×
        // regular / bold / oblique / bold-oblique). These are the exact
        // names `ContentStreamBuilder::map_font_name` can emit, so every
        // `Tf` it writes resolves to a real resource. Registering only a
        // subset was an issue-an earlier report bug: `*italic*` / bold-serif text
        // referenced a missing resource and readers silently fell back to
        // the regular face, so the emphasis vanished. Standard-14 dicts
        // are tiny (no embedding), so listing all twelve is free.
        //
        // An earlier attempt (follow-up, commit 811a378f) filtered
        // this down to only fonts the content stream actually `set_font`s
        // — to keep `test_identical_images_deduplicated` under its size
        // budget. That regressed the Python `test_css_*_changes_output`
        // tests: those rely on Standard-14 font dict allocation order
        // shifting between two CSS variants to produce different bytes
        // (the underlying CSS bg-color path doesn't actually fire for
        // those test inputs — `<p>text</p>` has no body element in this
        // HTML parser's box tree, so canvas-background propagation
        // returns None either way). With unconditional registration both
        // assertions hold; the dedup test's threshold is widened in
        // tests/test_image_embedding.rs to admit the ~411 B Standard-14
        // overhead, which is the same trade-off this code made before
        // 811a378f.
        //
        // Symbol / ZapfDingbats are intentionally excluded — they need a
        // built-in (non-WinAnsi) encoding and `map_font_name` never emits
        // them.
        let font_names: Vec<String> = vec![
            "Helvetica".to_string(),
            "Helvetica-Bold".to_string(),
            "Helvetica-Oblique".to_string(),
            "Helvetica-BoldOblique".to_string(),
            "Times-Roman".to_string(),
            "Times-Bold".to_string(),
            "Times-Italic".to_string(),
            "Times-BoldItalic".to_string(),
            "Courier".to_string(),
            "Courier-Bold".to_string(),
            "Courier-Oblique".to_string(),
            "Courier-BoldOblique".to_string(),
        ];

        for font_name in &font_names {
            self.get_font_ref(font_name);
        }

        // Build font resources dictionary — Base-14 first.
        //
        // Key the resource dict by the *exact* font name the content
        // stream uses in its `Tf` operator (e.g. `Helvetica-Bold`,
        // with the dash). Previous versions stripped dashes here
        // (`HelveticaBold`), which meant every `Tf /Helvetica-Bold …`
        // referenced a missing resource — PDF readers silently fell
        // back to the default non-bold font, so *bold base-14 text
        // rendered without bold*. `map_font_name` in
        // `ContentStreamBuilder` emits the dashed form; keep the key
        // identical so the reference resolves.
        let mut font_resources: HashMap<String, Object> = self
            .fonts
            .iter()
            .map(|(name, obj_ref)| (name.clone(), Object::Reference(*obj_ref)))
            .collect();

        // Emit each embedded font's five-object graph (FONT-3) and add
        // the Type 0 ref to the resource dict under its EFn name.
        // Iterate `embedded_font_order` (insertion order) rather than
        // the HashMap itself so output PDFs are byte-reproducible
        // regardless of HashMap randomisation. Drained because
        // `build_embedded_font_objects` takes `&mut EmbeddedFont`.
        //
        // Each font produces a `GlyphRemapper` (subset GID → new GID)
        // that the content-stream builder needs at serialisation time
        // to renumber every `ShowEmbeddedText` op into the subset's
        // dense 0..N GID space. We collect them keyed by resource name
        // (e.g. "EF1") and pass the whole map into every page's
        // `build_with_remappers` below. FONT-3b.
        let mut embedded = std::mem::take(&mut self.embedded_fonts);
        let order = std::mem::take(&mut self.embedded_font_order);
        let mut embedded_object_ids: Vec<u32> = Vec::new();
        let mut needs_opentype_version = false;
        let mut font_remappers: HashMap<String, crate::fonts::GlyphRemapper> = HashMap::new();
        for resource_name in order {
            let Some(mut font) = embedded.remove(&resource_name) else {
                continue;
            };
            // Allocate IDs upfront so we don't need to borrow `self` inside
            // the build closure.
            let mut allocated: Vec<u32> = (0..5)
                .map(|_| {
                    let id = self.next_obj_id;
                    self.next_obj_id += 1;
                    id
                })
                .collect();
            let (ids, objects, remapper) =
                super::font_pdf_objects::build_embedded_font_objects(&mut font, || {
                    allocated.remove(0)
                })?;
            font_resources.insert(resource_name.clone(), ObjectSerializer::reference(ids.type0, 0));
            for (id, obj) in objects {
                if matches!(&obj, Object::Stream { dict, .. }
                    if dict.get("Subtype") == Some(&ObjectSerializer::name("OpenType")))
                {
                    needs_opentype_version = true;
                }
                embedded_object_ids.push(id);
                self.objects.insert(id, obj);
            }
            font_remappers.insert(resource_name.clone(), remapper);
        }

        // ISO 32000-1 §9.9, Table 126: a FontFile3 stream labelled /OpenType
        // is PDF 1.6 or later. Raise the header rather than ship a file
        // whose declared version predates a construct it contains.
        if needs_opentype_version && pdf_minor_version(&self.config.version).is_some_and(|m| m < 6)
        {
            output[5..8].copy_from_slice(b"1.6");
        }

        // Catalog object (object 1)
        let catalog_id = self.alloc_obj_id();
        let pages_id = self.alloc_obj_id();

        // Pre-allocate object IDs for all pages
        let page_count = self.pages.len();
        let mut page_ids: Vec<(u32, u32)> = Vec::with_capacity(page_count);
        for _ in 0..page_count {
            let page_id = self.alloc_obj_id();
            let content_id = self.alloc_obj_id();
            page_ids.push((page_id, content_id));
        }

        // Pre-allocate annotation IDs for all pages
        // First collect annotation counts to avoid borrow conflict
        let annot_counts: Vec<usize> = self.pages.iter().map(|p| p.annotations.len()).collect();
        let mut annot_ids: Vec<Vec<u32>> = Vec::with_capacity(page_count);
        for count in annot_counts {
            let mut page_annot_ids = Vec::with_capacity(count);
            for _ in 0..count {
                page_annot_ids.push(self.alloc_obj_id());
            }
            annot_ids.push(page_annot_ids);
        }

        // Pre-allocate form field IDs for all pages
        let form_field_counts: Vec<usize> =
            self.pages.iter().map(|p| p.form_fields.len()).collect();
        let mut form_field_ids: Vec<Vec<u32>> = Vec::with_capacity(page_count);
        for count in form_field_counts {
            let mut page_field_ids = Vec::with_capacity(count);
            for _ in 0..count {
                page_field_ids.push(self.alloc_obj_id());
            }
            form_field_ids.push(page_field_ids);
        }

        // Appearance-stream ids, allocated here for the same reason the field
        // ids are: the page loop below borrows `self` immutably.
        let appearance_ids: Vec<Vec<Vec<u32>>> = {
            let counts: Vec<Vec<usize>> = self
                .pages
                .iter()
                .map(|p| {
                    p.pending_appearances
                        .iter()
                        .map(|a| a.states.len())
                        .collect()
                })
                .collect();
            counts
                .into_iter()
                .map(|page| {
                    page.into_iter()
                        .map(|n| (0..n).map(|_| self.alloc_obj_id()).collect())
                        .collect()
                })
                .collect()
        };

        // Ids for the objects multimedia annotations reference (their sound,
        // movie, media and 3D data), allocated here for the same reason.
        let referenced_ids: Vec<Vec<Vec<u32>>> = {
            let counts: Vec<Vec<usize>> = self
                .pages
                .iter()
                .map(|p| {
                    p.annotations
                        .iter()
                        .map(|a| a.referenced_object_count())
                        .collect()
                })
                .collect();
            counts
                .into_iter()
                .map(|page| {
                    page.into_iter()
                        .map(|n| (0..n).map(|_| self.alloc_obj_id()).collect())
                        .collect()
                })
                .collect()
        };

        // Build page ObjectRefs for annotation destinations (internal links)
        let page_obj_refs: Vec<ObjectRef> = page_ids
            .iter()
            .map(|(page_id, _)| ObjectRef::new(*page_id, 0))
            .collect();

        // Create page objects
        let mut page_refs: Vec<Object> = Vec::new();
        let mut page_objects: Vec<(u32, Object, Vec<u8>)> = Vec::new();
        let mut annotation_objects: Vec<(u32, Object)> = Vec::new();
        let mut form_field_objects: Vec<(u32, Object)> = Vec::new();
        // Widget appearance streams, written alongside the fields.
        let mut appearance_objects: Vec<(u32, Object)> = Vec::new();
        let mut all_field_refs: Vec<ObjectRef> = Vec::new();
        // The link and widget annotations of a tagged document: each takes a
        // `/StructParent` key after the page keys, and a `Link` or `Form`
        // structure element that holds it as an object reference
        // (ISO 32000-1:2008 §14.7.4.4; and for PDF/UA-1, the separate
        // standard ISO 14289-1, §7.18).
        let mut tagged_annots: Vec<(u32, ObjectRef, usize, &'static str)> = Vec::new();

        // Image XObjects — per page, capture the (resource_id, ImageData,
        // soft_mask_id?) tuples and pre-allocate object IDs so the main
        // page-build loop can weave them into Resources without needing
        // a second &mut borrow on `self`.
        let mut pending_per_page: Vec<Vec<super::content_stream::PendingImage>> =
            Vec::with_capacity(page_count);
        // Collect struct records per page (F-1: tagged PDF structure tree).
        // We drain them here (before the main page loop) so that the content
        // builder borrow is released before we build the StructTreeRoot below.
        let mut struct_records_per_page: Vec<Vec<StructElemRecord>> =
            Vec::with_capacity(page_count);
        let mut shadings_per_page: Vec<Vec<(String, Object)>> = Vec::with_capacity(page_count);
        let mut layers_per_page: Vec<Vec<usize>> = Vec::with_capacity(page_count);
        #[allow(clippy::type_complexity)]
        let mut memberships_per_page: Vec<
            Vec<(String, Vec<usize>, super::layers::VisibilityPolicy)>,
        > = Vec::with_capacity(page_count);
        for page_data in self.pages.iter_mut() {
            layers_per_page.push(page_data.content_builder.take_pending_layers());
            memberships_per_page.push(page_data.content_builder.take_pending_memberships());
            shadings_per_page.push(page_data.content_builder.take_pending_shadings());
            pending_per_page.push(page_data.content_builder.take_pending_images());
            struct_records_per_page.push(page_data.content_builder.take_struct_records());
        }
        let mut image_ids_per_page: Vec<Vec<(u32, Option<u32>)>> = Vec::with_capacity(page_count);
        let mut image_objects: Vec<(u32, Object, Vec<u8>)> = Vec::new();
        // Dedup: map normalized-stream-bytes hash → (img_id, soft_mask_id).
        // Hash is computed AFTER image_content_to_xobject_stream() normalizes
        // the bytes so both image APIs (image_from_bytes / ImageContent::new)
        // produce the same hash for the same logical image — fixes an earlier report.
        let mut image_dedup: HashMap<[u8; 32], (u32, Option<u32>)> = HashMap::new();
        for pending in &pending_per_page {
            let mut per_page_ids: Vec<(u32, Option<u32>)> = Vec::with_capacity(pending.len());
            for p in pending {
                // Normalize first — both APIs converge to the same stream bytes
                // here regardless of how the caller originally stored the pixels.
                let (data, soft_mask) = image_content_to_xobject_stream(&p.image);

                // Key the dedup on everything the written XObject pair
                // carries: the image dictionary (size, colour space, bit
                // depth, filter), the image bytes, and the soft mask. Two
                // images with the same colour bytes but a different alpha
                // channel, or the same bytes read at another size, are
                // different images and must not share one XObject.
                let mut dict: HashMap<String, Object> = data.build_xobject_dict();
                // The writer's image data models only the device spaces. An
                // Indexed or Lab image names its colour space as an array
                // built from the palette or calibration it carries (or the
                // write fails), never as the DeviceRGB stand-in below.
                if matches!(
                    p.image.color_space,
                    crate::elements::ColorSpace::Indexed | crate::elements::ColorSpace::Lab
                ) {
                    let samples = &p.image.data;
                    // Container data is what `image_content_to_xobject_stream`
                    // decodes, so the same test decides here: the magic number
                    // alone is not enough, since raw samples may begin with
                    // those bytes (indices 255, 216).
                    use super::image_handler::ImageData;
                    let is_container = p.image.format == crate::elements::ImageFormat::Jpeg
                        || (samples.starts_with(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A])
                            && ImageData::from_png(samples).is_ok())
                        || (samples.starts_with(&[0xFF, 0xD8])
                            && ImageData::from_jpeg(samples.to_vec()).is_ok());
                    if is_container {
                        // A PNG or JPEG file is decoded to device pixels, which
                        // are not palette indices or Lab samples.
                        return Err(crate::error::Error::InvalidOperation(
                            "an Indexed or Lab image must carry raw or Flate samples, \
                             not a PNG or JPEG file"
                                .into(),
                        ));
                    }
                    dict.insert("ColorSpace".to_string(), p.image.colour_space_object()?);
                    // The predictor's /Colors is the sample's component count,
                    // which the DeviceRGB stand-in got wrong for Indexed.
                    if let Some(Object::Dictionary(parms)) = dict.get_mut("DecodeParms") {
                        let indexed = p.image.color_space == crate::elements::ColorSpace::Indexed;
                        let colors = if indexed { 1 } else { 3 };
                        parms.insert("Colors".to_string(), Object::Integer(colors));
                    }
                }
                let soft_mask_dict = data.build_soft_mask_dict();
                let key = image_dedup_key(
                    &dict,
                    &data.data,
                    soft_mask_dict.as_ref().zip(data.soft_mask.as_deref()),
                );

                if let Some(&ids) = image_dedup.get(&key) {
                    per_page_ids.push(ids);
                    continue;
                }
                let img_id = self.alloc_obj_id();
                let soft_mask_id = if soft_mask.is_some() {
                    Some(self.alloc_obj_id())
                } else {
                    None
                };
                if let Some(sm_id) = soft_mask_id {
                    dict.insert("SMask".to_string(), Object::Reference(ObjectRef::new(sm_id, 0)));
                }
                image_objects.push((
                    img_id,
                    Object::Stream {
                        dict,
                        data: bytes::Bytes::from(data.data.clone()),
                    },
                    Vec::new(),
                ));
                if let (Some(sm_id), Some(sm_data), Some(sm_dict)) =
                    (soft_mask_id, &data.soft_mask, soft_mask_dict)
                {
                    image_objects.push((
                        sm_id,
                        Object::Stream {
                            dict: sm_dict,
                            data: bytes::Bytes::from(sm_data.clone()),
                        },
                        Vec::new(),
                    ));
                }
                image_dedup.insert(key, (img_id, soft_mask_id));
                per_page_ids.push((img_id, soft_mask_id));
            }
            image_ids_per_page.push(per_page_ids);
        }

        // Optional-content groups: one /OCG object per layer (§8.11.2.1),
        // listed in the catalog's /OCProperties and named from each page's
        // /Properties so `/OC /OCn BDC` resolves.
        let layers = self.layers.take();
        let ocg_ids: Vec<u32> = layers
            .as_ref()
            .map(|l| l.layers().iter().map(|_| self.alloc_obj_id()).collect())
            .unwrap_or_default();
        let oc_properties: Option<Object> = layers.as_ref().map(|l| {
            let refs: Vec<ObjectRef> = ocg_ids.iter().map(|id| ObjectRef::new(*id, 0)).collect();
            Object::Dictionary(l.build_oc_properties(&refs))
        });
        if let Some(l) = &layers {
            for (layer, id) in l.layers().iter().zip(&ocg_ids) {
                self.objects
                    .insert(*id, Object::Dictionary(layer.build_ocg_dict()));
            }
        }

        for (i, page_data) in self.pages.iter().enumerate() {
            let (page_id, content_id) = page_ids[i];
            let page_ref = ObjectRef::new(page_id, 0);

            // Build content stream, threading the per-font remappers
            // through so every `ShowEmbeddedText` op is renumbered into
            // the subset's dense GID space (FONT-3b).
            let raw_content = page_data
                .content_builder
                .build_with_remappers(&font_remappers)?;

            // Optionally compress the content stream
            let (content_bytes, is_compressed) = if self.config.compress {
                match compress_data(&raw_content) {
                    Ok(compressed) => (compressed, true),
                    Err(_) => (raw_content, false), // Fall back to uncompressed on error
                }
            } else {
                (raw_content, false)
            };

            // Create content stream object
            let mut content_dict = HashMap::new();
            content_dict.insert("Length".to_string(), Object::Integer(content_bytes.len() as i64));
            if is_compressed {
                content_dict.insert("Filter".to_string(), Object::Name("FlateDecode".to_string()));
            }

            // Build annotation objects for this page
            let mut annot_refs: Vec<Object> = Vec::new();
            if !page_data.annotations.is_empty() {
                let annot_dicts = page_data.annotations.build(&page_obj_refs);
                for (j, (mut annot_dict, annotation)) in annot_dicts
                    .into_iter()
                    .zip(page_data.annotations.iter())
                    .enumerate()
                {
                    let annot_id = annot_ids[i][j];
                    let ids: Vec<ObjectRef> = referenced_ids[i][j]
                        .iter()
                        .map(|&id| ObjectRef::new(id, 0))
                        .collect();
                    for (object_ref, object) in annotation.referenced_objects(
                        &ids,
                        ObjectRef::new(annot_id, 0),
                        &mut annot_dict,
                    )? {
                        appearance_objects.push((object_ref.id, object));
                    }
                    // §12.5.6.2: the annotation this one answers, and how.
                    if let Some(reply) = annotation.reply_to() {
                        let parent = annot_ids[i].get(reply.parent).copied().ok_or_else(|| {
                            crate::error::Error::InvalidOperation(format!(
                                "annotation {j} of page {i} replies to annotation {}, which the \
                                 page does not have",
                                reply.parent
                            ))
                        })?;
                        if reply.parent == j {
                            return Err(crate::error::Error::InvalidOperation(format!(
                                "annotation {j} of page {i} replies to itself"
                            )));
                        }
                        annot_dict.insert(
                            "IRT".to_string(),
                            Object::Reference(ObjectRef::new(parent, 0)),
                        );
                        if reply.kind == crate::annotation_types::ReplyType::Group {
                            annot_dict.insert("RT".to_string(), Object::Name("Group".to_string()));
                        }
                    }
                    if self.config.tagged
                        && matches!(annot_dict.get("Subtype"), Some(Object::Name(n)) if n == "Link")
                    {
                        let key = (page_count + tagged_annots.len()) as u32;
                        annot_dict.insert("StructParent".to_string(), Object::Integer(key as i64));
                        tagged_annots.push((key, ObjectRef::new(annot_id, 0), i, "Link"));
                    }
                    annotation_objects.push((annot_id, Object::Dictionary(annot_dict)));
                    annot_refs.push(Object::Reference(ObjectRef::new(annot_id, 0)));
                }
            }

            // Radio-group linkage for this page, resolved to object ids
            //. Ids are assigned above, so the parent's id is known
            // before its children are written.
            let mut parent_of: HashMap<usize, ObjectRef> = HashMap::new();
            let mut kids_of: HashMap<usize, Vec<Object>> = HashMap::new();
            for link in &page_data.radio_groups {
                let Some(&parent_id) = form_field_ids[i].get(link.parent) else {
                    continue;
                };
                let parent_ref = ObjectRef::new(parent_id, 0);
                let mut kids = Vec::new();
                for &child in &link.children {
                    let Some(&child_id) = form_field_ids[i].get(child) else {
                        continue;
                    };
                    parent_of.insert(child, parent_ref);
                    kids.push(Object::Reference(ObjectRef::new(child_id, 0)));
                }
                kids_of.insert(link.parent, kids);
            }

            // Appearance streams for this page's widgets. Ids are
            // allocated here because `/AP /N` must reference form XObjects and
            // the widget dictionaries were built before any id existed.
            let mut ap_of: HashMap<usize, HashMap<String, Object>> = HashMap::new();
            let mut single_ap_of: HashMap<usize, Object> = HashMap::new();
            for (a, pending) in page_data.pending_appearances.iter().enumerate() {
                let mut states = HashMap::new();
                for (k, (name, content)) in pending.states.iter().enumerate() {
                    let Some(&stream_id) = appearance_ids
                        .get(i)
                        .and_then(|p| p.get(a))
                        .and_then(|s| s.get(k))
                    else {
                        continue;
                    };
                    let mut dict = HashMap::new();
                    dict.insert("Type".to_string(), Object::Name("XObject".to_string()));
                    dict.insert("Subtype".to_string(), Object::Name("Form".to_string()));
                    // §12.5.5: the stream "shall be rendered inside the
                    // annotation rectangle", so the /BBox is the widget's own
                    // box with its origin at zero.
                    dict.insert(
                        "BBox".to_string(),
                        Object::Array(vec![
                            Object::Real(0.0),
                            Object::Real(0.0),
                            Object::Real(pending.rect.width as f64),
                            Object::Real(pending.rect.height as f64),
                        ]),
                    );
                    // A single-appearance widget sets a font; its stream
                    // declares that font itself (a standard
                    // base-14 font, WinAnsi-coded), so it needs nothing from the form.
                    let mut resources = HashMap::new();
                    if let Some((font, base)) = &pending.single_font {
                        let mut face = HashMap::new();
                        face.insert("Type".to_string(), Object::Name("Font".to_string()));
                        face.insert("Subtype".to_string(), Object::Name("Type1".to_string()));
                        face.insert("BaseFont".to_string(), Object::Name((*base).to_string()));
                        face.insert(
                            "Encoding".to_string(),
                            Object::Name("WinAnsiEncoding".to_string()),
                        );
                        let mut fonts = HashMap::new();
                        fonts.insert(font.clone(), Object::Dictionary(face));
                        resources.insert("Font".to_string(), Object::Dictionary(fonts));
                    }
                    dict.insert("Resources".to_string(), Object::Dictionary(resources));
                    appearance_objects.push((
                        stream_id,
                        Object::Stream {
                            dict,
                            data: content.clone().into_bytes().into(),
                        },
                    ));
                    states.insert(name.clone(), Object::Reference(ObjectRef::new(stream_id, 0)));
                }
                if pending.single_font.is_some() {
                    // One normal appearance: `/N` is the stream itself.
                    if let Some(stream) = states.remove("") {
                        single_ap_of.insert(pending.field, stream);
                    }
                    continue;
                }
                ap_of.insert(pending.field, states);
            }

            // Build form field objects for this page
            for (j, field_entry) in page_data.form_fields.iter().enumerate() {
                let field_id = form_field_ids[i][j];
                let field_ref = ObjectRef::new(field_id, 0);
                all_field_refs.push(field_ref);

                // Build merged field/widget dictionary
                let mut field_dict = field_entry.field_dict.clone();

                // A non-widget parent field is not an annotation: it takes no
                // `/P` and never enters `/Annots` (Table 30, `pdf.md:5786` —
                // `/Annots` holds "annotation dictionaries"). It takes `/Kids`
                // instead (Table 220, `pdf.md:28677`).
                //
                // The merge exception in that clause — `/Kids` may be omitted
                // when a single widget's contents are merged into the field
                // dictionary — cannot apply here: a radio group has two or more
                // widgets by construction.
                if let Some(kids) = kids_of.get(&j) {
                    field_dict.insert("Kids".to_string(), Object::Array(kids.clone()));
                    form_field_objects.push((field_id, Object::Dictionary(field_dict)));
                    continue;
                }

                // Update widget dict with correct page reference
                let mut widget_dict = field_entry.widget_dict.clone();
                widget_dict.insert("P".to_string(), Object::Reference(page_ref));

                // A widget that is one of several children of a field carries
                // `/Parent` (Table 188, `pdf.md:27243`; the field-side twin is
                // Table 220, `pdf.md:28663`).
                if let Some(parent_ref) = parent_of.get(&j) {
                    widget_dict.insert("Parent".to_string(), Object::Reference(*parent_ref));
                }

                // `/AP /N` as a state subdictionary keyed by appearance state,
                // the shape §12.7.4.2.3's EXAMPLE 1 (`pdf.md:29131`) spells out:
                // `/AP << /N << /Yes 2 0 R /Off 3 0 R >> >>`.
                if let Some(states) = ap_of.get(&j) {
                    let mut ap = HashMap::new();
                    ap.insert("N".to_string(), Object::Dictionary(states.clone()));
                    widget_dict.insert("AP".to_string(), Object::Dictionary(ap));
                }

                if let Some(stream) = single_ap_of.get(&j) {
                    let mut ap = HashMap::new();
                    ap.insert("N".to_string(), stream.clone());
                    widget_dict.insert("AP".to_string(), Object::Dictionary(ap));
                }

                // Merge widget entries into field dict (merged field/widget)
                #[expect(clippy::iter_over_hash_type, reason = "the widget's keys are distinct")]
                for (key, value) in widget_dict {
                    field_dict.insert(key, value);
                }

                if self.config.tagged {
                    let key = (page_count + tagged_annots.len()) as u32;
                    field_dict.insert("StructParent".to_string(), Object::Integer(key as i64));
                    tagged_annots.push((key, field_ref, i, "Form"));
                }
                form_field_objects.push((field_id, Object::Dictionary(field_dict)));
                annot_refs.push(Object::Reference(field_ref));
            }

            // Build Resources dict — Font always, XObject when this
            // page produced any image content during paint.
            let mut resource_entries: Vec<(&str, Object)> =
                vec![("Font", Object::Dictionary(font_resources.clone()))];
            let pending = &pending_per_page[i];
            let image_ids = &image_ids_per_page[i];
            if !pending.is_empty() {
                let mut xobject_dict: HashMap<String, Object> = HashMap::new();
                for (pi, (img_id, _)) in pending.iter().zip(image_ids.iter()) {
                    xobject_dict.insert(
                        pi.resource_id.clone(),
                        Object::Reference(ObjectRef::new(*img_id, 0)),
                    );
                }
                resource_entries.push(("XObject", Object::Dictionary(xobject_dict)));
            }
            // Shadings painted with `sh`, inline: a shading dictionary is not
            // a stream, and the ones the gradient builders produce carry their
            // function inline too (§8.7.4.3).
            if !layers_per_page[i].is_empty() || !memberships_per_page[i].is_empty() {
                let mut properties: HashMap<String, Object> = HashMap::new();
                for &index in &layers_per_page[i] {
                    if let Some(id) = ocg_ids.get(index) {
                        properties.insert(
                            format!("OC{}", index + 1),
                            Object::Reference(ObjectRef::new(*id, 0)),
                        );
                    }
                }
                // A membership dictionary may be direct under /Properties
                // (§14.6.2); its /OCGs refer to the groups written above.
                for (name, indices, policy) in &memberships_per_page[i] {
                    let ocgs: Vec<ObjectRef> = indices
                        .iter()
                        .filter_map(|&k| ocg_ids.get(k))
                        .map(|id| ObjectRef::new(*id, 0))
                        .collect();
                    let membership = super::layers::LayerMembership {
                        ocgs,
                        policy: *policy,
                    };
                    properties
                        .insert(name.clone(), Object::Dictionary(membership.build_ocmd_dict()));
                }
                resource_entries.push(("Properties", Object::Dictionary(properties)));
            }
            if !shadings_per_page[i].is_empty() {
                let shading_dict: HashMap<String, Object> =
                    shadings_per_page[i].iter().cloned().collect();
                resource_entries.push(("Shading", Object::Dictionary(shading_dict)));
            }

            // Page object
            let mut page_entries: Vec<(&str, Object)> = vec![
                ("Type", ObjectSerializer::name("Page")),
                ("Parent", ObjectSerializer::reference(pages_id, 0)),
                (
                    "MediaBox",
                    ObjectSerializer::rect(
                        0.0,
                        0.0,
                        page_data.width as f64,
                        page_data.height as f64,
                    ),
                ),
                ("Contents", ObjectSerializer::reference(content_id, 0)),
                ("Resources", ObjectSerializer::dict(resource_entries)),
            ];

            // Add Annots array if page has annotations
            if !annot_refs.is_empty() {
                page_entries.push(("Annots", Object::Array(annot_refs)));
            }

            // /Tabs for tab-navigation order (Bundle D-4)
            if let Some(c) = page_data.tab_order {
                page_entries.push(("Tabs", ObjectSerializer::name(&c.to_string())));
            }

            // Presentation: the transition into the page and how long it stays
            // (§12.4.4.1), and its user unit (Table 30).
            if let Some(transition) = &page_data.transition {
                page_entries.push(("Trans", Object::Dictionary(transition.to_dict())));
            }
            if let Some(seconds) = page_data.duration {
                page_entries.push(("Dur", Object::Real(f64::from(seconds))));
            }
            if let Some(unit) = page_data.user_unit {
                page_entries.push(("UserUnit", Object::Real(f64::from(unit))));
            }

            // /StructParents N — required for tagged PDF (F-1). Each page that
            // participates in the structure tree gets a unique integer that
            // the ParentTree number-tree uses to look up its StructElems.
            if self.config.tagged {
                page_entries.push(("StructParents", ObjectSerializer::integer(i as i64)));
            }

            // /AA page-level additional actions (open/close JS).
            let mut aa_entries: Vec<(&str, Object)> = Vec::new();
            if let Some(ref s) = page_data.page_open_script {
                let action = Object::Dictionary(HashMap::from([
                    ("Type".to_string(), ObjectSerializer::name("Action")),
                    ("S".to_string(), ObjectSerializer::name("JavaScript")),
                    ("JS".to_string(), ObjectSerializer::string(s)),
                ]));
                aa_entries.push(("O", action));
            }
            if let Some(ref s) = page_data.page_close_script {
                let action = Object::Dictionary(HashMap::from([
                    ("Type".to_string(), ObjectSerializer::name("Action")),
                    ("S".to_string(), ObjectSerializer::name("JavaScript")),
                    ("JS".to_string(), ObjectSerializer::string(s)),
                ]));
                aa_entries.push(("C", action));
            }
            if !aa_entries.is_empty() {
                page_entries.push(("AA", ObjectSerializer::dict(aa_entries)));
            }

            let page_obj = ObjectSerializer::dict(page_entries);

            page_refs.push(Object::Reference(ObjectRef::new(page_id, 0)));
            page_objects.push((page_id, page_obj, Vec::new()));
            page_objects.push((
                content_id,
                Object::Stream {
                    dict: content_dict,
                    data: bytes::Bytes::from(content_bytes),
                },
                Vec::new(),
            ));
        }

        // Pages object
        let pages_obj = ObjectSerializer::dict(vec![
            ("Type", ObjectSerializer::name("Pages")),
            ("Kids", Object::Array(page_refs)),
            ("Count", ObjectSerializer::integer(self.pages.len() as i64)),
        ]);

        // Build AcroForm if there are form fields — or an annotation whose
        // default appearance names a font: §12.7.3.3 resolves that font in
        // the interactive form's /DR, which is only written with an AcroForm.
        let annotations_name_fonts = annotation_objects
            .iter()
            .any(|(_, annot)| annot.as_dict().is_some_and(|d| d.contains_key("DA")));
        let acroform_id = if !all_field_refs.is_empty() || annotations_name_fonts {
            let id = self.alloc_obj_id();
            let mut acroform = self.acroform.take().unwrap_or_default();
            acroform.add_fields(all_field_refs);
            if self.has_signature_fields {
                acroform = acroform.signatures_exist();
            }
            let acroform_dict = acroform.build_with_resources();
            self.objects.insert(id, Object::Dictionary(acroform_dict));
            Some(id)
        } else {
            None
        };

        // Build outline (bookmarks) if one is attached. Consumes the
        // OutlineBuilder, walks its tree against the page ObjectRefs
        // we just allocated, and returns the root object ID to link
        // into the catalog. Bundle B-1.
        let mut outline_object_ids: Vec<u32> = Vec::new();
        let outline_ref = if let Some(outline) = self.outline.take() {
            if outline.names_structure_elements() {
                return Err(crate::error::Error::InvalidOperation(
                    "an outline item names a structure element (/SE), but the structure \
                     elements of a new document are numbered after its outline is built, so \
                     there is no object to name; write the outline with \
                     DocumentEditor::set_outline on a saved document instead"
                        .to_string(),
                ));
            }
            // Extract `Vec<ObjectRef>` from the already-built
            // `page_objects` (in the same insertion order as the Pages
            // /Kids array).
            let page_object_refs: Vec<ObjectRef> = page_objects
                .iter()
                .filter_map(|(id, obj, _)| match obj {
                    Object::Dictionary(dict)
                        if matches!(
                            dict.get("Type"),
                            Some(Object::Name(n)) if n == "Page"
                        ) =>
                    {
                        Some(ObjectRef::new(*id, 0))
                    },
                    _ => None,
                })
                .collect();
            if let Some(result) = outline.build(&page_object_refs, self.next_obj_id) {
                // Splice the outline's objects into the writer's object
                // table, track their IDs for the emission pass below,
                // and advance the id counter past them.
                outline_object_ids = result.objects.keys().copied().collect();
                outline_object_ids.sort_unstable();
                #[expect(
                    clippy::iter_over_hash_type,
                    reason = "each object is inserted under its own id"
                )]
                for (id, obj) in result.objects {
                    self.objects.insert(id, obj);
                }
                self.next_obj_id = result.next_obj_id;
                Some(result.root_ref)
            } else {
                None
            }
        } else {
            None
        };

        // Build /PageLabels if set. Bundle B-2. Each range becomes
        // a mapping in the number-tree, wrapped in an indirect object.
        let page_labels_id = if let Some(labels) = self.page_labels.take() {
            let id = self.alloc_obj_id();
            self.objects.insert(id, labels.build());
            Some(id)
        } else {
            None
        };

        // F-1: Build StructTreeRoot + ParentTree + per-element StructElem
        // objects when tagged PDF is enabled.
        //
        // Strategy (flat, first-cut):
        //   - Every top-level StructElemRecord from each page becomes a direct
        //     child of the StructTreeRoot /K array.
        //   - Nested child records are likewise emitted as StructElem objects
        //     whose /P points to their parent StructElem.
        //   - ParentTree: flat number-tree mapping page_index → array of
        //     StructElem refs on that page (for AT reverse lookup).
        //   - RoleMap emitted when config.role_map is non-empty (F-4).
        //
        // All struct-tree object IDs are tracked in `struct_tree_obj_ids` so
        // the serialisation pass below can emit them in order.
        let mut struct_tree_obj_ids: Vec<u32> = Vec::new();

        let struct_tree_root_id: Option<u32> = if self.config.tagged {
            // Collect all struct elem records into flat StructElem objects.
            // Page refs (for /Pg) come from the pre-built page_ids list.

            let str_root_id = self.alloc_obj_id();
            let parent_tree_id = self.alloc_obj_id();
            struct_tree_obj_ids.push(str_root_id);
            struct_tree_obj_ids.push(parent_tree_id);

            // Recursive helper: emit StructElem dicts for a record tree.
            // Returns the ObjectRef of the root element for this record.
            fn emit_struct_elems(
                record: &StructElemRecord,
                parent_ref: ObjectRef,
                page_ref: ObjectRef,
                next_id: &mut u32,
                obj_ids: &mut Vec<u32>,
                out: &mut Vec<(u32, Object)>,
                owners: &mut Vec<(u32, ObjectRef)>,
            ) -> ObjectRef {
                let my_id = *next_id;
                *next_id += 1;
                let my_ref = ObjectRef::new(my_id, 0);
                obj_ids.push(my_id);
                owners.push((record.mcid, my_ref));

                // Recurse into children first so we know their refs for /K
                let child_refs: Vec<ObjectRef> = record
                    .children
                    .iter()
                    .map(|child| {
                        emit_struct_elems(child, my_ref, page_ref, next_id, obj_ids, out, owners)
                    })
                    .collect();

                let mut dict: HashMap<String, Object> = HashMap::new();
                dict.insert("Type".to_string(), Object::Name("StructElem".to_string()));
                dict.insert("S".to_string(), Object::Name(record.structure_type.clone()));
                dict.insert("P".to_string(), Object::Reference(parent_ref));
                dict.insert("Pg".to_string(), Object::Reference(page_ref));
                // /K: either array of MCIDs + child refs, or just the MCID
                if child_refs.is_empty() {
                    // Leaf: /K is just the integer MCID
                    dict.insert("K".to_string(), Object::Integer(record.mcid as i64));
                } else {
                    // Has children: /K is an array of the MCID integer + child refs
                    let mut k_array: Vec<Object> = Vec::new();
                    k_array.push(Object::Integer(record.mcid as i64));
                    for cr in &child_refs {
                        k_array.push(Object::Reference(*cr));
                    }
                    dict.insert("K".to_string(), Object::Array(k_array));
                }
                if let Some(ref alt) = record.alt_text {
                    dict.insert("Alt".to_string(), ObjectSerializer::string(alt));
                }
                if let Some(ref lang) = record.language {
                    dict.insert("Lang".to_string(), ObjectSerializer::string(lang));
                }

                out.push((my_id, Object::Dictionary(dict)));
                my_ref
            }

            let mut all_struct_elem_objs: Vec<(u32, Object)> = Vec::new();
            // top-level refs → direct children of StructTreeRoot's /K
            let mut top_level_refs: Vec<Object> = Vec::new();
            // ParentTree entries: page_index → [StructElem refs on that page]
            let mut parent_tree_entries: Vec<Object> = Vec::new();

            let str_root_ref = ObjectRef::new(str_root_id, 0);
            for (page_idx, records) in struct_records_per_page.iter().enumerate() {
                let page_ref = ObjectRef::new(page_ids[page_idx].0, 0);

                // §14.7.4.4: the page's parent-tree array is indexed by MCID,
                // one entry per element owning one — nested elements too.
                let mut owners: Vec<(u32, ObjectRef)> = Vec::new();

                for record in records {
                    let elem_ref = emit_struct_elems(
                        record,
                        str_root_ref,
                        page_ref,
                        &mut self.next_obj_id,
                        &mut struct_tree_obj_ids,
                        &mut all_struct_elem_objs,
                        &mut owners,
                    );
                    top_level_refs.push(Object::Reference(elem_ref));
                }
                let slots = owners
                    .iter()
                    .map(|(m, _)| *m as usize + 1)
                    .max()
                    .unwrap_or(0);
                let mut page_elem_refs: Vec<Object> = vec![Object::Null; slots];
                for (mcid, owner) in owners {
                    page_elem_refs[mcid as usize] = Object::Reference(owner);
                }

                // ParentTree entry for this page (even if empty, keep indexing stable)
                parent_tree_entries.push(Object::Integer(page_idx as i64));
                parent_tree_entries.push(Object::Array(page_elem_refs));
            }

            // Known gap: PDF/UA §7.18.5 wants the `Link` element to hold the
            // link's text content as well as the annotation. The writer does
            // not record which marked-content id the link's text got, so the
            // element holds the object reference only.
            // §14.7.4.4: an annotation is held by an object reference in a
            // structure element of its own (`Link` for a link, `Form` for a
            // widget), and the parent tree maps the annotation's
            // `/StructParent` key to that element.
            for (key, annot_ref, page_idx, role) in &tagged_annots {
                let elem_id = self.next_obj_id;
                self.next_obj_id += 1;
                struct_tree_obj_ids.push(elem_id);
                let page_ref = ObjectRef::new(page_ids[*page_idx].0, 0);
                let object_ref = Object::Dictionary(HashMap::from([
                    ("Type".to_string(), Object::Name("OBJR".to_string())),
                    ("Pg".to_string(), Object::Reference(page_ref)),
                    ("Obj".to_string(), Object::Reference(*annot_ref)),
                ]));
                all_struct_elem_objs.push((
                    elem_id,
                    Object::Dictionary(HashMap::from([
                        ("Type".to_string(), Object::Name("StructElem".to_string())),
                        ("S".to_string(), Object::Name((*role).to_string())),
                        ("P".to_string(), Object::Reference(str_root_ref)),
                        ("Pg".to_string(), Object::Reference(page_ref)),
                        ("K".to_string(), object_ref),
                    ])),
                ));
                let elem_ref = ObjectRef::new(elem_id, 0);
                top_level_refs.push(Object::Reference(elem_ref));
                parent_tree_entries.push(Object::Integer(*key as i64));
                parent_tree_entries.push(Object::Reference(elem_ref));
            }

            // ParentTree number-tree (flat /Nums array form)
            let parent_tree_dict: HashMap<String, Object> =
                HashMap::from([("Nums".to_string(), Object::Array(parent_tree_entries))]);
            self.objects
                .insert(parent_tree_id, Object::Dictionary(parent_tree_dict));

            // StructTreeRoot dict
            let mut str_dict: HashMap<String, Object> = HashMap::new();
            str_dict.insert("Type".to_string(), Object::Name("StructTreeRoot".to_string()));
            str_dict.insert("K".to_string(), Object::Array(top_level_refs));
            str_dict.insert(
                "ParentTree".to_string(),
                Object::Reference(ObjectRef::new(parent_tree_id, 0)),
            );
            // ISO 14289-1 §7.1 / PDF Ref §10.6.6: ParentTreeNextKey must equal
            // the next key that would be assigned (i.e. the page count).
            str_dict.insert(
                "ParentTreeNextKey".to_string(),
                Object::Integer((page_count + tagged_annots.len()) as i64),
            );

            // F-4: /RoleMap
            if !self.config.role_map.is_empty() {
                let mut role_map_dict: HashMap<String, Object> = HashMap::new();
                for (custom, standard) in &self.config.role_map {
                    role_map_dict.insert(custom.clone(), Object::Name(standard.clone()));
                }
                str_dict.insert("RoleMap".to_string(), Object::Dictionary(role_map_dict));
            }

            self.objects
                .insert(str_root_id, Object::Dictionary(str_dict));

            // Store all StructElem objects
            for (id, obj) in all_struct_elem_objs {
                self.objects.insert(id, obj);
            }

            Some(str_root_id)
        } else {
            None
        };

        // Catalog object
        let mut catalog_entries = vec![
            ("Type", ObjectSerializer::name("Catalog")),
            ("Pages", ObjectSerializer::reference(pages_id, 0)),
        ];
        if let Some(acroform_id) = acroform_id {
            catalog_entries.push(("AcroForm", ObjectSerializer::reference(acroform_id, 0)));
        }
        if let Some(root_ref) = outline_ref {
            catalog_entries
                .push(("Outlines", ObjectSerializer::reference(root_ref.id, root_ref.gen)));
        }
        if let Some(ref props) = oc_properties {
            catalog_entries.push(("OCProperties", props.clone()));
        }
        if let Some(labels_id) = page_labels_id {
            catalog_entries.push(("PageLabels", ObjectSerializer::reference(labels_id, 0)));
        }
        if let Some(names) = self.named_destinations_tree(&page_obj_refs) {
            catalog_entries.push(("Names", names));
        }
        if let Some(ref script) = self.config.open_action_script {
            let action = Object::Dictionary(HashMap::from([
                ("Type".to_string(), ObjectSerializer::name("Action")),
                ("S".to_string(), ObjectSerializer::name("JavaScript")),
                ("JS".to_string(), ObjectSerializer::string(script)),
            ]));
            catalog_entries.push(("OpenAction", action));
        }
        // F-1/F-2: Tagged PDF catalog entries
        // Build XMP metadata stream for pdfuaid:part (PDF/UA-1 ISO 14289-1 §6.7.11).
        let xmp_metadata_id: Option<u32> = if self.config.tagged {
            // /MarkInfo << /Marked true >>
            let mark_info =
                Object::Dictionary(HashMap::from([("Marked".to_string(), Object::Boolean(true))]));
            catalog_entries.push(("MarkInfo", mark_info));

            // /StructTreeRoot ref
            if let Some(str_id) = struct_tree_root_id {
                catalog_entries.push(("StructTreeRoot", ObjectSerializer::reference(str_id, 0)));
            }

            // F-2: /Lang. ISO 14289-1 §7.2 requires the natural language to
            // be declared, and a guessed one would make a screen reader apply
            // the wrong pronunciation rules (ISO 32000-1 Table 28 leaves an
            // absent entry as "unknown"). This document claims PDF/UA, so
            // without a language the claim would be false: refuse to write it
            // rather than write the claim or drop it silently.
            match self.config.language.as_deref() {
                Some(lang) => catalog_entries.push(("Lang", ObjectSerializer::string(lang))),
                None => {
                    return Err(crate::error::Error::InvalidOperation(
                        "a PDF/UA document needs its natural language (ISO 14289-1 7.2); set \
                         one with with_language(..) / language(..) or do not request \
                         tagged_pdf_ua1()"
                            .into(),
                    ));
                },
            }

            // /ViewerPreferences << /DisplayDocTitle true >>
            let viewer_prefs = Object::Dictionary(HashMap::from([(
                "DisplayDocTitle".to_string(),
                Object::Boolean(true),
            )]));
            catalog_entries.push(("ViewerPreferences", viewer_prefs));

            // ISO 14289-1 §6.7.11: PDF/UA documents must carry an XMP metadata
            // stream in the document catalog with pdfuaid:part set to 1 (UA-1).
            let title = self.config.title.as_deref().unwrap_or("").to_string();
            let creator = self
                .config
                .creator
                .as_deref()
                .unwrap_or("pdf_oxide")
                .to_string();
            // A caller-supplied packet wins: they asked for specific metadata
            // and silently replacing it with the generated PDF/UA one would be
            // the same class of surprise an earlier report is about.
            let xmp = match self.custom_xmp.clone() {
                Some(bytes) => bytes,
                None => build_pdfua_xmp(
                    &title,
                    &creator,
                    self.config.language.as_deref().unwrap_or("x-default"),
                ),
            };
            let xmp_id = self.alloc_obj_id();
            let mut xmp_dict: HashMap<String, Object> = HashMap::new();
            xmp_dict.insert("Type".to_string(), Object::Name("Metadata".to_string()));
            xmp_dict.insert("Subtype".to_string(), Object::Name("XML".to_string()));
            xmp_dict.insert("Length".to_string(), Object::Integer(xmp.len() as i64));
            self.objects.insert(
                xmp_id,
                Object::Stream {
                    dict: xmp_dict,
                    data: bytes::Bytes::from(xmp),
                },
            );
            catalog_entries.push(("Metadata", ObjectSerializer::reference(xmp_id, 0)));
            Some(xmp_id)
        } else if let Some(xmp) = self.custom_xmp.clone() {
            // The untagged case, which had no path at all before.
            let xmp_id = self.alloc_obj_id();
            let mut xmp_dict: HashMap<String, Object> = HashMap::new();
            xmp_dict.insert("Type".to_string(), Object::Name("Metadata".to_string()));
            xmp_dict.insert("Subtype".to_string(), Object::Name("XML".to_string()));
            xmp_dict.insert("Length".to_string(), Object::Integer(xmp.len() as i64));
            self.objects.insert(
                xmp_id,
                Object::Stream {
                    dict: xmp_dict,
                    data: bytes::Bytes::from(xmp),
                },
            );
            catalog_entries.push(("Metadata", ObjectSerializer::reference(xmp_id, 0)));
            Some(xmp_id)
        } else {
            None
        };
        let catalog_obj = ObjectSerializer::dict(catalog_entries);

        // Info object (optional metadata)
        let info_id = self.alloc_obj_id();
        let mut info_entries = Vec::new();
        if let Some(title) = &self.config.title {
            info_entries.push(("Title", ObjectSerializer::string(title)));
        }
        if let Some(author) = &self.config.author {
            info_entries.push(("Author", ObjectSerializer::string(author)));
        }
        if let Some(subject) = &self.config.subject {
            info_entries.push(("Subject", ObjectSerializer::string(subject)));
        }
        if let Some(keywords) = &self.config.keywords {
            info_entries.push(("Keywords", ObjectSerializer::string(keywords)));
        }
        if let Some(creator) = &self.config.creator {
            info_entries.push(("Creator", ObjectSerializer::string(creator)));
        }
        // Table 317: the product that wrote the PDF — named in the XMP packet
        // as `pdf:Producer` too, so the two stores agree.
        info_entries.push(("Producer", ObjectSerializer::string(&producer_name())));
        let info_obj = ObjectSerializer::dict(info_entries);

        // Every object of the file, in the order it is laid out.
        let mut emitted: Vec<(u32, Object)> = Vec::new();
        // Catalog
        emitted.push((catalog_id, catalog_obj.clone()));

        // Pages
        emitted.push((pages_id, pages_obj.clone()));

        // Font objects (Base-14), in id order: `fonts` is a HashMap by
        // name, and iterating it laid the fonts out differently on every
        // write of the same document — valid files, not the same bytes.
        let mut font_refs: Vec<ObjectRef> = self.fonts.values().copied().collect();
        font_refs.sort_unstable_by_key(|r| r.id);
        for font_ref in &font_refs {
            if let Some(font_obj) = self.objects.get(&font_ref.id) {
                emitted.push((font_ref.id, font_obj.clone()));
            }
        }

        // Embedded font objects (FONT-3): the five-object graph per font
        // (Type 0, CIDFontType2, FontDescriptor, FontFile2 stream,
        // ToUnicode stream).
        for &id in &embedded_object_ids {
            if let Some(obj) = self.objects.get(&id) {
                emitted.push((id, obj.clone()));
            }
        }

        // Page and content objects
        for (obj_id, obj, _) in &page_objects {
            emitted.push((*obj_id, obj.clone()));
        }

        // Image XObject streams (from HTML <img> / add_element Image).
        for (obj_id, obj, _) in &image_objects {
            emitted.push((*obj_id, obj.clone()));
        }

        // Hoist any inline appearance streams (e.g. a watermark's `/AP /N`)
        // into their own indirect objects — a stream may not be a direct
        // dictionary value. New ids come from `next_obj_id` and the extracted
        // streams are appended so they get xref entries below.
        let mut hoisted_ap_objects: Vec<(u32, Object)> = Vec::new();
        for (_, annot_obj) in annotation_objects.iter_mut() {
            if let Object::Dictionary(annot_dict) = annot_obj {
                hoisted_ap_objects
                    .extend(hoist_appearance_streams(annot_dict, &mut self.next_obj_id));
            }
        }
        annotation_objects.extend(hoisted_ap_objects);

        // Annotation objects
        for (annot_id, annot_obj) in &annotation_objects {
            emitted.push((*annot_id, annot_obj.clone()));
        }

        // Form field objects
        for (field_id, field_obj) in &form_field_objects {
            emitted.push((*field_id, field_obj.clone()));
        }

        // Widget appearance streams
        for (ap_id, ap_obj) in &appearance_objects {
            emitted.push((*ap_id, ap_obj.clone()));
        }

        // AcroForm object (if present)
        if let Some(acroform_id) = acroform_id {
            if let Some(acroform_obj) = self.objects.get(&acroform_id) {
                emitted.push((acroform_id, acroform_obj.clone()));
            }
        }

        // Outline objects (root + every item). Bundle B-1.
        for &id in &outline_object_ids {
            if let Some(obj) = self.objects.get(&id) {
                emitted.push((id, obj.clone()));
            }
        }

        // Optional-content groups (layers).
        for &id in &ocg_ids {
            if let Some(obj) = self.objects.get(&id) {
                emitted.push((id, obj.clone()));
            }
        }

        // PageLabels number tree (if set). Bundle B-2.
        if let Some(id) = page_labels_id {
            if let Some(obj) = self.objects.get(&id) {
                emitted.push((id, obj.clone()));
            }
        }

        // F-1: StructTreeRoot + ParentTree + StructElem objects (tagged PDF).
        // Emit in insertion order (struct_tree_obj_ids preserves this).
        for &id in &struct_tree_obj_ids {
            if let Some(obj) = self.objects.get(&id) {
                emitted.push((id, obj.clone()));
            }
        }

        // ISO 14289-1 §6.7.11: XMP metadata stream (tagged PDF only).
        if let Some(xmp_id) = xmp_metadata_id {
            if let Some(obj) = self.objects.get(&xmp_id) {
                emitted.push((xmp_id, obj.clone()));
            }
        }

        // Info object
        emitted.push((info_id, info_obj.clone()));

        // §7.5.4: a cross-reference entry is positional -- entry N describes
        // object N -- and the subsection header `0 n` promises n entries. An
        // allocated id that was never emitted would shift every later entry
        // onto the wrong object, so refuse to write such a table.
        let mut ids: Vec<u32> = emitted.iter().map(|(id, _)| *id).collect();
        ids.sort_unstable();
        check_xref_covers_every_id(ids.iter().copied(), self.next_obj_id)?;

        if self.object_streams {
            write_with_object_streams(
                &mut output,
                &emitted,
                &mut self.next_obj_id,
                (catalog_id, info_id),
                self.config.compress,
                &serializer,
            )?;
            return Ok((output, warnings));
        }
        for (id, object) in &emitted {
            xref_offsets.push((*id, output.len()));
            output.extend_from_slice(&serializer.try_serialize_indirect(*id, 0, object)?);
        }
        xref_offsets.sort_by_key(|(id, _)| *id);

        // Write xref table
        let xref_start = output.len();
        writeln!(output, "xref")?;
        writeln!(output, "0 {}", self.next_obj_id)?;

        // Object 0 is always free
        writeln!(output, "0000000000 65535 f ")?;

        // Sort xref entries by object ID
        xref_offsets.sort_by_key(|(id, _)| *id);

        for (_, offset) in &xref_offsets {
            writeln!(output, "{:010} 00000 n ", offset)?;
        }

        // Write trailer. §14.4: the file identifier, a digest of the file's
        // contents; on a new file its permanent and changing halves are the
        // same.
        let id = file_identifier(&[&output]);
        let id_string = || Object::String(id.to_vec());
        let trailer = ObjectSerializer::dict(vec![
            ("Size", ObjectSerializer::integer(self.next_obj_id as i64)),
            ("Root", ObjectSerializer::reference(catalog_id, 0)),
            ("Info", ObjectSerializer::reference(info_id, 0)),
            ("ID", Object::Array(vec![id_string(), id_string()])),
        ]);

        writeln!(output, "trailer")?;
        output.extend_from_slice(&serializer.try_serialize(&trailer)?);
        writeln!(output)?;
        writeln!(output, "startxref")?;
        writeln!(output, "{}", xref_start)?;
        write!(output, "%%EOF")?;

        Ok((output, warnings))
    }

    /// Save the PDF to a file.
    pub fn save(self, path: impl AsRef<std::path::Path>) -> Result<()> {
        let bytes = self.finish()?;
        std::fs::write(path, bytes)?;
        Ok(())
    }
}

impl Default for PdfWriter {
    fn default() -> Self {
        Self::new()
    }
}

/// Write `emitted` as a file with compressed object streams and a
/// cross-reference stream (ISO 32000-1:2008 §7.5.7, §7.5.8) after the header
/// already in `output`.
///
/// Streams stay where they are; §7.5.7 bars them from object streams, and
/// every other object, all of generation 0, is packed. Ids for the object
/// streams and the cross-reference stream come from `next_obj_id`, after
/// every id the document has.
fn write_with_object_streams(
    output: &mut Vec<u8>,
    emitted: &[(u32, Object)],
    next_obj_id: &mut u32,
    (catalog_id, info_id): (u32, u32),
    compress: bool,
    serializer: &ObjectSerializer,
) -> Result<()> {
    use super::object_streams::{
        add_free_entries, write_cross_reference_stream, write_objects_packed,
    };
    let objects: Vec<(u32, u16, Object)> =
        emitted.iter().map(|(id, o)| (*id, 0, o.clone())).collect();
    let write_indirect = |id: u32, generation: u16, object: &Object| -> Result<Vec<u8>> {
        Ok(serializer.try_serialize_indirect(id, generation, object)?)
    };
    let mut entries =
        write_objects_packed(output, &objects, &|_| false, next_obj_id, compress, &write_indirect)?;
    let xref_id = *next_obj_id;
    *next_obj_id += 1;
    let size = *next_obj_id;
    // Object 0 heads the free list; every other number up to the stream's own
    // is in use (`check_xref_covers_every_id` held before this was called).
    add_free_entries(&mut entries, xref_id);
    // §14.4: the file identifier, a digest of what is written so far.
    let identifier = file_identifier(&[output.as_slice()]);
    let id_string = || Object::String(identifier.to_vec());
    write_cross_reference_stream(
        output,
        &mut entries,
        xref_id,
        size,
        vec![
            ("Root", ObjectSerializer::reference(catalog_id, 0)),
            ("Info", ObjectSerializer::reference(info_id, 0)),
            ("ID", Object::Array(vec![id_string(), id_string()])),
        ],
        compress,
    )?;
    // The shared writer ends its section with a line break; this writer's
    // classic layout ends at `%%EOF`, and so does this one.
    if output.ends_with(b"\n") {
        output.pop();
    }
    Ok(())
}

/// Build a minimal XMP packet that satisfies ISO 14289-1 §6.7.11 (PDF/UA-1).
/// Returns raw UTF-8 bytes (no BOM, no padding).
/// A file identifier (§14.4): the first 16 bytes of the SHA-256 of `parts`.
/// §14.4 asks for a message digest over what makes the file distinct; a digest
/// of what is written keeps two saves of the same document byte-identical.
pub(crate) fn file_identifier(parts: &[&[u8]]) -> [u8; 16] {
    use sha2::{Digest, Sha256};
    let mut hasher = Sha256::new();
    for part in parts {
        hasher.update(part);
    }
    let digest = hasher.finalize();
    let mut id = [0u8; 16];
    id.copy_from_slice(&digest[..16]);
    id
}

/// The key under which two image placements share one image XObject: the
/// SHA-256 of a canonical encoding of the image dictionary, the image bytes,
/// and the soft mask (a presence flag, then its dictionary and bytes).
///
/// Every field is length-prefixed and dictionary keys are sorted, so two
/// different (dictionary, data, mask) triples cannot encode to the same byte
/// sequence.
pub(crate) fn image_dedup_key(
    dict: &HashMap<String, Object>,
    data: &[u8],
    soft_mask: Option<(&HashMap<String, Object>, &[u8])>,
) -> [u8; 32] {
    use sha2::{Digest, Sha256};
    let mut hasher = Sha256::new();
    feed_canonical_dict(&mut hasher, dict);
    feed_len_prefixed(&mut hasher, data);
    match soft_mask {
        None => hasher.update([0u8]),
        Some((mask_dict, mask_data)) => {
            hasher.update([1u8]);
            feed_canonical_dict(&mut hasher, mask_dict);
            feed_len_prefixed(&mut hasher, mask_data);
        },
    }
    let mut key = [0u8; 32];
    key.copy_from_slice(&hasher.finalize());
    key
}

/// Feed `bytes` to `hasher` behind its length as a little-endian u64.
fn feed_len_prefixed(hasher: &mut sha2::Sha256, bytes: &[u8]) {
    use sha2::Digest;
    hasher.update((bytes.len() as u64).to_le_bytes());
    hasher.update(bytes);
}

/// Feed a dictionary to `hasher` with its keys in sorted order.
fn feed_canonical_dict(hasher: &mut sha2::Sha256, dict: &HashMap<String, Object>) {
    use sha2::Digest;
    let mut keys: Vec<&String> = dict.keys().collect();
    keys.sort();
    hasher.update((keys.len() as u64).to_le_bytes());
    for key in keys {
        feed_len_prefixed(hasher, key.as_bytes());
        feed_canonical_object(hasher, &dict[key]);
    }
}

/// Feed one object to `hasher` as a type tag followed by its length-prefixed
/// content, so values of different types or lengths never run together.
fn feed_canonical_object(hasher: &mut sha2::Sha256, obj: &Object) {
    use sha2::Digest;
    match obj {
        Object::Null => hasher.update([0u8]),
        Object::Boolean(b) => hasher.update([1u8, *b as u8]),
        Object::Integer(i) => {
            hasher.update([2u8]);
            hasher.update(i.to_le_bytes());
        },
        Object::Real(r) => {
            hasher.update([3u8]);
            hasher.update(r.to_bits().to_le_bytes());
        },
        Object::String(bytes) => {
            hasher.update([4u8]);
            feed_len_prefixed(hasher, bytes);
        },
        Object::Name(name) => {
            hasher.update([5u8]);
            feed_len_prefixed(hasher, name.as_bytes());
        },
        Object::Array(items) => {
            hasher.update([6u8]);
            hasher.update((items.len() as u64).to_le_bytes());
            for item in items {
                feed_canonical_object(hasher, item);
            }
        },
        Object::Dictionary(dict) => {
            hasher.update([7u8]);
            feed_canonical_dict(hasher, dict);
        },
        Object::Stream { dict, data } => {
            hasher.update([8u8]);
            feed_canonical_dict(hasher, dict);
            feed_len_prefixed(hasher, data);
        },
        Object::Reference(r) => {
            hasher.update([9u8]);
            hasher.update(r.id.to_le_bytes());
            hasher.update(r.gen.to_le_bytes());
        },
    }
}

/// The `/Producer` this writer names: the library and its version.
fn producer_name() -> String {
    format!("pdf_oxide {}", env!("CARGO_PKG_VERSION"))
}

fn build_pdfua_xmp(title: &str, creator: &str, lang: &str) -> Vec<u8> {
    // Escape the three free-text fields for XML attribute/element contexts.
    fn xml_escape(s: &str) -> String {
        s.replace('&', "&amp;")
            .replace('<', "&lt;")
            .replace('>', "&gt;")
            .replace('"', "&quot;")
    }
    let title_e = xml_escape(title);
    let creator_e = xml_escape(creator);
    let lang_e = xml_escape(lang);
    let producer = xml_escape(&producer_name());

    let xmp = format!(
        r#"<?xpacket begin="" id="W5M0MpCehiHzreSzNTczkc9d"?>
<x:xmpmeta xmlns:x="adobe:ns:meta/">
 <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
  <rdf:Description rdf:about=""
      xmlns:dc="http://purl.org/dc/elements/1.1/"
      xmlns:xmp="http://ns.adobe.com/xap/1.0/"
      xmlns:pdf="http://ns.adobe.com/pdf/1.3/"
      xmlns:pdfuaid="http://www.aiim.org/pdfua/ns/id/">
   <dc:title><rdf:Alt><rdf:li xml:lang="{lang}">{title}</rdf:li></rdf:Alt></dc:title>
   <dc:creator><rdf:Seq><rdf:li>{creator}</rdf:li></rdf:Seq></dc:creator>
   <xmp:CreatorTool>{creator}</xmp:CreatorTool>
   <pdf:Producer>{producer}</pdf:Producer>
   <pdfuaid:part>1</pdfuaid:part>
  </rdf:Description>
 </rdf:RDF>
</x:xmpmeta>
<?xpacket end="w"?>"#,
        lang = lang_e,
        title = title_e,
        creator = creator_e,
    );
    xmp.into_bytes()
}

/// Convert an [`elements::ImageContent`] (what `PageBuilder::add_element`
/// accepts) into the matching [`super::image_handler::ImageData`] so
/// the XObject stream dictionary + soft mask dict can be emitted. The
/// two structs carry the same payload but are owned by different
/// layers — this keeps the paint pipeline plugged into the standard
/// writer-side serializer without reaching across module boundaries.
pub(crate) fn image_content_to_xobject_stream(
    image: &crate::elements::ImageContent,
) -> (super::image_handler::ImageData, Option<Vec<u8>>) {
    use super::image_handler::{ColorSpace as WColorSpace, ImageData, ImageFormat as WImageFormat};

    // If the caller passed raw PNG or JPEG file bytes directly (e.g. via
    // `ImageContent::new()` without going through `image_from_bytes()`),
    // decode them now so the XObject gets the correct pixel dimensions,
    // colour space, filter params, and PNG per-row filter bytes.
    //
    // Detection is by magic number rather than `image.format` so we catch
    // both cases: (a) format tag matches bytes, (b) caller passed a PNG
    // buffer but labelled it as something else.
    let raw = &image.data;

    // PNG magic: \x89 P N G \r \n \x1a \n
    if raw.len() >= 8 && raw[..8] == [0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A] {
        if let Ok(decoded) = ImageData::from_png(raw) {
            let soft_mask = decoded.soft_mask.clone();
            return (decoded, soft_mask);
        }
    }

    // JPEG magic: \xFF \xD8
    if raw.len() >= 2 && raw[0] == 0xFF && raw[1] == 0xD8 {
        if let Ok(decoded) = ImageData::from_jpeg(raw.to_vec()) {
            // JPEG has no alpha channel.
            return (decoded, None);
        }
    }

    // Pre-processed path: data was already encoded by `ImageData::from_png()`
    // (Flate-compressed pixels with per-row filter bytes) or is raw pixels.
    let color_space = match image.color_space {
        crate::elements::ColorSpace::Gray => WColorSpace::DeviceGray,
        crate::elements::ColorSpace::CMYK => WColorSpace::DeviceCMYK,
        crate::elements::ColorSpace::RGB => WColorSpace::DeviceRGB,
        // `ImageData` models only the device spaces, so Indexed and Lab get
        // a placeholder here. `PdfWriter::finish` replaces the dictionary's
        // /ColorSpace with the array built by
        // `ImageContent::colour_space_object`, or fails when the image
        // carries no palette or calibration; nothing is written as RGB.
        crate::elements::ColorSpace::Indexed | crate::elements::ColorSpace::Lab => {
            WColorSpace::DeviceRGB
        },
    };
    let format = match image.format {
        crate::elements::ImageFormat::Jpeg => WImageFormat::Jpeg,
        crate::elements::ImageFormat::Png => WImageFormat::Png,
        _ => WImageFormat::Raw,
    };
    // Carry the alpha channel forward if the caller attached one
    // (PNG RGBA / LA). `ImageData::from_png` compresses alpha upstream,
    // so `soft_mask` here is already the FlateDecode payload ready to
    // stream straight into the /SMask XObject.
    let soft_mask = image.soft_mask.clone();
    let data = ImageData {
        width: image.width,
        height: image.height,
        bits_per_component: image.bits_per_component,
        color_space,
        format,
        data: image.data.clone(),
        soft_mask: soft_mask.clone(),
    };
    (data, soft_mask)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_header_version_must_be_a_defined_one() {
        for bad in ["abc", "2", "", "1.8", "1.7\n", "1.77", "2.0\n", "2.1"] {
            let mut writer = PdfWriter::with_config(PdfWriterConfig {
                version: bad.to_string(),
                ..PdfWriterConfig::default()
            });
            writer.add_letter_page().finish();
            assert!(writer.finish().is_err(), "{bad:?}");
        }
        let mut writer = PdfWriter::with_config(PdfWriterConfig {
            version: "1.4".to_string(),
            ..PdfWriterConfig::default()
        });
        writer.add_letter_page().finish();
        assert!(writer.finish().unwrap().starts_with(b"%PDF-1.4\n"));
        let mut writer = PdfWriter::with_config(PdfWriterConfig {
            version: "2.0".to_string(),
            ..PdfWriterConfig::default()
        });
        writer.add_letter_page().finish();
        assert!(writer.finish().unwrap().starts_with(b"%PDF-2.0\n"));
    }

    #[test]
    fn test_object_streams_hold_at_most_the_group_size_and_cover_every_object() {
        let count = 2 * super::super::object_streams::OBJECTS_PER_OBJECT_STREAM + 1;
        let emitted: Vec<(u32, Object)> = (1..=count as u32)
            .map(|id| (id, Object::Integer(i64::from(id))))
            .collect();
        let mut output = b"%PDF-1.7\n".to_vec();
        let mut next_obj_id = count as u32 + 1;
        // Ids 1..=count are the documents; the catalog and info are among them.
        write_with_object_streams(
            &mut output,
            &emitted,
            &mut next_obj_id,
            (1, 2),
            false,
            &ObjectSerializer::compact(),
        )
        .expect("write");
        let text = String::from_utf8_lossy(&output).into_owned();
        assert_eq!(
            text.matches("/Type /ObjStm")
                .count()
                .max(text.matches("/Type/ObjStm").count()),
            3
        );
        // Three object streams and one cross-reference stream took the next ids.
        assert_eq!(next_obj_id, count as u32 + 1 + 3 + 1);
    }

    #[test]
    fn test_xref_check_rejects_a_missing_or_repeated_object() {
        assert!(check_xref_covers_every_id([1, 2, 3].into_iter(), 4).is_ok());
        assert!(check_xref_covers_every_id(std::iter::empty(), 1).is_ok());
        // Object 2 allocated but never written.
        assert!(check_xref_covers_every_id([1, 3].into_iter(), 4).is_err());
        // The last allocated object never written.
        assert!(check_xref_covers_every_id([1, 2].into_iter(), 4).is_err());
        // The same object written twice.
        assert!(check_xref_covers_every_id([1, 2, 2].into_iter(), 4).is_err());
    }

    #[test]
    fn test_tagged_document_without_language_fails_to_finish() {
        let mut writer = PdfWriter::with_config(PdfWriterConfig::default().tagged_pdf_ua1());
        writer.add_letter_page().finish();
        let err = writer.finish().expect_err("PDF/UA needs a language");
        assert!(err.to_string().contains("natural language"), "{err}");

        let mut writer = PdfWriter::with_config(
            PdfWriterConfig::default()
                .tagged_pdf_ua1()
                .with_language("de"),
        );
        writer.add_letter_page().finish();
        let (bytes, warnings) = writer.finish_with_warnings().unwrap();
        assert!(warnings.is_empty());
        assert!(String::from_utf8_lossy(&bytes).contains("/Lang (de)"));
    }

    #[test]
    fn test_create_empty_pdf() {
        let writer = PdfWriter::new();
        let mut writer = writer;
        writer.add_letter_page().finish();
        let bytes = writer.finish().unwrap();

        let content = String::from_utf8_lossy(&bytes);
        assert!(content.starts_with("%PDF-1.7"));
        assert!(content.contains("/Type /Catalog"));
        assert!(content.contains("/Type /Pages"));
        assert!(content.contains("/Type /Page"));
        assert!(content.contains("%%EOF"));
    }

    #[test]
    fn test_pdf_with_text() {
        let mut writer = PdfWriter::new();
        {
            let mut page = writer.add_letter_page();
            page.add_text("Hello, World!", 72.0, 720.0, "Helvetica", 12.0);
            page.finish();
        }

        let bytes = writer.finish().unwrap();
        let content = String::from_utf8_lossy(&bytes);

        assert!(content.contains("/Type /Font"));
        assert!(content.contains("/BaseFont /Helvetica"));
        assert!(content.contains("BT"));
        assert!(content.contains("(Hello, World!) Tj"));
        assert!(content.contains("ET"));
    }

    #[test]
    fn test_pdf_with_metadata() {
        let config = PdfWriterConfig::default()
            .with_title("Test Document")
            .with_author("Test Author");

        let mut writer = PdfWriter::with_config(config);
        writer.add_letter_page().finish();

        let bytes = writer.finish().unwrap();
        let content = String::from_utf8_lossy(&bytes);

        assert!(content.contains("/Title (Test Document)"));
        assert!(content.contains("/Author (Test Author)"));
    }

    #[test]
    fn test_multiple_pages() {
        let mut writer = PdfWriter::new();
        writer.add_letter_page().finish();
        writer.add_a4_page().finish();

        let bytes = writer.finish().unwrap();
        let content = String::from_utf8_lossy(&bytes);

        assert!(content.contains("/Count 2"));
        // Two MediaBox entries for different page sizes
        assert!(content.contains("[0 0 612 792]")); // Letter
        assert!(content.contains("[0 0 595 842]")); // A4
    }

    #[test]
    fn test_page_builder() {
        let mut writer = PdfWriter::new();
        {
            let mut page = writer.add_letter_page();
            page.add_text("Line 1", 72.0, 720.0, "Helvetica", 12.0);
            page.add_text("Line 2", 72.0, 700.0, "Helvetica", 12.0);
            page.finish();
        }

        let bytes = writer.finish().unwrap();
        assert!(!bytes.is_empty());
    }

    #[test]
    fn test_pdf_with_link_annotation() {
        let mut writer = PdfWriter::new();
        {
            let mut page = writer.add_letter_page();
            page.add_text("Click here to visit Rust", 72.0, 720.0, "Helvetica", 12.0);
            page.link(Rect::new(72.0, 720.0, 150.0, 12.0), "https://www.rust-lang.org");
            page.finish();
        }

        let bytes = writer.finish().unwrap();
        let content = String::from_utf8_lossy(&bytes);

        // Verify annotation structure
        assert!(content.contains("/Type /Annot"));
        assert!(content.contains("/Subtype /Link"));
        assert!(content.contains("/Annots"));
        assert!(content.contains("rust-lang.org"));
    }

    #[test]
    fn test_pdf_with_internal_link() {
        let mut writer = PdfWriter::new();

        // Page 1 with link to page 2
        {
            let mut page = writer.add_letter_page();
            page.add_text("Go to page 2", 72.0, 720.0, "Helvetica", 12.0);
            page.internal_link(Rect::new(72.0, 720.0, 100.0, 12.0), 1);
            page.finish();
        }

        // Page 2 (target)
        {
            let mut page = writer.add_letter_page();
            page.add_text("This is page 2", 72.0, 720.0, "Helvetica", 12.0);
            page.finish();
        }

        let bytes = writer.finish().unwrap();
        let content = String::from_utf8_lossy(&bytes);

        assert!(content.contains("/Type /Annot"));
        assert!(content.contains("/Subtype /Link"));
        assert!(content.contains("/Dest")); // Destination for internal link
        assert!(content.contains("/Fit")); // Fit mode
    }

    #[test]
    fn test_pdf_with_multiple_annotations() {
        let mut writer = PdfWriter::new();
        {
            let mut page = writer.add_letter_page();
            page.link(Rect::new(72.0, 720.0, 100.0, 12.0), "https://example1.com");
            page.link(Rect::new(72.0, 700.0, 100.0, 12.0), "https://example2.com");
            page.link(Rect::new(72.0, 680.0, 100.0, 12.0), "https://example3.com");
            page.finish();
        }

        let bytes = writer.finish().unwrap();
        let content = String::from_utf8_lossy(&bytes);

        // Count occurrences of /Type /Annot
        let annot_count = content.matches("/Type /Annot").count();
        assert_eq!(annot_count, 3, "Expected 3 annotations");
    }

    #[test]
    fn test_pdf_with_highlight() {
        let mut writer = PdfWriter::new();
        {
            let mut page = writer.add_letter_page();
            page.add_text("Important text to highlight", 72.0, 720.0, "Helvetica", 12.0);
            page.highlight_rect(Rect::new(72.0, 720.0, 150.0, 12.0));
            page.finish();
        }

        let bytes = writer.finish().unwrap();
        let content = String::from_utf8_lossy(&bytes);

        assert!(content.contains("/Type /Annot"));
        assert!(content.contains("/Subtype /Highlight"));
        assert!(content.contains("/QuadPoints"));
        assert!(content.contains("/Annots"));
    }

    #[test]
    fn test_pdf_with_all_text_markup_types() {
        let mut writer = PdfWriter::new();
        {
            let mut page = writer.add_letter_page();
            // Add all four text markup types
            page.highlight_rect(Rect::new(72.0, 720.0, 100.0, 12.0));
            page.underline_rect(Rect::new(72.0, 700.0, 100.0, 12.0));
            page.strikeout_rect(Rect::new(72.0, 680.0, 100.0, 12.0));
            page.squiggly_rect(Rect::new(72.0, 660.0, 100.0, 12.0));
            page.finish();
        }

        let bytes = writer.finish().unwrap();
        let content = String::from_utf8_lossy(&bytes);

        assert!(content.contains("/Subtype /Highlight"));
        assert!(content.contains("/Subtype /Underline"));
        assert!(content.contains("/Subtype /StrikeOut"));
        assert!(content.contains("/Subtype /Squiggly"));

        // Should have 4 annotations
        let annot_count = content.matches("/Type /Annot").count();
        assert_eq!(annot_count, 4, "Expected 4 text markup annotations");
    }

    #[test]
    fn test_pdf_with_mixed_annotations() {
        let mut writer = PdfWriter::new();
        {
            let mut page = writer.add_letter_page();
            // Mix link and text markup annotations
            page.link(Rect::new(72.0, 720.0, 100.0, 12.0), "https://example.com");
            page.highlight_rect(Rect::new(72.0, 700.0, 100.0, 12.0));
            page.underline_rect(Rect::new(72.0, 680.0, 100.0, 12.0));
            page.finish();
        }

        let bytes = writer.finish().unwrap();
        let content = String::from_utf8_lossy(&bytes);

        // Should have 3 annotations total
        let annot_count = content.matches("/Type /Annot").count();
        assert_eq!(annot_count, 3, "Expected 3 mixed annotations");

        assert!(content.contains("/Subtype /Link"));
        assert!(content.contains("/Subtype /Highlight"));
        assert!(content.contains("/Subtype /Underline"));
    }

    #[test]
    fn test_pdf_with_sticky_note() {
        let mut writer = PdfWriter::new();
        {
            let mut page = writer.add_letter_page();
            page.add_text("Document with a note", 72.0, 720.0, "Helvetica", 12.0);
            page.sticky_note(Rect::new(72.0, 700.0, 24.0, 24.0), "This is an important note!");
            page.finish();
        }

        let bytes = writer.finish().unwrap();
        let content = String::from_utf8_lossy(&bytes);

        assert!(content.contains("/Type /Annot"));
        assert!(content.contains("/Subtype /Text"));
        assert!(content.contains("/Name /Note"));
        assert!(content.contains("/Annots"));
        assert!(content.contains("important note"));
    }

    #[test]
    fn test_pdf_with_comment_annotation() {
        let mut writer = PdfWriter::new();
        {
            let mut page = writer.add_letter_page();
            page.comment(Rect::new(72.0, 720.0, 24.0, 24.0), "Review comment here");
            page.finish();
        }

        let bytes = writer.finish().unwrap();
        let content = String::from_utf8_lossy(&bytes);

        assert!(content.contains("/Type /Annot"));
        assert!(content.contains("/Subtype /Text"));
        assert!(content.contains("/Name /Comment"));
    }

    #[test]
    fn test_pdf_with_text_note_icons() {
        use crate::annotation_types::TextAnnotationIcon;

        let mut writer = PdfWriter::new();
        {
            let mut page = writer.add_letter_page();
            // Add notes with different icons
            page.text_note_with_icon(
                Rect::new(72.0, 720.0, 24.0, 24.0),
                "Help note",
                TextAnnotationIcon::Help,
            );
            page.text_note_with_icon(
                Rect::new(100.0, 720.0, 24.0, 24.0),
                "Key note",
                TextAnnotationIcon::Key,
            );
            page.text_note_with_icon(
                Rect::new(128.0, 720.0, 24.0, 24.0),
                "Insert note",
                TextAnnotationIcon::Insert,
            );
            page.finish();
        }

        let bytes = writer.finish().unwrap();
        let content = String::from_utf8_lossy(&bytes);

        assert!(content.contains("/Name /Help"));
        assert!(content.contains("/Name /Key"));
        assert!(content.contains("/Name /Insert"));

        // Should have 3 text annotations
        let annot_count = content.matches("/Subtype /Text").count();
        assert_eq!(annot_count, 3, "Expected 3 text annotations with different icons");
    }

    #[test]
    fn test_pdf_with_all_annotation_types() {
        use crate::annotation_types::TextAnnotationIcon;

        let mut writer = PdfWriter::new();

        // Page 1 with link to page 2
        {
            let mut page = writer.add_letter_page();
            page.add_text("Comprehensive annotation test", 72.0, 750.0, "Helvetica", 14.0);

            // Link annotation
            page.link(Rect::new(72.0, 720.0, 100.0, 12.0), "https://example.com");

            // Text markup annotations
            page.highlight_rect(Rect::new(72.0, 700.0, 100.0, 12.0));
            page.underline_rect(Rect::new(72.0, 680.0, 100.0, 12.0));
            page.strikeout_rect(Rect::new(72.0, 660.0, 100.0, 12.0));
            page.squiggly_rect(Rect::new(72.0, 640.0, 100.0, 12.0));

            // Text annotations (sticky notes)
            page.sticky_note(Rect::new(200.0, 720.0, 24.0, 24.0), "A sticky note");
            page.comment(Rect::new(200.0, 680.0, 24.0, 24.0), "A comment");
            page.text_note_with_icon(
                Rect::new(200.0, 640.0, 24.0, 24.0),
                "Help text",
                TextAnnotationIcon::Help,
            );

            // Internal link
            page.internal_link(Rect::new(72.0, 600.0, 100.0, 12.0), 1);

            page.finish();
        }

        // Page 2 (target)
        {
            let mut page = writer.add_letter_page();
            page.add_text("Page 2", 72.0, 720.0, "Helvetica", 12.0);
            page.finish();
        }

        let bytes = writer.finish().unwrap();
        let content = String::from_utf8_lossy(&bytes);

        // Verify all annotation types are present
        assert!(content.contains("/Subtype /Link"));
        assert!(content.contains("/Subtype /Highlight"));
        assert!(content.contains("/Subtype /Underline"));
        assert!(content.contains("/Subtype /StrikeOut"));
        assert!(content.contains("/Subtype /Squiggly"));
        assert!(content.contains("/Subtype /Text"));

        // Should have 9 annotations on page 1:
        // 2 links + 4 text markup + 3 sticky notes = 9
        let annot_count = content.matches("/Type /Annot").count();
        assert_eq!(annot_count, 9, "Expected 9 annotations total");
    }

    #[test]
    fn test_pdf_with_textbox() {
        let mut writer = PdfWriter::new();
        {
            let mut page = writer.add_letter_page();
            page.add_text("Document with text box", 72.0, 750.0, "Helvetica", 14.0);
            page.textbox(Rect::new(72.0, 650.0, 200.0, 80.0), "This is a text box annotation");
            page.finish();
        }

        let bytes = writer.finish().unwrap();
        let content = String::from_utf8_lossy(&bytes);

        assert!(content.contains("/Type /Annot"));
        assert!(content.contains("/Subtype /FreeText"));
        assert!(content.contains("/DA")); // Default Appearance
        assert!(content.contains("/Annots"));
    }

    #[test]
    fn test_pdf_with_styled_textbox() {
        let mut writer = PdfWriter::new();
        {
            let mut page = writer.add_letter_page();
            page.textbox_styled(
                Rect::new(72.0, 600.0, 250.0, 60.0),
                "Styled text content",
                "Courier",
                14.0,
            );
            page.finish();
        }

        let bytes = writer.finish().unwrap();
        let content = String::from_utf8_lossy(&bytes);

        assert!(content.contains("/Subtype /FreeText"));
        assert!(content.contains("/Cour")); // Courier font
        assert!(content.contains("14")); // Font size
    }

    #[test]
    fn test_pdf_with_centered_textbox() {
        let mut writer = PdfWriter::new();
        {
            let mut page = writer.add_letter_page();
            page.textbox_centered(Rect::new(100.0, 500.0, 200.0, 40.0), "Centered text");
            page.finish();
        }

        let bytes = writer.finish().unwrap();
        let content = String::from_utf8_lossy(&bytes);

        assert!(content.contains("/Subtype /FreeText"));
        assert!(content.contains("/Q 1")); // Center alignment
    }

    #[test]
    fn test_pdf_with_callout() {
        let mut writer = PdfWriter::new();
        {
            let mut page = writer.add_letter_page();
            // Callout with leader line from (50, 550) to (72, 600)
            page.callout(
                Rect::new(72.0, 600.0, 150.0, 50.0),
                "Callout annotation",
                vec![50.0, 550.0, 72.0, 600.0],
            );
            page.finish();
        }

        let bytes = writer.finish().unwrap();
        let content = String::from_utf8_lossy(&bytes);

        assert!(content.contains("/Subtype /FreeText"));
        assert!(content.contains("/IT /FreeTextCallout")); // Intent
        assert!(content.contains("/CL")); // Callout line
    }

    #[test]
    fn test_pdf_with_typewriter() {
        let mut writer = PdfWriter::new();
        {
            let mut page = writer.add_letter_page();
            page.typewriter(Rect::new(72.0, 500.0, 300.0, 20.0), "Typewriter text");
            page.finish();
        }

        let bytes = writer.finish().unwrap();
        let content = String::from_utf8_lossy(&bytes);

        assert!(content.contains("/Subtype /FreeText"));
        assert!(content.contains("/IT /FreeTextTypeWriter")); // Intent
    }

    #[test]
    fn test_pdf_with_multiple_freetext_types() {
        let mut writer = PdfWriter::new();
        {
            let mut page = writer.add_letter_page();
            page.textbox(Rect::new(72.0, 700.0, 150.0, 40.0), "Basic text box");
            page.textbox_centered(Rect::new(72.0, 640.0, 150.0, 40.0), "Centered box");
            page.typewriter(Rect::new(72.0, 580.0, 200.0, 20.0), "Typewriter");
            page.callout(
                Rect::new(300.0, 700.0, 150.0, 40.0),
                "Callout",
                vec![250.0, 680.0, 300.0, 720.0],
            );
            page.finish();
        }

        let bytes = writer.finish().unwrap();
        let content = String::from_utf8_lossy(&bytes);

        // Should have 4 FreeText annotations
        let freetext_count = content.matches("/Subtype /FreeText").count();
        assert_eq!(freetext_count, 4, "Expected 4 FreeText annotations");
    }

    #[test]
    fn test_pdf_with_line_annotation() {
        let mut writer = PdfWriter::new();
        {
            let mut page = writer.add_letter_page();
            page.line((100.0, 100.0), (300.0, 100.0));
            page.finish();
        }

        let bytes = writer.finish().unwrap();
        let content = String::from_utf8_lossy(&bytes);

        assert!(content.contains("/Subtype /Line"));
        assert!(content.contains("/L ")); // Line coordinates
    }

    #[test]
    fn test_pdf_with_arrow_annotation() {
        let mut writer = PdfWriter::new();
        {
            let mut page = writer.add_letter_page();
            page.arrow((100.0, 200.0), (300.0, 200.0));
            page.finish();
        }

        let bytes = writer.finish().unwrap();
        let content = String::from_utf8_lossy(&bytes);

        assert!(content.contains("/Subtype /Line"));
        assert!(content.contains("/LE")); // Line endings
        assert!(content.contains("/OpenArrow"));
    }

    #[test]
    fn test_pdf_with_rectangle_annotation() {
        let mut writer = PdfWriter::new();
        {
            let mut page = writer.add_letter_page();
            page.rectangle(Rect::new(100.0, 400.0, 150.0, 100.0));
            page.finish();
        }

        let bytes = writer.finish().unwrap();
        let content = String::from_utf8_lossy(&bytes);

        assert!(content.contains("/Subtype /Square"));
    }

    #[test]
    fn test_pdf_with_circle_annotation() {
        let mut writer = PdfWriter::new();
        {
            let mut page = writer.add_letter_page();
            page.circle(Rect::new(300.0, 400.0, 100.0, 100.0));
            page.finish();
        }

        let bytes = writer.finish().unwrap();
        let content = String::from_utf8_lossy(&bytes);

        assert!(content.contains("/Subtype /Circle"));
    }

    #[test]
    fn test_pdf_with_filled_shapes() {
        let mut writer = PdfWriter::new();
        {
            let mut page = writer.add_letter_page();
            page.rectangle_filled(
                Rect::new(100.0, 300.0, 100.0, 80.0),
                (0.0, 0.0, 1.0), // Blue stroke
                (0.8, 0.8, 1.0), // Light blue fill
            );
            page.circle_filled(
                Rect::new(250.0, 300.0, 80.0, 80.0),
                (1.0, 0.0, 0.0), // Red stroke
                (1.0, 0.8, 0.8), // Light red fill
            );
            page.finish();
        }

        let bytes = writer.finish().unwrap();
        let content = String::from_utf8_lossy(&bytes);

        assert!(content.contains("/Subtype /Square"));
        assert!(content.contains("/Subtype /Circle"));
        assert!(content.contains("/IC")); // Interior color
    }

    #[test]
    fn test_pdf_with_polygon() {
        let mut writer = PdfWriter::new();
        {
            let mut page = writer.add_letter_page();
            // Triangle
            page.polygon(vec![(100.0, 100.0), (150.0, 200.0), (50.0, 200.0)]);
            page.finish();
        }

        let bytes = writer.finish().unwrap();
        let content = String::from_utf8_lossy(&bytes);

        assert!(content.contains("/Subtype /Polygon"));
        assert!(content.contains("/Vertices"));
    }

    #[test]
    fn test_pdf_with_polyline() {
        let mut writer = PdfWriter::new();
        {
            let mut page = writer.add_letter_page();
            page.polyline(vec![
                (100.0, 500.0),
                (200.0, 550.0),
                (300.0, 500.0),
                (400.0, 550.0),
            ]);
            page.finish();
        }

        let bytes = writer.finish().unwrap();
        let content = String::from_utf8_lossy(&bytes);

        assert!(content.contains("/Subtype /PolyLine"));
        assert!(content.contains("/Vertices"));
    }

    #[test]
    fn test_pdf_with_all_shape_types() {
        let mut writer = PdfWriter::new();
        {
            let mut page = writer.add_letter_page();
            // Line
            page.line((72.0, 750.0), (200.0, 750.0));
            // Arrow
            page.arrow((72.0, 700.0), (200.0, 700.0));
            // Rectangle
            page.rectangle(Rect::new(72.0, 600.0, 100.0, 50.0));
            // Circle
            page.circle(Rect::new(200.0, 600.0, 50.0, 50.0));
            // Polygon
            page.polygon(vec![(300.0, 600.0), (350.0, 650.0), (250.0, 650.0)]);
            // Polyline
            page.polyline(vec![(72.0, 500.0), (150.0, 550.0), (250.0, 500.0)]);
            page.finish();
        }

        let bytes = writer.finish().unwrap();
        let content = String::from_utf8_lossy(&bytes);

        // Verify all shape types
        assert!(content.contains("/Subtype /Line"));
        assert!(content.contains("/Subtype /Square"));
        assert!(content.contains("/Subtype /Circle"));
        assert!(content.contains("/Subtype /Polygon"));
        assert!(content.contains("/Subtype /PolyLine"));

        // Should have 6 shape annotations
        let annot_count = content.matches("/Type /Annot").count();
        assert_eq!(annot_count, 6, "Expected 6 shape annotations");
    }

    #[test]
    fn test_pdf_with_ink_annotation() {
        let mut writer = PdfWriter::new();
        {
            let mut page = writer.add_letter_page();
            page.ink(vec![(100.0, 100.0), (150.0, 120.0), (200.0, 100.0)]);
            page.finish();
        }

        let bytes = writer.finish().unwrap();
        let content = String::from_utf8_lossy(&bytes);

        assert!(content.contains("/Type /Annot"));
        assert!(content.contains("/Subtype /Ink"));
        assert!(content.contains("/InkList"));
    }

    #[test]
    fn test_pdf_with_freehand_multiple_strokes() {
        let mut writer = PdfWriter::new();
        {
            let mut page = writer.add_letter_page();
            page.freehand(vec![
                vec![(100.0, 100.0), (150.0, 120.0), (200.0, 100.0)],
                vec![(100.0, 200.0), (200.0, 200.0)],
                vec![(150.0, 150.0), (150.0, 250.0)],
            ]);
            page.finish();
        }

        let bytes = writer.finish().unwrap();
        let content = String::from_utf8_lossy(&bytes);

        assert!(content.contains("/Subtype /Ink"));
        assert!(content.contains("/InkList"));
        // Should have 1 ink annotation
        let ink_count = content.matches("/Subtype /Ink").count();
        assert_eq!(ink_count, 1, "Expected 1 Ink annotation");
    }

    #[test]
    fn test_pdf_with_styled_ink() {
        let mut writer = PdfWriter::new();
        {
            let mut page = writer.add_letter_page();
            page.ink_styled(
                vec![(100.0, 300.0), (200.0, 350.0), (300.0, 300.0)],
                (1.0, 0.0, 0.0), // Red
                3.0,             // 3pt line width
            );
            page.finish();
        }

        let bytes = writer.finish().unwrap();
        let content = String::from_utf8_lossy(&bytes);

        assert!(content.contains("/Subtype /Ink"));
        assert!(content.contains("/C")); // Color
        assert!(content.contains("/BS")); // Border style
    }

    #[test]
    fn test_pdf_with_multiple_ink_annotations() {
        let mut writer = PdfWriter::new();
        {
            let mut page = writer.add_letter_page();
            // Add multiple separate ink annotations
            page.ink(vec![(100.0, 100.0), (150.0, 120.0)]);
            page.ink(vec![(200.0, 100.0), (250.0, 120.0)]);
            page.ink_styled(
                vec![(300.0, 100.0), (350.0, 120.0)],
                (0.0, 0.0, 1.0), // Blue
                2.0,
            );
            page.finish();
        }

        let bytes = writer.finish().unwrap();
        let content = String::from_utf8_lossy(&bytes);

        // Should have 3 ink annotations
        let ink_count = content.matches("/Subtype /Ink").count();
        assert_eq!(ink_count, 3, "Expected 3 Ink annotations");
    }

    #[test]
    fn test_pdf_with_ink_and_other_annotations() {
        let mut writer = PdfWriter::new();
        {
            let mut page = writer.add_letter_page();
            // Mix ink with other annotations
            page.ink(vec![(100.0, 100.0), (200.0, 150.0)]);
            page.highlight_rect(Rect::new(72.0, 700.0, 100.0, 12.0));
            page.sticky_note(Rect::new(300.0, 700.0, 24.0, 24.0), "Note");
            page.line((72.0, 600.0), (200.0, 600.0));
            page.finish();
        }

        let bytes = writer.finish().unwrap();
        let content = String::from_utf8_lossy(&bytes);

        assert!(content.contains("/Subtype /Ink"));
        assert!(content.contains("/Subtype /Highlight"));
        assert!(content.contains("/Subtype /Text"));
        assert!(content.contains("/Subtype /Line"));

        // Should have 4 annotations
        let annot_count = content.matches("/Type /Annot").count();
        assert_eq!(annot_count, 4, "Expected 4 mixed annotations");
    }

    #[test]
    fn test_pdf_with_approved_stamp() {
        let mut writer = PdfWriter::new();
        {
            let mut page = writer.add_letter_page();
            page.stamp_approved(Rect::new(400.0, 700.0, 150.0, 50.0));
            page.finish();
        }

        let bytes = writer.finish().unwrap();
        let content = String::from_utf8_lossy(&bytes);

        assert!(content.contains("/Type /Annot"));
        assert!(content.contains("/Subtype /Stamp"));
        assert!(content.contains("/Name /Approved"));
    }

    #[test]
    fn test_pdf_with_draft_stamp() {
        let mut writer = PdfWriter::new();
        {
            let mut page = writer.add_letter_page();
            page.stamp_draft(Rect::new(400.0, 650.0, 120.0, 40.0));
            page.finish();
        }

        let bytes = writer.finish().unwrap();
        let content = String::from_utf8_lossy(&bytes);

        assert!(content.contains("/Subtype /Stamp"));
        assert!(content.contains("/Name /Draft"));
    }

    #[test]
    fn test_pdf_with_confidential_stamp() {
        let mut writer = PdfWriter::new();
        {
            let mut page = writer.add_letter_page();
            page.stamp_confidential(Rect::new(400.0, 600.0, 150.0, 50.0));
            page.finish();
        }

        let bytes = writer.finish().unwrap();
        let content = String::from_utf8_lossy(&bytes);

        assert!(content.contains("/Subtype /Stamp"));
        assert!(content.contains("/Name /Confidential"));
    }

    #[test]
    fn test_pdf_with_custom_stamp() {
        let mut writer = PdfWriter::new();
        {
            let mut page = writer.add_letter_page();
            page.stamp_custom(Rect::new(400.0, 550.0, 150.0, 50.0), "ReviewPending");
            page.finish();
        }

        let bytes = writer.finish().unwrap();
        let content = String::from_utf8_lossy(&bytes);

        assert!(content.contains("/Subtype /Stamp"));
        assert!(content.contains("/Name /ReviewPending"));
    }

    #[test]
    fn test_pdf_with_multiple_stamps() {
        let mut writer = PdfWriter::new();
        {
            let mut page = writer.add_letter_page();
            page.stamp_approved(Rect::new(400.0, 700.0, 100.0, 40.0));
            page.stamp_draft(Rect::new(400.0, 650.0, 100.0, 40.0));
            page.stamp_final(Rect::new(400.0, 600.0, 100.0, 40.0));
            page.stamp_for_comment(Rect::new(400.0, 550.0, 100.0, 40.0));
            page.finish();
        }

        let bytes = writer.finish().unwrap();
        let content = String::from_utf8_lossy(&bytes);

        // Should have 4 stamp annotations
        let stamp_count = content.matches("/Subtype /Stamp").count();
        assert_eq!(stamp_count, 4, "Expected 4 Stamp annotations");

        assert!(content.contains("/Name /Approved"));
        assert!(content.contains("/Name /Draft"));
        assert!(content.contains("/Name /Final"));
        assert!(content.contains("/Name /ForComment"));
    }

    #[test]
    fn test_pdf_with_stamp_and_other_annotations() {
        let mut writer = PdfWriter::new();
        {
            let mut page = writer.add_letter_page();
            page.stamp_approved(Rect::new(400.0, 700.0, 150.0, 50.0));
            page.highlight_rect(Rect::new(72.0, 700.0, 100.0, 12.0));
            page.sticky_note(Rect::new(200.0, 700.0, 24.0, 24.0), "Note");
            page.line((72.0, 600.0), (200.0, 600.0));
            page.finish();
        }

        let bytes = writer.finish().unwrap();
        let content = String::from_utf8_lossy(&bytes);

        assert!(content.contains("/Subtype /Stamp"));
        assert!(content.contains("/Subtype /Highlight"));
        assert!(content.contains("/Subtype /Text"));
        assert!(content.contains("/Subtype /Line"));

        // Should have 4 annotations
        let annot_count = content.matches("/Type /Annot").count();
        assert_eq!(annot_count, 4, "Expected 4 mixed annotations");
    }

    // ============ Special Annotations Tests ============

    #[test]
    fn test_pdf_with_popup_annotation() {
        let mut writer = PdfWriter::new();
        {
            let mut page = writer.add_letter_page();
            page.popup(Rect::new(200.0, 600.0, 200.0, 100.0), true);
            page.finish();
        }

        let bytes = writer.finish().unwrap();
        let content = String::from_utf8_lossy(&bytes);

        assert!(content.contains("/Type /Annot"));
        assert!(content.contains("/Subtype /Popup"));
        assert!(content.contains("/Rect"));
        assert!(content.contains("/Open true"));
    }

    #[test]
    fn test_pdf_with_caret_annotation() {
        let mut writer = PdfWriter::new();
        {
            let mut page = writer.add_letter_page();
            page.caret(Rect::new(100.0, 700.0, 20.0, 20.0));
            page.caret_paragraph(Rect::new(100.0, 650.0, 20.0, 20.0));
            page.caret_with_comment(
                Rect::new(100.0, 600.0, 20.0, 20.0),
                "Insert new paragraph here",
            );
            page.finish();
        }

        let bytes = writer.finish().unwrap();
        let content = String::from_utf8_lossy(&bytes);

        let caret_count = content.matches("/Subtype /Caret").count();
        assert_eq!(caret_count, 3, "Expected 3 Caret annotations");

        assert!(content.contains("/Sy /None"));
        assert!(content.contains("/Sy /P"));
        assert!(content.contains("Insert new paragraph here"));
    }

    #[test]
    fn test_pdf_with_file_attachment_annotation() {
        let mut writer = PdfWriter::new();
        {
            let mut page = writer.add_letter_page();
            page.file_attachment(Rect::new(50.0, 700.0, 24.0, 24.0), "document.pdf");
            page.file_attachment_paperclip(Rect::new(50.0, 650.0, 24.0, 24.0), "notes.txt");
            page.finish();
        }

        let bytes = writer.finish().unwrap();
        let content = String::from_utf8_lossy(&bytes);

        let attach_count = content.matches("/Subtype /FileAttachment").count();
        assert_eq!(attach_count, 2, "Expected 2 FileAttachment annotations");

        assert!(content.contains("/Name /PushPin"));
        assert!(content.contains("/Name /Paperclip"));
        assert!(content.contains("document.pdf"));
        assert!(content.contains("notes.txt"));
    }

    #[test]
    fn test_pdf_with_redact_annotation() {
        let mut writer = PdfWriter::new();
        {
            let mut page = writer.add_letter_page();
            page.redact(Rect::new(100.0, 700.0, 200.0, 20.0));
            page.redact_with_text(Rect::new(100.0, 650.0, 200.0, 20.0), "REDACTED");
            page.finish();
        }

        let bytes = writer.finish().unwrap();
        let content = String::from_utf8_lossy(&bytes);

        let redact_count = content.matches("/Subtype /Redact").count();
        assert_eq!(redact_count, 2, "Expected 2 Redact annotations");

        assert!(content.contains("REDACTED"));
    }

    #[test]
    fn test_pdf_with_mixed_special_annotations() {
        let mut writer = PdfWriter::new();
        {
            let mut page = writer.add_letter_page();
            page.popup(Rect::new(200.0, 700.0, 150.0, 80.0), false);
            page.caret(Rect::new(100.0, 650.0, 20.0, 20.0));
            page.file_attachment(Rect::new(50.0, 600.0, 24.0, 24.0), "report.pdf");
            page.redact(Rect::new(100.0, 550.0, 200.0, 20.0));
            page.finish();
        }

        let bytes = writer.finish().unwrap();
        let content = String::from_utf8_lossy(&bytes);

        assert!(content.contains("/Subtype /Popup"));
        assert!(content.contains("/Subtype /Caret"));
        assert!(content.contains("/Subtype /FileAttachment"));
        assert!(content.contains("/Subtype /Redact"));

        let annot_count = content.matches("/Type /Annot").count();
        assert_eq!(annot_count, 4, "Expected 4 special annotations");
    }

    #[test]
    fn test_pdf_with_complete_annotation_coverage() {
        let mut writer = PdfWriter::new();
        {
            let mut page = writer.add_letter_page();
            // Link
            page.link(Rect::new(72.0, 750.0, 100.0, 20.0), "https://example.com");
            // Text markup
            page.highlight_rect(Rect::new(72.0, 720.0, 100.0, 12.0));
            page.underline_rect(Rect::new(72.0, 700.0, 100.0, 12.0));
            // Sticky note
            page.sticky_note(Rect::new(200.0, 720.0, 24.0, 24.0), "Note");
            // FreeText
            page.textbox(Rect::new(72.0, 660.0, 150.0, 30.0), "Comment here");
            // Shapes
            page.line((72.0, 620.0), (200.0, 620.0));
            page.rectangle(Rect::new(72.0, 570.0, 50.0, 50.0));
            page.circle(Rect::new(140.0, 570.0, 50.0, 50.0));
            // Ink
            page.ink(vec![(72.0, 520.0), (100.0, 540.0), (130.0, 520.0)]);
            // Stamp
            page.stamp_approved(Rect::new(400.0, 700.0, 100.0, 40.0));
            // Special
            page.popup(Rect::new(400.0, 600.0, 150.0, 80.0), false);
            page.caret(Rect::new(400.0, 550.0, 20.0, 20.0));
            page.file_attachment(Rect::new(400.0, 500.0, 24.0, 24.0), "data.xlsx");
            page.redact(Rect::new(400.0, 450.0, 150.0, 20.0));
            page.finish();
        }

        let bytes = writer.finish().unwrap();
        let content = String::from_utf8_lossy(&bytes);

        // Verify all annotation types are present
        assert!(content.contains("/Subtype /Link"));
        assert!(content.contains("/Subtype /Highlight"));
        assert!(content.contains("/Subtype /Underline"));
        assert!(content.contains("/Subtype /Text"));
        assert!(content.contains("/Subtype /FreeText"));
        assert!(content.contains("/Subtype /Line"));
        assert!(content.contains("/Subtype /Square"));
        assert!(content.contains("/Subtype /Circle"));
        assert!(content.contains("/Subtype /Ink"));
        assert!(content.contains("/Subtype /Stamp"));
        assert!(content.contains("/Subtype /Popup"));
        assert!(content.contains("/Subtype /Caret"));
        assert!(content.contains("/Subtype /FileAttachment"));
        assert!(content.contains("/Subtype /Redact"));

        let annot_count = content.matches("/Type /Annot").count();
        assert_eq!(annot_count, 14, "Expected 14 different annotation types");
    }

    // ── image rendering regression tests ───────────────────────

    fn make_png_bytes(width: u32, height: u32, pixels_rgb: &[u8]) -> Vec<u8> {
        use image::RgbImage;
        let img = RgbImage::from_raw(width, height, pixels_rgb.to_vec())
            .expect("pixel buffer size mismatch");
        let mut buf = Vec::new();
        img.write_to(&mut std::io::Cursor::new(&mut buf), image::ImageFormat::Png)
            .expect("encode PNG");
        buf
    }

    fn make_jpeg_bytes(width: u32, height: u32, pixels_rgb: &[u8]) -> Vec<u8> {
        use image::RgbImage;
        let img = RgbImage::from_raw(width, height, pixels_rgb.to_vec())
            .expect("pixel buffer size mismatch");
        let mut buf = Vec::new();
        img.write_to(&mut std::io::Cursor::new(&mut buf), image::ImageFormat::Jpeg)
            .expect("encode JPEG");
        buf
    }

    /// `ImageContent::new()` with raw PNG file bytes must produce an XObject
    /// whose Width/Height come from the PNG header, not from the caller-
    /// supplied width/height parameters (bug 2).
    #[test]
    fn test_image_content_raw_png_bytes_decoded_correctly() {
        use crate::elements::{ImageContent, ImageFormat};
        use crate::geometry::Rect;

        let png = make_png_bytes(4, 3, &[128u8; 4 * 3 * 3]); // 4×3 solid grey
        let content = ImageContent::new(
            Rect::new(0.0, 0.0, 100.0, 100.0),
            ImageFormat::Png,
            png,
            99, // wrong width — should be overridden by PNG header
            99, // wrong height — should be overridden by PNG header
        );

        let (image_data, _soft_mask) = image_content_to_xobject_stream(&content);
        assert_eq!(image_data.width, 4, "width must come from PNG header (4), not user arg (99)");
        assert_eq!(image_data.height, 3, "height must come from PNG header (3), not user arg (99)");

        // XObject dict must have FlateDecode + Predictor=15 (not raw PNG bytes).
        use crate::object::Object;
        let dict = image_data.build_xobject_dict();
        assert_eq!(dict["Filter"], Object::Name("FlateDecode".to_string()));
        let parms = match dict.get("DecodeParms") {
            Some(Object::Dictionary(d)) => d,
            _ => panic!("DecodeParms missing"),
        };
        assert_eq!(parms["Predictor"], Object::Integer(15));
    }

    /// `ImageContent::new()` with raw JPEG file bytes must produce an XObject
    /// whose Width/Height come from the JPEG header, not from the caller-
    /// supplied width/height (bug 3 — "zoomed in" JPEG).
    #[test]
    fn test_image_content_raw_jpeg_bytes_uses_real_dimensions() {
        use crate::elements::{ImageContent, ImageFormat};
        use crate::geometry::Rect;

        // Encode a 6×5 JPEG.
        let jpeg = make_jpeg_bytes(6, 5, &[200u8; 6 * 5 * 3]);
        let content = ImageContent::new(
            Rect::new(0.0, 0.0, 200.0, 380.0),
            ImageFormat::Jpeg,
            jpeg,
            200, // wrong — should be 6
            380, // wrong — should be 5
        );

        let (image_data, _soft_mask) = image_content_to_xobject_stream(&content);
        assert_eq!(image_data.width, 6, "width must come from JPEG header (6), not user arg (200)");
        assert_eq!(
            image_data.height, 5,
            "height must come from JPEG header (5), not user arg (380)"
        );

        // XObject dict must use DCTDecode.
        use crate::object::Object;
        let dict = image_data.build_xobject_dict();
        assert_eq!(dict["Filter"], Object::Name("DCTDecode".to_string()));
    }

    /// End-to-end: `image_from_bytes()` with a real PNG must produce a PDF
    /// that contains a properly-formed FlateDecode+Predictor=15 image stream
    /// (bug 1 — colour loss).
    #[test]
    fn test_image_from_bytes_png_produces_valid_flate_stream() {
        use crate::geometry::Rect;
        use crate::writer::document_builder::DocumentBuilder;

        let png = make_png_bytes(2, 2, &[255u8, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 0]);

        let mut builder = DocumentBuilder::new();
        let _ = builder
            .letter_page()
            .image_from_bytes(&png, Rect::new(0.0, 0.0, 100.0, 100.0))
            .expect("image_from_bytes failed")
            .done();

        let pdf_bytes = builder.build().expect("build failed");

        // The PDF must contain FlateDecode and Predictor 15 (for PNG images).
        let pdf_text = String::from_utf8_lossy(&pdf_bytes);
        assert!(pdf_text.contains("/FlateDecode"), "must use FlateDecode");
        assert!(pdf_text.contains("/Predictor 15"), "must declare Predictor 15");
        // Must NOT use DCTDecode for a PNG source.
        assert!(!pdf_text.contains("/DCTDecode"), "must not use DCTDecode for PNG");
    }

    /// A PNG and a JPEG placed on a page through either builder path —
    /// `image_from_bytes()` and an `ImageContent` element — come out as four
    /// images at their source size, each where its rectangle says. The
    /// element path once drew the PNG blank and stretched the JPEG; the
    /// images are generated here, so the test runs everywhere.
    #[test]
    fn test_png_and_jpeg_place_alike_through_either_builder_path() {
        use crate::elements::{ContentElement, ImageContent, ImageFormat};
        use crate::geometry::Rect;
        use crate::writer::document_builder::DocumentBuilder;

        let (w, h) = (40u32, 30u32);
        let picture =
            image::RgbImage::from_fn(w, h, |x, y| image::Rgb([(x * 6) as u8, (y * 8) as u8, 120]));
        let encode = |format: image::ImageFormat| -> Vec<u8> {
            let mut out = std::io::Cursor::new(Vec::new());
            image::DynamicImage::ImageRgb8(picture.clone())
                .write_to(&mut out, format)
                .expect("encode test image");
            out.into_inner()
        };
        let (png, jpg) = (encode(image::ImageFormat::Png), encode(image::ImageFormat::Jpeg));
        let rects = [
            Rect::new(50.0, 450.0, 280.0, 380.0),
            Rect::new(380.0, 450.0, 200.0, 380.0),
            Rect::new(50.0, 50.0, 280.0, 380.0),
            Rect::new(380.0, 50.0, 200.0, 380.0),
        ];

        let mut document_builder = DocumentBuilder::new();
        let page_builder = document_builder
            .a4_page()
            .image_from_bytes(&png, rects[0])
            .unwrap()
            .image_from_bytes(&jpg, rects[1])
            .unwrap()
            .element(ContentElement::Image(ImageContent::new(
                rects[2],
                ImageFormat::Png,
                png.clone(),
                w,
                h,
            )))
            .element(ContentElement::Image(ImageContent::new(
                rects[3],
                ImageFormat::Jpeg,
                jpg.clone(),
                w,
                h,
            )));
        let _ = page_builder.done();
        let pdf = document_builder.build().unwrap();

        let doc = crate::document::PdfDocument::from_bytes(pdf).unwrap();
        let images = doc.extract_images(0).unwrap();
        assert_eq!(images.len(), 4, "four images placed");
        for rect in &rects {
            let image = images
                .iter()
                .find(|i| {
                    i.bbox().is_some_and(|b| {
                        (b.x - rect.x).abs() < 1.0
                            && (b.y - rect.y).abs() < 1.0
                            && (b.width - rect.width).abs() < 1.0
                            && (b.height - rect.height).abs() < 1.0
                    })
                })
                .unwrap_or_else(|| {
                    panic!(
                        "no image at {rect:?}: {:?}",
                        images.iter().map(|i| i.bbox()).collect::<Vec<_>>()
                    )
                });
            assert_eq!((image.width(), image.height()), (w, h), "source size at {rect:?}");
        }
    }

    /// The distinct image XObjects the first page of `pdf` names, each with
    /// the soft mask it points at.
    fn first_page_images(pdf: Vec<u8>) -> Vec<(ObjectRef, Option<ObjectRef>)> {
        let doc = crate::document::PdfDocument::from_bytes(pdf).expect("parse");
        let page = doc.get_page(0).expect("page 0");
        let resources = doc
            .resolve_object(
                page.as_dict()
                    .expect("page dict")
                    .get("Resources")
                    .expect("Resources"),
            )
            .expect("resolve Resources");
        let xobjects = doc
            .resolve_object(
                resources
                    .as_dict()
                    .expect("Resources dict")
                    .get("XObject")
                    .expect("XObject"),
            )
            .expect("resolve XObject");
        let ids: std::collections::BTreeSet<(u32, u16)> = xobjects
            .as_dict()
            .expect("XObject dict")
            .values()
            .filter_map(|o| o.as_reference())
            .map(|r| (r.id, r.gen))
            .collect();
        ids.into_iter()
            .map(|(id, gen)| {
                let r = ObjectRef::new(id, gen);
                let image = doc.load_object(r).expect("image XObject");
                let mask = image
                    .as_dict()
                    .and_then(|d| d.get("SMask"))
                    .and_then(|o| o.as_reference());
                (r, mask)
            })
            .collect()
    }

    /// An 8 x 8 black RGBA PNG whose only content is its alpha channel.
    fn black_png_with_alpha(alpha: impl Fn(u32, u32) -> u8) -> Vec<u8> {
        let img = image::RgbaImage::from_fn(8, 8, |x, y| image::Rgba([0, 0, 0, alpha(x, y)]));
        let mut buf = Vec::new();
        img.write_to(&mut std::io::Cursor::new(&mut buf), image::ImageFormat::Png)
            .expect("encode PNG");
        buf
    }

    /// Two black icons whose shape lives only in the alpha channel have the
    /// same colour bytes; each must keep its own XObject and its own soft
    /// mask, or the second draws with the first one's shape.
    #[test]
    fn test_images_with_same_colour_and_different_alpha_keep_separate_masks() {
        use crate::geometry::Rect;
        use crate::writer::document_builder::DocumentBuilder;

        let left_half = black_png_with_alpha(|x, _| if x < 4 { 255 } else { 0 });
        let top_half = black_png_with_alpha(|_, y| if y < 4 { 255 } else { 0 });

        let mut builder = DocumentBuilder::new();
        let _ = builder
            .a4_page()
            .image_from_bytes(&left_half, Rect::new(50.0, 450.0, 100.0, 100.0))
            .expect("first icon")
            .image_from_bytes(&top_half, Rect::new(300.0, 450.0, 100.0, 100.0))
            .expect("second icon")
            .done();
        let images = first_page_images(builder.build().expect("build"));

        assert_eq!(images.len(), 2, "two different icons, two image XObjects: {images:?}");
        let masks: Vec<ObjectRef> = images
            .iter()
            .map(|(_, m)| m.expect("each icon has a soft mask"))
            .collect();
        assert_ne!(masks[0], masks[1], "each icon keeps its own soft mask");
    }

    /// The same pixel bytes read at another width and height are another
    /// image; they must not share one XObject.
    #[test]
    fn test_images_with_same_bytes_and_different_size_are_not_shared() {
        use crate::geometry::Rect;
        use crate::writer::document_builder::DocumentBuilder;
        use crate::writer::image_handler::{ColorSpace, ImageData};

        let pixels = vec![0u8; 12];
        let square = ImageData::new(2, 2, ColorSpace::DeviceRGB, pixels.clone());
        let strip = ImageData::new(4, 1, ColorSpace::DeviceRGB, pixels);

        let mut builder = DocumentBuilder::new();
        let _ = builder
            .a4_page()
            .image_with(square, Rect::new(50.0, 450.0, 100.0, 100.0))
            .image_with(strip, Rect::new(300.0, 450.0, 100.0, 25.0))
            .done();
        let images = first_page_images(builder.build().expect("build"));

        assert_eq!(images.len(), 2, "a 2 x 2 and a 4 x 1 image are two XObjects: {images:?}");
    }

    /// The same image placed twice is still written once.
    #[test]
    fn test_identical_images_with_alpha_still_share_one_xobject() {
        use crate::geometry::Rect;
        use crate::writer::document_builder::DocumentBuilder;

        let icon = black_png_with_alpha(|x, y| if x == y { 255 } else { 0 });
        let mut builder = DocumentBuilder::new();
        let _ = builder
            .a4_page()
            .image_from_bytes(&icon, Rect::new(50.0, 450.0, 100.0, 100.0))
            .expect("first placement")
            .image_from_bytes(&icon, Rect::new(300.0, 450.0, 100.0, 100.0))
            .expect("second placement")
            .done();
        let images = first_page_images(builder.build().expect("build"));

        assert_eq!(images.len(), 1, "one image placed twice is one XObject: {images:?}");
        assert!(images[0].1.is_some(), "the shared image keeps its soft mask");
    }

    /// The dedup key separates a missing soft mask from an empty one and
    /// reads the dictionary in key order, not insertion order.
    #[test]
    fn test_image_dedup_key_separates_mask_presence_and_ignores_key_order() {
        let mut a: HashMap<String, Object> = HashMap::new();
        a.insert("Width".to_string(), Object::Integer(2));
        a.insert("Height".to_string(), Object::Integer(3));
        let mut b: HashMap<String, Object> = HashMap::new();
        b.insert("Height".to_string(), Object::Integer(3));
        b.insert("Width".to_string(), Object::Integer(2));
        let empty: HashMap<String, Object> = HashMap::new();

        assert_eq!(image_dedup_key(&a, b"px", None), image_dedup_key(&b, b"px", None));
        assert_ne!(
            image_dedup_key(&a, b"px", None),
            image_dedup_key(&a, b"px", Some((&empty, b"")))
        );
        // Length prefixes keep the data/mask boundary from sliding.
        assert_ne!(
            image_dedup_key(&a, b"pxm", Some((&empty, b""))),
            image_dedup_key(&a, b"px", Some((&empty, b"m")))
        );
    }

    /// Visual verification PDF for an earlier report.
    ///
    /// Run with:
    ///   cargo test -p pdf_oxide --lib -- write_issue_425_visual_verification --nocapture --ignored
    ///
    /// Opens `output/issue_425_images.pdf` — check all 4 images display correctly.
    #[test]
    #[ignore]
    fn write_issue_425_visual_verification() {
        use crate::elements::{ImageContent, ImageFormat as EImageFormat};
        use crate::geometry::Rect;
        use crate::writer::document_builder::DocumentBuilder;

        std::fs::create_dir_all("output").unwrap();

        // Build vivid test images so it's immediately obvious if colours are wrong.
        // 100×100 solid red PNG
        let red_png = make_png_bytes(100, 100, &[255u8, 0, 0].repeat(100 * 100));
        // 100×100 solid blue PNG
        let blue_png = make_png_bytes(100, 100, &[0u8, 0, 255].repeat(100 * 100));
        // 100×100 solid green JPEG
        let green_jpg = make_jpeg_bytes(100, 100, &[0u8, 180, 0].repeat(100 * 100));
        // 100×100 purple JPEG (for ImageContent path)
        let purple_jpg = make_jpeg_bytes(100, 100, &[160u8, 0, 160].repeat(100 * 100));

        let mut builder = DocumentBuilder::new();
        let page = builder.letter_page();

        // Row 1 labels & images via image_from_bytes() ----------------------
        //   Col 1: red PNG  (bug 1 — colour loss before fix)
        //   Col 2: green JPEG
        let page = page
            .font("Helvetica", 10.0)
            .at(50.0, 700.0)
            .text("image_from_bytes() — PNG (should be solid RED):")
            .at(50.0, 580.0)
            .text("image_from_bytes() — JPEG (should be solid GREEN):")
            .image_from_bytes(&red_png, Rect::new(50.0, 450.0, 200.0, 200.0))
            .unwrap()
            .image_from_bytes(&green_jpg, Rect::new(300.0, 450.0, 200.0, 200.0))
            .unwrap();

        // Row 2 labels & images via ImageContent::new() ----------------------
        //   Col 1: blue PNG  (bug 2 — blank before fix)
        //   Col 2: purple JPEG (bug 3 — wrong dimensions / zoom before fix)
        let page = page
            .at(50.0, 420.0)
            .text("ImageContent::new() — PNG (should be solid BLUE):")
            .at(50.0, 300.0)
            .text("ImageContent::new() — JPEG (should be solid PURPLE):");

        let blue_content = ImageContent::new(
            Rect::new(50.0, 170.0, 200.0, 200.0),
            EImageFormat::Png,
            blue_png,
            100,
            100,
        );
        let purple_content = ImageContent::new(
            Rect::new(300.0, 170.0, 200.0, 200.0),
            EImageFormat::Jpeg,
            purple_jpg,
            999, // deliberately wrong pixel dims — fix must use real JPEG dims
            999,
        );

        use crate::elements::ContentElement;
        let _ = page
            .element(ContentElement::Image(blue_content))
            .element(ContentElement::Image(purple_content))
            .done();

        let pdf_bytes = builder.build().unwrap();
        let path = "output/issue_425_images.pdf";
        std::fs::write(path, &pdf_bytes).unwrap();
        println!("\n✓ Written: {}", std::fs::canonicalize(path).unwrap().display());
        println!("  Open in any PDF viewer and check:");
        println!("  Top-left  → solid RED   (image_from_bytes PNG)");
        println!("  Top-right → solid GREEN (image_from_bytes JPEG)");
        println!("  Bot-left  → solid BLUE  (ImageContent::new PNG)");
        println!("  Bot-right → solid PURPLE (ImageContent::new JPEG)");
    }
}
