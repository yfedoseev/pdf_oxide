//! The headers and footers of a [`PageTemplate`].

use crate::elements::{
    ContentElement, FontSpec, PathContent, PathOperation, TextContent, TextStyle,
};
use crate::geometry::Rect;
use crate::model::{ArtifactType, Color, FontWeight, PaginationSubtype};
use crate::writer::document_builder::DocumentMetadata;
use crate::writer::font_manager::{FontWeight as RunningWeight, TextLayout};
use crate::writer::page_template::{
    Artifact, ArtifactAlignment, ArtifactStyle, PageTemplate, PlaceholderContext,
};
use crate::writer::pdf_writer::PageBuilder;

/// Between the text and its separator line.
const SEPARATOR_GAP: f32 = 4.0;

/// Draws the header and the footer of every page.
pub(super) struct RunningText {
    template: PageTemplate,
    layout: TextLayout,
    title: String,
    author: String,
    page_count: usize,
}

impl RunningText {
    pub(super) fn new(
        template: PageTemplate,
        metadata: &DocumentMetadata,
        page_count: usize,
    ) -> Self {
        Self {
            template,
            layout: TextLayout::new(),
            title: metadata.title.clone().unwrap_or_default(),
            author: metadata.author.clone().unwrap_or_default(),
            page_count,
        }
    }

    /// Draw what page `number`, counted from 1, has. `size` is its width and
    /// height.
    pub(super) fn draw(&self, page: &mut PageBuilder<'_>, number: usize, size: (f32, f32)) {
        let (width, height) = size;
        let context = PlaceholderContext::new(number, self.page_count)
            .with_title(&self.title)
            .with_author(&self.author);
        if let Some(header) = self.template.get_header(number) {
            let line = Line {
                part: PaginationSubtype::Header,
                y: height - header.offset,
                page_width: width,
            };
            self.draw_line(page, header, &line, &context);
        }
        if let Some(footer) = self.template.get_footer(number) {
            let line = Line {
                part: PaginationSubtype::Footer,
                y: footer.offset,
                page_width: width,
            };
            self.draw_line(page, footer, &line, &context);
        }
    }

    fn draw_line(
        &self,
        page: &mut PageBuilder<'_>,
        artifact: &Artifact,
        line: &Line,
        context: &PlaceholderContext,
    ) {
        if artifact.style.separator_line {
            page.add_element(&self.separator(&artifact.style, line));
        }
        for element in artifact.elements() {
            let text = element.resolve(context);
            let style = element.style.as_ref().unwrap_or(&artifact.style);
            let (font, size) = (&style.font_name, style.font_size);
            let (width, _) = self.layout.text_bounds(&text, font, size, line.page_width);
            let x = match element.alignment {
                ArtifactAlignment::Left => self.template.margin_left,
                ArtifactAlignment::Center => (line.page_width - width) / 2.0,
                ArtifactAlignment::Right => line.page_width - self.template.margin_right - width,
            };
            page.add_element(&ContentElement::Text(TextContent {
                artifact_type: Some(ArtifactType::Pagination(line.part.clone())),
                text,
                bbox: Rect::new(x, line.y, width, size),
                font: FontSpec {
                    name: font.clone(),
                    size,
                },
                style: text_style(style),
                reading_order: None,
                origin: None,
                rotation_degrees: None,
                matrix: None,
            }));
        }
    }

    /// The line between the text and the page's content, from margin to margin.
    fn separator(&self, style: &ArtifactStyle, line: &Line) -> ContentElement {
        let y = match line.part {
            PaginationSubtype::Footer => line.y + style.font_size + SEPARATOR_GAP,
            _ => line.y - SEPARATOR_GAP,
        };
        let start = self.template.margin_left;
        let end = line.page_width - self.template.margin_right;
        ContentElement::Path(PathContent {
            operations: vec![
                PathOperation::MoveTo(start, y),
                PathOperation::LineTo(end, y),
            ],
            bbox: Rect::new(start, y, end - start, style.separator_width),
            stroke_color: Some(color(style)),
            stroke_width: style.separator_width,
            artifact_type: Some(ArtifactType::Pagination(line.part.clone())),
            ..Default::default()
        })
    }
}

/// Where a header or a footer goes.
struct Line {
    part: PaginationSubtype,
    y: f32,
    page_width: f32,
}

fn color(style: &ArtifactStyle) -> Color {
    let (r, g, b) = style.color;
    Color { r, g, b }
}

fn text_style(style: &ArtifactStyle) -> TextStyle {
    TextStyle {
        color: color(style),
        weight: match style.font_weight {
            RunningWeight::Normal => FontWeight::Normal,
            RunningWeight::Bold => FontWeight::Bold,
        },
        ..Default::default()
    }
}
