//! The fonts the converters from Markdown and from plain text draw in.

use crate::error::{Error, Result};
use crate::extractors::warnings::report_content_skipped;
use crate::fonts::bundled;
use crate::writer::{DocumentBuilder, EmbeddedFont};
use std::cell::RefCell;
use std::collections::BTreeSet;

const UNICODE: &str = "DejaVuSans";
const UNICODE_BOLD: &str = "DejaVuSans-Bold";

/// The fonts of one document.
pub(super) struct TextFonts {
    pub(super) regular: &'static str,
    pub(super) bold: &'static str,
    pub(super) italic: &'static str,
    pub(super) bold_italic: &'static str,
    pub(super) mono: &'static str,
    /// Where to look for a character the font of its style lacks.
    fallbacks: Vec<String>,
    missing: RefCell<BTreeSet<char>>,
}

impl TextFonts {
    /// Register with `builder` the fonts `text` needs, and those of the
    /// caller.
    ///
    /// Text within WinAnsiEncoding is drawn in the standard fonts (§9.6.2.2).
    /// Other text is drawn in the bundled DejaVu Sans, which has no italics.
    /// Code stays in Courier: a proportional font would break the alignment
    /// of its lines, and only the characters Courier lacks come from another
    /// font.
    pub(super) fn register(
        mut builder: DocumentBuilder,
        text: &str,
        extra: &[(String, Vec<u8>)],
    ) -> Result<(DocumentBuilder, Self)> {
        let needs_unicode = bundled::needs_unicode_font(text);
        let mut fallbacks = Vec::new();
        if needs_unicode {
            builder = embed(builder, UNICODE, bundled::DEJAVU_SANS)?;
            builder = embed(builder, UNICODE_BOLD, bundled::DEJAVU_SANS_BOLD)?;
            fallbacks.push(UNICODE.to_string());
        }
        for (name, data) in extra {
            builder = embed(builder, name, data)?;
            fallbacks.push(name.clone());
        }
        let [regular, bold, italic, bold_italic] = if needs_unicode {
            [UNICODE, UNICODE_BOLD, UNICODE, UNICODE_BOLD]
        } else {
            [
                "Helvetica",
                "Helvetica-Bold",
                "Helvetica-Oblique",
                "Helvetica-BoldOblique",
            ]
        };
        let fonts = Self {
            regular,
            bold,
            italic,
            bold_italic,
            mono: "Courier",
            fallbacks,
            missing: RefCell::default(),
        };
        Ok((builder, fonts))
    }

    /// `text` cut where the font changes: each piece with the font to draw it
    /// in, which is `font` wherever that has the characters.
    pub(super) fn split(
        &self,
        builder: &DocumentBuilder,
        font: &str,
        text: &str,
    ) -> Vec<(String, String)> {
        let mut pieces: Vec<(String, String)> = Vec::new();
        for ch in text.chars() {
            let font = self.font_with(builder, font, ch);
            match pieces.last_mut() {
                Some((last, piece)) if last == font => piece.push(ch),
                _ => pieces.push((font.to_string(), ch.to_string())),
            }
        }
        pieces
    }

    fn font_with<'a>(&'a self, builder: &DocumentBuilder, font: &'a str, ch: char) -> &'a str {
        if ch.is_whitespace() || ch.is_control() || builder.font_has(font, ch) {
            return font;
        }
        let fallback = self
            .fallbacks
            .iter()
            .find(|name| builder.font_has(name, ch));
        fallback.map_or_else(
            || {
                self.missing.borrow_mut().insert(ch);
                font
            },
            String::as_str,
        )
    }

    /// Report the characters that no font had.
    pub(super) fn report_missing(&self) {
        const NAMED: usize = 10;
        let missing = self.missing.borrow();
        if missing.is_empty() {
            return;
        }
        let mut names: Vec<String> = missing
            .iter()
            .take(NAMED)
            .map(|&ch| format!("U+{:04X}", u32::from(ch)))
            .collect();
        if missing.len() > NAMED {
            names.push(format!("and {} more", missing.len() - NAMED));
        }
        report_content_skipped(format!(
            "no font has the character(s) {}: they are not drawn",
            names.join(", ")
        ));
    }
}

fn embed(builder: DocumentBuilder, name: &str, data: &[u8]) -> Result<DocumentBuilder> {
    let font = EmbeddedFont::from_data(Some(name.to_string()), data.to_vec())
        .map_err(|reason| Error::Font(format!("the font `{name}` cannot be used: {reason}")))?;
    Ok(builder.register_embedded_font(name, font))
}
