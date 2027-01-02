//! What the annotations of one page show, each appearance read once.
//!
//! Any number of widgets may share one appearance stream, and any number may
//! have their value from one field (ISO 32000-1:2008 §12.5.5, §12.7.3.1): a
//! reader that decodes either for each of them does, for a few kilobytes of
//! file, as much work as their product.

use std::cell::{OnceCell, RefCell};
use std::collections::{BTreeMap, HashMap};
use std::mem::size_of_val;
use std::rc::Rc;

use super::PdfDocument;
use crate::limits::Allowance;
use crate::object::{Object, ObjectRef};

/// The most bytes of text the annotations of one page take from values and
/// appearances.
const MAX_SHOWN_BYTES: usize = if cfg!(test) {
    1024 * 1024
} else {
    64 * 1024 * 1024
};

/// How the text of an appearance is put together.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Reading {
    /// Its pieces in the order they are drawn.
    Pieces,
    /// The lines drawn inside its box.
    Lines,
    /// One character in each of this many cells across its box.
    Cells(u32),
}

/// The characters an appearance draws, and where across its box.
pub(super) struct CombText {
    /// The width of the box.
    pub(super) width: f32,
    /// Each character with the distance of its middle from the left of the box.
    pub(super) characters: Vec<(f32, char)>,
}

/// What was read of one appearance stream.
#[derive(Default)]
struct AppearanceText {
    pieces: OnceCell<Option<String>>,
    lines: OnceCell<Option<String>>,
    comb: OnceCell<Option<CombText>>,
}

/// The texts read for the annotations of one page.
pub(super) struct AnnotationTexts<'d> {
    document: &'d PdfDocument,
    appearances: RefCell<HashMap<ObjectRef, Rc<AppearanceText>>>,
    allowance: Allowance,
}

impl<'d> AnnotationTexts<'d> {
    pub(super) fn of(document: &'d PdfDocument) -> Self {
        Self {
            document,
            appearances: RefCell::default(),
            allowance: Allowance::of(MAX_SHOWN_BYTES),
        }
    }

    /// What the normal appearance of `annotation` draws.
    pub(super) fn appearance(
        &self,
        annotation: &HashMap<String, Object>,
        reading: Reading,
    ) -> Option<String> {
        let stream = self.document.normal_appearance_of(annotation)?;
        let read = Rc::clone(self.appearances.borrow_mut().entry(stream).or_default());
        let whole = match reading {
            Reading::Pieces => read
                .pieces
                .get_or_init(|| self.document.extract_text_from_appearance(stream)),
            Reading::Lines => read
                .lines
                .get_or_init(|| self.document.drawn_appearance_lines(stream)),
            Reading::Cells(cells) => {
                let comb = read
                    .comb
                    .get_or_init(|| self.document.comb_text_of_appearance(stream))
                    .as_ref()?;
                return self
                    .allowance
                    .take(size_of_val(&comb.characters[..]))
                    .then(|| comb.in_cells(cells))
                    .flatten();
            },
        };
        let whole = whole.as_ref()?;
        self.allowance.take(whole.len()).then(|| whole.clone())
    }

    /// The text string `bytes` (§7.9.2.2); empty once too much was shown.
    pub(super) fn text(&self, bytes: &[u8]) -> String {
        if self.allowance.take(bytes.len()) {
            PdfDocument::decode_pdf_text_string(bytes)
        } else {
            String::new()
        }
    }

    /// The value `object` states.
    pub(super) fn value(&self, object: Option<&Object>) -> Option<String> {
        match object? {
            Object::String(bytes) => Some(self.text(bytes)),
            Object::Name(name) => self.allowance.take(name.len()).then(|| name.clone()),
            number => PdfDocument::parse_string_value_static(Some(number)),
        }
    }

    /// The value the field of `widget` has from a field above it (§12.7.3.1).
    pub(super) fn inherited_value(&self, widget: &HashMap<String, Object>) -> Option<String> {
        self.document
            .inherited_from_parents(widget, |field| self.value(field.get("V")))
    }

    /// Whether something was left out.
    pub(super) fn is_cut(&self) -> bool {
        self.allowance.is_spent()
    }

    /// Says that something was left out of `page`, if it was.
    pub(super) fn report(&self, page: usize) {
        if !self.is_cut() {
            return;
        }
        use crate::extractors::warnings::{Warning, WarningCategory};
        self.document.push_structured_warning_once(Warning {
            category: WarningCategory::ContentSkipped,
            page: Some(page),
            message: format!(
                "the annotations of the page show more than {MAX_SHOWN_BYTES} bytes of values \
                 and appearances; the rest was left out"
            ),
            spec_section: Some("12.5.5"),
        });
    }
}

impl CombText {
    /// The text of a comb field of `cells` cells: consecutive filled cells are
    /// joined, and a run of empty ones between two of them is one space.
    fn in_cells(&self, cells: u32) -> Option<String> {
        let cell_width = self.width / cells as f32;
        if !cell_width.is_finite() || cell_width <= 0.0 {
            return None;
        }
        // The filled cells only: `/MaxLen` comes from the file and may be far
        // larger than what the appearance draws.
        let mut filled: BTreeMap<u64, String> = BTreeMap::new();
        for &(middle, character) in &self.characters {
            let index = (middle / cell_width).floor();
            let index = if index.is_finite() {
                (index.max(0.0) as u64).min(u64::from(cells) - 1)
            } else {
                0
            };
            filled.entry(index).or_default().push(character);
        }
        let mut text = String::new();
        let mut previous: Option<u64> = None;
        for (index, cell) in &filled {
            if previous.is_some_and(|p| index - p > 1) {
                text.push(' ');
            }
            text.push_str(cell);
            previous = Some(*index);
        }
        (!text.is_empty()).then_some(text)
    }
}

#[cfg(test)]
#[path = "../_tests/document__annotation_texts_tests.rs"]
mod tests;
