//! A page's text spans held flat, for pages kept a long time.
//!
//! The running-artifact pass reads a long document's pages on worker threads
//! and keeps them until each is asked for. As [`TextSpan`]s, each run holds
//! three or four small allocations of its own, made on a thread that has
//! moved on: that overhead, and the heaps it scatters over, were most of such
//! a document's peak memory. Here a page holds one list of each kind, and every
//! value comes back with the bits it went in with.

use super::text_block::{Color, FontCaps, FontWeight, TextSpan};
use crate::fonts::MappingProvenance;
use crate::geometry::Rect;
use crate::model::ArtifactType;
use crate::model::McidScope;

/// A run's own fields that own no heap memory, which of the page's styles it
/// has, and how much of the page's shared lists it takes.
struct Run {
    text_bytes: u32,
    style: u32,
    widths: u32,
    x_offsets: u32,
    /// How many drawn parts follow the run's offsets, five floats each.
    drawn: u32,
    bbox: Rect,
    mcid: Option<u32>,
    mcid_scope: Option<McidScope>,
    sequence: usize,
    bdc_seq: u32,
    split_boundary_before: bool,
    offset_semantic: bool,
    char_spacing: f32,
    word_spacing: f32,
}

/// What the runs of a page set in one way have in common. A page sets a few
/// styles over many runs; the spacing a justified line stretches stays with
/// each run.
#[derive(Clone)]
struct Style {
    font: u32,
    font_size: f32,
    font_weight: FontWeight,
    is_italic: bool,
    is_monospace: bool,
    color: Color,
    horizontal_scaling: f32,
    primary_detected: bool,
    artifact_type: Option<ArtifactType>,
    heading_level: Option<u8>,
    rotation_degrees: f32,
    bidi_settled: bool,
    wmode: u8,
    render_mode: u8,
    snap_shift: f32,
    text_rise: f32,
    rtl_draw_logical: bool,
    visual_order: bool,
    mirrored: bool,
    page_rotation_applied: i32,
    provenance: Option<MappingProvenance>,
    replacement_text: bool,
    caps: FontCaps,
    clipped: bool,
    font_key: u32,
}

impl Style {
    /// Whether the two give the same fields back, floats by their bits: `0.0`
    /// and `-0.0` are equal and not the same.
    fn same_as(&self, other: &Self) -> bool {
        let same = |a: f32, b: f32| a.to_bits() == b.to_bits();
        let colour = |a: &Color, b: &Color| same(a.r, b.r) && same(a.g, b.g) && same(a.b, b.b);
        // Every field by name: a new one does not compile until it is compared.
        let Self {
            font,
            font_size,
            font_weight,
            is_italic,
            is_monospace,
            color,
            horizontal_scaling,
            primary_detected,
            artifact_type,
            heading_level,
            rotation_degrees,
            bidi_settled,
            wmode,
            render_mode,
            text_rise,
            snap_shift,
            rtl_draw_logical,
            visual_order,
            mirrored,
            page_rotation_applied,
            provenance,
            replacement_text,
            caps,
            clipped,
            font_key,
        } = self;
        *font == other.font
            && same(*font_size, other.font_size)
            && *font_weight == other.font_weight
            && *is_italic == other.is_italic
            && *is_monospace == other.is_monospace
            && colour(color, &other.color)
            && same(*horizontal_scaling, other.horizontal_scaling)
            && *primary_detected == other.primary_detected
            && *artifact_type == other.artifact_type
            && *heading_level == other.heading_level
            && same(*rotation_degrees, other.rotation_degrees)
            && *bidi_settled == other.bidi_settled
            && *wmode == other.wmode
            && *render_mode == other.render_mode
            && same(*text_rise, other.text_rise)
            && same(*snap_shift, other.snap_shift)
            && *rtl_draw_logical == other.rtl_draw_logical
            && *visual_order == other.visual_order
            && *mirrored == other.mirrored
            && *page_rotation_applied == other.page_rotation_applied
            && *provenance == other.provenance
            && *replacement_text == other.replacement_text
            && *caps == other.caps
            && *clipped == other.clipped
            && *font_key == other.font_key
    }
}

/// How many of the latest styles a run is compared with. A page's runs mostly
/// repeat a recent style; one that misses takes an entry of its own, which
/// costs a little room and changes nothing.
const STYLES_COMPARED: usize = 8;

/// Most floats of a page held by index in [`Floats::of`].
const MOST_FLOATS_INDEXED: usize = 1 << 28;

/// Steps past a value's first slot allowed per float, over a whole page, in
/// [`Floats::of`]. A table at most half full takes about one.
const PROBES_PER_FLOAT: usize = 8;

/// A page's glyph widths and offsets. A page draws few distinct values, so
/// each is held once and each glyph holds its index, in the fewest bytes that
/// can count them.
enum Floats {
    Bytes { values: Box<[f32]>, at: Box<[u8]> },
    Shorts { values: Box<[f32]>, at: Box<[u16]> },
    Whole(Box<[f32]>),
}

impl Floats {
    fn of(floats: Vec<f32>) -> Self {
        // A page with this many widths is not one a table of its values is
        // for, and the table's arithmetic stays within its width.
        if floats.len() > MOST_FLOATS_INDEXED {
            return Self::Whole(floats.into_boxed_slice());
        }
        let slots = (floats.len() * 2).next_power_of_two().max(2);
        let shift = u32::BITS - slots.trailing_zeros();
        // Each slot holds a distinct value's index plus one, by the value's bits.
        let mut slot_of = vec![0u32; slots];
        let mut values: Vec<f32> = Vec::new();
        let mut at: Vec<u16> = Vec::with_capacity(floats.len());
        // The values come from the file, which can choose ones that all land
        // in one slot: past this many steps, the page keeps its floats whole.
        let mut steps_left = floats.len().saturating_mul(PROBES_PER_FLOAT);
        for &value in &floats {
            let bits = value.to_bits();
            let mut slot = (bits.wrapping_mul(0x9E37_79B1) >> shift) as usize;
            let index = loop {
                match slot_of[slot] {
                    0 => {
                        if values.len() > u16::MAX as usize {
                            return Self::Whole(floats.into_boxed_slice());
                        }
                        values.push(value);
                        slot_of[slot] = values.len() as u32;
                        break values.len() - 1;
                    },
                    known if values[known as usize - 1].to_bits() == bits => {
                        break known as usize - 1;
                    },
                    _ => {
                        if steps_left == 0 {
                            return Self::Whole(floats.into_boxed_slice());
                        }
                        steps_left -= 1;
                        slot = (slot + 1) & (slots - 1);
                    },
                }
            };
            at.push(index as u16);
        }
        if values.len() <= u8::MAX as usize + 1 {
            Self::Bytes {
                values: values.into_boxed_slice(),
                at: at.iter().map(|&i| i as u8).collect(),
            }
        } else {
            Self::Shorts {
                values: values.into_boxed_slice(),
                at: at.into_boxed_slice(),
            }
        }
    }

    /// The values from `from` up to `to`, each with the bits it went in with.
    fn slice(&self, from: usize, to: usize) -> Vec<f32> {
        match self {
            Self::Bytes { values, at } => {
                at[from..to].iter().map(|&i| values[i as usize]).collect()
            },
            Self::Shorts { values, at } => {
                at[from..to].iter().map(|&i| values[i as usize]).collect()
            },
            Self::Whole(values) => values[from..to].to_vec(),
        }
    }

    fn bytes(&self) -> usize {
        let value = std::mem::size_of::<f32>();
        match self {
            Self::Bytes { values, at } => values.len() * value + at.len(),
            Self::Shorts { values, at } => {
                values.len() * value + at.len() * std::mem::size_of::<u16>()
            },
            Self::Whole(values) => values.len() * value,
        }
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        match self {
            Self::Bytes { at, .. } => at.len(),
            Self::Shorts { at, .. } => at.len(),
            Self::Whole(values) => values.len(),
        }
    }
}

/// One page's spans: see the module's documentation.
pub(crate) struct CompactSpans {
    runs: Box<[Run]>,
    text: Box<str>,
    fonts: Box<[Box<str>]>,
    styles: Box<[Style]>,
    floats: Floats,
    /// The boxes past the pen of the few runs that have some, each with the
    /// number of its run, in order.
    past_pen: Box<[(u32, Rect)]>,
}

impl CompactSpans {
    /// `spans` held flat. `None` for a page whose text or widths are too long
    /// to index, which is then not kept.
    pub(crate) fn of(spans: Vec<TextSpan>) -> Option<Self> {
        let limit = u32::MAX as usize;
        let (mut text_len, mut floats_len) = (0usize, 0usize);
        for s in &spans {
            text_len += s.text.len();
            floats_len += s.char_widths.len() + s.char_x_offsets.len() + 5 * s.drawn_parts.len();
        }
        if text_len > limit || floats_len > limit || spans.len() > limit {
            return None;
        }
        let mut text = String::with_capacity(text_len);
        let mut floats = Vec::with_capacity(floats_len);
        let mut fonts: Vec<Box<str>> = Vec::new();
        let mut font_of = std::collections::HashMap::<Box<str>, u32>::new();
        let mut last_font: Option<u32> = None;
        let mut styles: Vec<Style> = Vec::new();
        let mut all_past_pen: Vec<(u32, Rect)> = Vec::new();
        // A list of its own: collected from `spans`, the runs would stay in the
        // buffer the worker thread allocated.
        let mut runs: Vec<Run> = Vec::with_capacity(spans.len());
        runs.extend(spans.into_iter().zip(0u32..).map(|(span, number)| {
            // Every field by name: a new one does not compile until it is
            // kept here.
            let TextSpan {
                text: run_text,
                bbox,
                font_name,
                font_size,
                font_weight,
                is_italic,
                is_monospace,
                color,
                mcid,
                mcid_scope,
                sequence,
                bdc_seq,
                split_boundary_before,
                offset_semantic,
                char_spacing,
                word_spacing,
                horizontal_scaling,
                primary_detected,
                artifact_type,
                char_widths,
                char_x_offsets,
                heading_level,
                rotation_degrees,
                bidi_settled,
                wmode,
                render_mode,
                text_rise,
                snap_shift,
                drawn_parts,
                past_pen,
                rtl_draw_logical,
                visual_order,
                mirrored,
                page_rotation_applied,
                provenance,
                replacement_text,
                caps,
                clipped,
                font_key,
            } = span;
            text.push_str(&run_text);
            all_past_pen.extend(past_pen.into_iter().map(|glyph| (number, glyph)));
            floats.extend_from_slice(&char_widths);
            floats.extend_from_slice(&char_x_offsets);
            for part in &drawn_parts {
                floats.extend_from_slice(&[
                    part.rect.x,
                    part.rect.y,
                    part.rect.width,
                    part.rect.height,
                    part.font_size,
                ]);
            }
            let font = match last_font {
                Some(last) if *fonts[last as usize] == *font_name => last,
                _ => match font_of.get(font_name.as_str()) {
                    Some(&known) => known,
                    None => {
                        let index = fonts.len() as u32;
                        let name = font_name.into_boxed_str();
                        fonts.push(name.clone());
                        font_of.insert(name, index);
                        index
                    },
                },
            };
            last_font = Some(font);
            let style = Style {
                font,
                font_size,
                font_weight,
                is_italic,
                is_monospace,
                color,
                horizontal_scaling,
                primary_detected,
                artifact_type,
                heading_level,
                rotation_degrees,
                bidi_settled,
                wmode,
                render_mode,
                text_rise,
                snap_shift,
                rtl_draw_logical,
                visual_order,
                mirrored,
                page_rotation_applied,
                provenance,
                replacement_text,
                caps,
                clipped,
                font_key,
            };
            let recent = styles.len().saturating_sub(STYLES_COMPARED);
            let style = match styles[recent..].iter().rposition(|s| s.same_as(&style)) {
                Some(found) => recent + found,
                None => {
                    styles.push(style);
                    styles.len() - 1
                },
            } as u32;
            Run {
                text_bytes: run_text.len() as u32,
                style,
                widths: char_widths.len() as u32,
                x_offsets: char_x_offsets.len() as u32,
                drawn: drawn_parts.len() as u32,
                bbox,
                mcid,
                mcid_scope,
                sequence,
                bdc_seq,
                split_boundary_before,
                offset_semantic,
                char_spacing,
                word_spacing,
            }
        }));
        Some(Self {
            runs: runs.into_boxed_slice(),
            text: text.into_boxed_str(),
            fonts: fonts.into_boxed_slice(),
            styles: styles.into_boxed_slice(),
            floats: Floats::of(floats),
            past_pen: all_past_pen.into_boxed_slice(),
        })
    }

    /// The spans again, each field as it went in.
    pub(crate) fn into_spans(self) -> Vec<TextSpan> {
        let (mut text_at, mut float_at) = (0usize, 0usize);
        let mut all_past_pen = self.past_pen.iter().peekable();
        Vec::from(self.runs)
            .into_iter()
            .zip(0u32..)
            .map(|(run, number)| {
                let Run {
                    text_bytes,
                    style,
                    widths,
                    x_offsets,
                    drawn,
                    bbox,
                    mcid,
                    mcid_scope,
                    sequence,
                    bdc_seq,
                    split_boundary_before,
                    offset_semantic,
                    char_spacing,
                    word_spacing,
                } = run;
                let Style {
                    font,
                    font_size,
                    font_weight,
                    is_italic,
                    is_monospace,
                    color,
                    horizontal_scaling,
                    primary_detected,
                    artifact_type,
                    heading_level,
                    rotation_degrees,
                    bidi_settled,
                    wmode,
                    render_mode,
                    text_rise,
                    snap_shift,
                    rtl_draw_logical,
                    visual_order,
                    mirrored,
                    page_rotation_applied,
                    provenance,
                    replacement_text,
                    caps,
                    clipped,
                    font_key,
                } = self.styles[style as usize].clone();
                let text_end = text_at + text_bytes as usize;
                let text = self.text[text_at..text_end].to_owned();
                text_at = text_end;
                let widths_end = float_at + widths as usize;
                let char_widths = self.floats.slice(float_at, widths_end);
                let offsets_end = widths_end + x_offsets as usize;
                let char_x_offsets = self.floats.slice(widths_end, offsets_end);
                let drawn_end = offsets_end + 5 * drawn as usize;
                let drawn_floats = self.floats.slice(offsets_end, drawn_end);
                let drawn_parts = drawn_floats
                    .as_chunks::<5>()
                    .0
                    .iter()
                    .map(|&[x, y, width, height, font_size]| crate::model::text::DrawnPart {
                        rect: Rect::new(x, y, width, height),
                        font_size,
                    })
                    .collect();
                float_at = drawn_end;
                let of_run = || all_past_pen.next_if(|(of, _)| *of == number);
                let past_pen = std::iter::from_fn(of_run)
                    .map(|(_, glyph)| *glyph)
                    .collect();
                TextSpan {
                    text,
                    bbox,
                    font_name: self.fonts[font as usize].to_string(),
                    font_size,
                    font_weight,
                    is_italic,
                    is_monospace,
                    color,
                    mcid,
                    mcid_scope,
                    sequence,
                    bdc_seq,
                    split_boundary_before,
                    offset_semantic,
                    char_spacing,
                    word_spacing,
                    horizontal_scaling,
                    primary_detected,
                    artifact_type,
                    char_widths,
                    char_x_offsets,
                    heading_level,
                    rotation_degrees,
                    bidi_settled,
                    wmode,
                    render_mode,
                    text_rise,
                    snap_shift,
                    drawn_parts,
                    past_pen,
                    rtl_draw_logical,
                    visual_order,
                    mirrored,
                    page_rotation_applied,
                    provenance,
                    replacement_text,
                    caps,
                    clipped,
                    font_key,
                }
            })
            .collect()
    }

    /// The heap this page holds.
    pub(crate) fn bytes(&self) -> usize {
        self.runs.len() * std::mem::size_of::<Run>()
            + self.text.len()
            + self.floats.bytes()
            + self.styles.len() * std::mem::size_of::<Style>()
            + std::mem::size_of_val(&*self.past_pen)
            + self
                .fonts
                .iter()
                .map(|f| f.len() + std::mem::size_of::<Box<str>>())
                .sum::<usize>()
    }

    /// How many runs the page holds.
    #[cfg(test)]
    pub(crate) fn runs(&self) -> usize {
        self.runs.len()
    }

    /// The heap this page's text and widths would take with no value shared.
    #[cfg(test)]
    pub(crate) fn data_bytes(&self) -> usize {
        self.text.len() + self.floats.len() * std::mem::size_of::<f32>()
    }
}

#[cfg(test)]
#[path = "_tests/compact_spans__tests.rs"]
mod tests;
