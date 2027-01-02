//! Whether the widths of a font can be relied on to say where its text stands.
//!
//! Reading text goes on with a guess where a font's widths cannot be read. A redaction
//! must not: text laid out at guessed widths is not where it is drawn, so what stands in
//! a region would be left in the file as if it stood beside it.

use crate::document::PdfDocument;
use crate::fonts::FontInfo;
use crate::object::Object;
use std::collections::HashMap;

/// The most values of a `/W` that are looked at: more than reading it takes in.
const MAX_WIDTH_VALUES: usize = 1 << 18;

/// The most CIDs that the ranges of a `/W` may cover together: more than reading it
/// takes in.
const MAX_CIDS_OF_RANGES: i64 = 16 << 16;

/// Why the widths of `font`, read as `info`, are not all those that the file states; none
/// where they are (§9.2.4).
pub(crate) fn unmeasurable(
    font: &Object,
    info: &FontInfo,
    doc: &PdfDocument,
) -> Option<&'static str> {
    let Some(font) = font.as_dict() else {
        return Some("the font is not a dictionary");
    };
    let sound = if info.subtype == "Type0" {
        composite(font, doc)
    } else {
        simple(font, info, doc)
    };
    sound.err()
}

type Checked = Result<(), &'static str>;

fn number(value: &Object, doc: &PdfDocument) -> Option<f64> {
    let value = doc.resolve_shared(value).ok()?;
    let number = value
        .as_integer()
        .map(|i| i as f64)
        .or_else(|| value.as_real())?;
    number.is_finite().then_some(number)
}

fn integer(value: &Object, doc: &PdfDocument) -> Option<i64> {
    doc.resolve_shared(value).ok()?.as_integer()
}

/// Table 111: `/Widths` with the code that the first is for, or a font with widths of its
/// own (§9.6.2.2).
fn simple(font: &HashMap<String, Object>, info: &FontInfo, doc: &PdfDocument) -> Checked {
    let Some(widths) = font.get("Widths") else {
        return if info.has_built_in_widths() {
            Ok(())
        } else {
            Err("it states no widths")
        };
    };
    let widths = doc.resolve_shared(widths).ok();
    let widths = widths.as_ref().and_then(|widths| widths.as_array());
    // The codes of a simple font are single bytes.
    let are_read = |widths: &Vec<Object>| {
        let mut widths = widths.iter().take(256);
        widths.all(|width| number(width, doc).is_some())
    };
    if !widths.is_some_and(are_read) {
        return Err("its /Widths cannot be read");
    }
    let first = font.get("FirstChar").and_then(|code| integer(code, doc));
    if !first.is_some_and(|code| (0..256).contains(&code)) {
        return Err("its /FirstChar cannot be read");
    }
    match font.get("LastChar") {
        Some(last) if integer(last, doc).is_none() => Err("its /LastChar cannot be read"),
        _ => Ok(()),
    }
}

/// A composite font's codes are measured as the CIDs they are under `Identity-H`, by that
/// name: a CMap in the file may be called so and map them otherwise (§9.7.5.3). Its widths
/// are `/W` and `/DW` of its descendant (§9.7.4.3).
fn composite(font: &HashMap<String, Object>, doc: &PdfDocument) -> Checked {
    let encoding = font
        .get("Encoding")
        .and_then(|e| doc.resolve_shared(e).ok());
    if encoding.as_ref().and_then(|e| e.as_name()) != Some("Identity-H") {
        return Err("its encoding is not the predefined Identity-H");
    }
    let unread = "its descendant font cannot be read";
    let descendants = font.get("DescendantFonts").ok_or(unread)?;
    let descendants = doc.resolve_shared(descendants).map_err(|_| unread)?;
    let descendant = descendants.as_array().and_then(|all| all.first());
    let descendant = doc
        .resolve_shared(descendant.ok_or(unread)?)
        .map_err(|_| unread)?;
    let descendant = descendant.as_dict().ok_or(unread)?;
    if let Some(default) = descendant.get("DW") {
        number(default, doc).ok_or("its /DW cannot be read")?;
    }
    match descendant.get("W") {
        Some(widths) => cid_widths(widths, doc).ok_or("its /W cannot be read"),
        None => Ok(()),
    }
}

/// `c [w1 ... wn]` and `cfirst clast w`, over and over, as `/W` is to be. None for
/// anything else.
fn cid_widths(widths: &Object, doc: &PdfDocument) -> Option<()> {
    let widths = doc.resolve_shared(widths).ok()?;
    let mut entries = widths.as_array()?.iter();
    let left = crate::limits::Allowance::of(MAX_WIDTH_VALUES);
    let mut cids = 0i64;
    while let Some(first) = entries.next() {
        let first = integer(first, doc).filter(|cid| *cid >= 0)?;
        let next = doc.resolve_shared(entries.next()?).ok()?;
        if let Some(each) = next.as_array() {
            if !left.take(each.len() + 2) {
                return None;
            }
            for width in each {
                number(width, doc)?;
            }
        } else {
            let last = next.as_integer().filter(|last| *last >= first)?;
            number(entries.next()?, doc)?;
            cids += last.min(0xFFFF) - first.min(0xFFFF) + 1;
            if cids > MAX_CIDS_OF_RANGES || !left.take(3) {
                return None;
            }
        }
    }
    Some(())
}

#[cfg(test)]
#[path = "_tests/font_measures__tests.rs"]
mod tests;
