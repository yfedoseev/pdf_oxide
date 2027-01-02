//! What looking a character up in a font program's `cmap` costs.

use ttf_parser::{Face, FaceParsingError, Tag};

/// How many `cmap` entries one lookup may have to go through. A real font has
/// a few subtables, each searched by bisection; the one format searched entry
/// by entry (13, "many-to-one range mappings") serves last-resort fonts of
/// some hundred ranges. The map of a font to embed takes a lookup for each of
/// sixty thousand characters.
const MAX_ENTRIES_PER_LOOKUP: usize = 2048;

/// [`Face::parse`] for a font program out of a file: refused when looking one
/// character up in it costs more than any real font's does, since every
/// character of a page is looked up.
pub(crate) fn parse_face(data: &[u8], index: u32) -> Result<Face<'_>, FaceParsingError> {
    let face = Face::parse(data, index)?;
    let entries = face
        .raw_face()
        .table(Tag::from_bytes(b"cmap"))
        .map_or(0, entries_per_lookup);
    if entries > MAX_ENTRIES_PER_LOOKUP {
        log::warn!("font program refused: a lookup in its cmap goes through {entries} entries");
        return Err(FaceParsingError::MalformedFont);
    }
    Ok(face)
}

/// The entries of `cmap` a lookup that finds nothing goes through: each
/// encoding record, and each group of a format 13 subtable it names.
fn entries_per_lookup(cmap: &[u8]) -> usize {
    let records = cmap.get(4..).unwrap_or_default().as_chunks::<8>().0;
    let count = be_u32(cmap, 0).map_or(0, |version_and_count| version_and_count & 0xFFFF);
    let mut entries = 0usize;
    for record in records.iter().take(count as usize) {
        let groups = be_u32(record, 4)
            .and_then(|offset| cmap.get(usize::try_from(offset).ok()?..))
            .filter(|subtable| subtable.starts_with(&[0, 13]))
            .and_then(|subtable| be_u32(subtable, 12))
            .and_then(|groups| usize::try_from(groups).ok())
            .unwrap_or(0);
        entries = entries.saturating_add(1).saturating_add(groups);
    }
    entries
}

fn be_u32(data: &[u8], at: usize) -> Option<u32> {
    let bytes = data.get(at..at + 4)?;
    Some(u32::from_be_bytes(bytes.try_into().ok()?))
}

#[cfg(test)]
#[path = "_tests/cmap_cost__tests.rs"]
mod tests;
