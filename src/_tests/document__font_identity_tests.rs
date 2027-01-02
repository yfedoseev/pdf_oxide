use super::*;
use crate::work::{count, reset, Work};
use std::fmt::Write as _;

const FONTS: usize = 300;
const WIDTHS: usize = 2_000;

/// A page of `FONTS` composite fonts of one descendant, and text in the first and the last.
fn many_fonts_of_one_descendant() -> PdfDocument {
    let mut file = "%PDF-1.7\n1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n\
         2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n"
        .to_string();
    let names: String = (0..FONTS).fold(String::new(), |mut names, i| {
        let _ = write!(names, "/F{i} {} 0 R ", 10 + i);
        names
    });
    let content =
        format!("BT /F0 12 Tf 20 100 Td <0041> Tj /F{} 12 Tf 30 0 Td <0042> Tj ET", FONTS - 1);
    write!(
        file,
        "3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents 4 0 R \
         /Resources << /Font << {names}>> >> >>\nendobj\n\
         4 0 obj\n<< /Length {} >>\nstream\n{content}\nendstream\nendobj\n\
         5 0 obj\n<< /Type /Font /Subtype /CIDFontType2 /BaseFont /Plain /DW 500 \
         /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> \
         /W [0 [{}]] >>\nendobj\n\
         6 0 obj\n<< /Length 176 >>\nstream\n\
         /CIDInit /ProcSet findresource begin 12 dict begin begincmap\n\
         1 begincodespacerange <0000> <FFFF> endcodespacerange\n\
         1 beginbfrange <0041> <0042> <0041> endbfrange endcmap end end\nendstream\nendobj\n",
        content.len(),
        "600 ".repeat(WIDTHS)
    )
    .expect("written");
    for i in 0..FONTS {
        write!(
            file,
            "{} 0 obj\n<< /Type /Font /Subtype /Type0 /BaseFont /Plain /Encoding /Identity-H \
             /DescendantFonts [5 0 R] /ToUnicode 6 0 R >>\nendobj\n",
            10 + i
        )
        .expect("written");
    }
    file.push_str("trailer\n<< /Root 1 0 R >>\n%%EOF\n");
    PdfDocument::from_bytes(file.into_bytes()).expect("opened")
}

/// The widths of a descendant that many fonts share are read once, not once for each font.
#[test]
fn test_the_widths_that_fonts_share_are_read_once() {
    let doc = many_fonts_of_one_descendant();
    reset();
    assert_eq!(doc.extract_text(0).expect("read"), "A B");
    // The array of widths, the array it is in and the array of descendants of each font.
    assert!(
        count(Work::FontValues) <= 2 * (WIDTHS + 2 * FONTS),
        "{}",
        count(Work::FontValues)
    );
}

/// The digest of a font tells which of two like objects it refers to where it does so
/// twice, and does not tell the numbers of its objects.
#[test]
fn test_a_digest_tells_shared_objects_from_like_ones_and_no_numbers() {
    let doc = many_fonts_of_one_descendant();
    let like = Object::Array(vec![Object::Integer(7)]);
    for id in [900, 901, 902] {
        doc.object_cache
            .lock_or_recover()
            .insert(ObjectRef::new(id, 0), like.clone());
    }
    let font = |ids: [u32; 3]| {
        let references = ids.map(|id| Object::Reference(ObjectRef::new(id, 0)));
        let entries = [
            ("Subtype", Object::Name("Type0".into())),
            ("X", Object::Array(references.into())),
        ];
        Object::Dictionary(entries.map(|(key, value)| (key.to_string(), value)).into())
    };
    let digest = |ids| doc.font_graph_digest(&font(ids), false).expect("a digest");
    assert_eq!(digest([900, 901, 900]), digest([901, 902, 901]));
    assert_ne!(digest([900, 901, 900]), digest([900, 901, 901]));
    assert_ne!(digest([900, 901, 900]), digest([900, 901, 902]));
}

/// Past the limit of a document no more references are followed, and its fonts are read
/// without being told apart.
#[test]
fn test_the_references_that_fonts_follow_are_limited() {
    let doc = many_fonts_of_one_descendant();
    doc.font_graphs
        .followed
        .store(MAX_FONT_REFERENCES - 1, Ordering::Relaxed);
    let font = Object::Array(vec![Object::Reference(ObjectRef::new(5, 0))]);
    reset();
    assert!(doc.font_graph_digest(&font, false).is_none());
    assert!(count(Work::FontReferences) <= 3, "{}", count(Work::FontReferences));
    assert_eq!(doc.extract_text(0).expect("read"), "A B");
}
