//! A body line that ends on a wrap hyphen, then something set in another
//! size read next: a note set small in the left margin beside the next line,
//! or a figure's one-letter label on the line's own baseline far to its
//! right. Neither continues the word the line broke; joined across the wrap
//! they were read into it (`hand-` + a margin note `index` gave `handindex`,
//! `posi-` + a label `x` gave `posix`). A wrap with nothing between its
//! halves still closes, and a note in the margin is read after its line, so
//! the word the line above broke closes across it. A note's marker alone
//! under a broken word, then the note in small type, joins no word either.

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::PdfDocument;

const CONTENT: &[u8] = b"BT /F1 10 Tf 160 700 Td 12 TL \
(Notation of this kind is a compact way to describe strings, and it is) Tj T* \
(handy in many tools, and the box of them is kept close at hand-) Tj T* \
(ful of tools for the work on the bench beside the long window.) Tj T* \
(The patterns keep the same meaning in every tool that takes them.) Tj ET \
BT /F1 7 Tf 125 677.5 Td (index) Tj ET \
BT /F1 10 Tf 160 600 Td 12 TL \
(Many models rely on several stages of scaling and of the posi-) Tj T* \
(tion before the output is read off the last of the layers.) Tj T* \
(The method works the same way for wider models as for the narrow ones.) Tj ET \
BT /F1 8 Tf 525 603.5 Td (x) Tj ET \
BT /F1 10 Tf 160 500 Td 12 TL \
(A plain paragraph breaks a word at the end of its line in the mid-) Tj T* \
(dle of a sentence and carries on with the rest of the text below.) Tj ET \
BT /F1 10 Tf 160 400 Td (The last line of the page ends on a broken word, a sea-) Tj ET \
BT /F1 6 Tf 160 380 Td (1) Tj ET \
BT /F1 7 Tf 166 380 Td (a note set small under the text, on its own line.) Tj ET";

fn page() -> Vec<u8> {
    let mut buf = Vec::new();
    let mut off = vec![0usize; 6];
    buf.extend_from_slice(b"%PDF-1.4\n");
    obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
         /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>",
    );
    stream(&mut buf, &mut off, 4, CONTENT);
    obj(
        &mut buf,
        &mut off,
        5,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Times-Roman /Encoding /WinAnsiEncoding >>",
    );
    write_xref(&mut buf, &off);
    buf
}

#[test]
fn test_a_margin_note_or_figure_label_continues_no_hyphenated_word() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let opts = Default::default();
    let text = doc.extract_text(0).expect("text");
    assert!(!text.contains("handindex"), "a margin note continues no word: {text}");
    assert!(!text.contains("posix"), "a figure label continues no word: {text}");
    assert!(text.contains("middle of a sentence"), "a plain wrap still closes: {text}");
    assert!(text.contains("index"), "the note is kept: {text}");
    assert!(text.contains("handful of tools"), "the line is read before its note: {text}");
    // A note's marker alone under a broken word, then the note in small type:
    // the note is no part of the word.
    assert!(!text.contains("seaa note"), "a note continues no word: {text}");
    for (surface, out) in [
        ("markdown", doc.to_markdown(0, &opts).expect("markdown")),
        ("html", doc.to_html(0, &opts).expect("html")),
    ] {
        assert!(!out.contains("handindex"), "{surface}: {out}");
        assert!(!out.contains("posix"), "{surface}: {out}");
        assert!(!out.contains("seaa note"), "{surface}: {out}");
        assert!(out.contains("index"), "{surface}: {out}");
    }
}
