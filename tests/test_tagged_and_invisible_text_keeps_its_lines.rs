//! Tagged and invisible text keeps its lines: a tagged paragraph line is
//! read under its heading in structure order, a tagged line whose runs are
//! stitched across a gutter keeps every marked-content sequence, and on a
//! scanned page's invisible text layer a word that meets the next line's
//! words stays on its own line; a label turned up the margin is read after
//! the page, and leaves a paragraph beside a figure whole.
//!
//! Every page is built by hand: plain words at round places.

mod common;

use common::run_page::{before, read, reads, word_at, words};
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// A one-page tagged PDF drawn by `content` in Helvetica (`/F1`): each
/// element is (structure type, its marked-content ids, its `/ActualText`),
/// all children of one `Document`, in the order given.
fn tagged_pdf(content: &str, elems: &[(&str, &[u32], Option<&str>)]) -> Vec<u8> {
    let mut objs: Vec<String> = vec![
        String::new(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".into(),
        String::new(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>".into(),
    ];
    let root = objs.len() + 1;
    let doc = root + 1;
    let first = doc + 1;
    let kids: String = (0..elems.len())
        .map(|i| format!("{} 0 R ", first + i))
        .collect();
    objs.push(format!(
        "<< /Type /StructTreeRoot /K [{doc} 0 R] /ParentTree {} 0 R >>",
        first + elems.len()
    ));
    objs.push(format!("<< /Type /StructElem /S /Document /P {root} 0 R /K [{kids}] >>"));
    let max_mcid = elems
        .iter()
        .flat_map(|e| e.1.iter())
        .copied()
        .max()
        .unwrap_or(0) as usize;
    let mut parents = vec![String::from("null"); max_mcid + 1];
    for (i, (tag, mcids, actual)) in elems.iter().enumerate() {
        let k: String = mcids.iter().map(|m| format!("{m} ")).collect();
        let actual = actual
            .map(|t| format!(" /ActualText ({t})"))
            .unwrap_or_default();
        objs.push(format!(
            "<< /Type /StructElem /S /{tag} /P {doc} 0 R /Pg 3 0 R /K [{k}]{actual} >>"
        ));
        for m in mcids.iter() {
            parents[*m as usize] = format!("{} 0 R", first + i);
        }
    }
    objs.push(format!("<< /Nums [0 [{}]] >>", parents.join(" ")));
    objs[0] = format!(
        "<< /Type /Catalog /Pages 2 0 R /MarkInfo << /Marked true >> /StructTreeRoot {root} 0 R >>"
    );
    objs[2] = "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /StructParents 0 \
               /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>"
        .into();
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objs.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    let n = objs.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

/// A marked-content sequence showing `text` at (`x`, `y`) in 10 pt.
fn marked(tag: &str, mcid: u32, x: f32, y: f32, text: &str) -> String {
    format!("/{tag} << /MCID {mcid} >> BDC BT /F1 10 Tf {x} {y} Td ({text}) Tj ET EMC\n")
}

fn surfaces(pdf: Vec<u8>) -> Vec<(&'static str, String)> {
    let doc = PdfDocument::from_bytes(pdf).expect("open");
    let opts = ConversionOptions::default();
    vec![
        ("text", doc.extract_text(0).expect("text")),
        ("md", doc.to_markdown(0, &opts).expect("md")),
        ("html", doc.to_html(0, &opts).expect("html")),
    ]
}

#[test]
fn test_a_tagged_line_is_read_under_its_heading_before_a_ruled_block_below() {
    // A form page: a heading over a line with its number, ruled boxes for
    // the entries, and below them a ruled block, all tagged in page order.
    let mut c = String::new();
    c += &marked("H1", 0, 72.0, 720.0, "Part 2 Boat licence");
    c += &marked("P", 1, 72.0, 700.0, "Line 7 Length of the boat in metres 12");
    c += "0.5 w 72 640 200 40 re S 300 640 200 40 re S\n";
    c += &marked("P", 2, 80.0, 660.0, "Owner name");
    c += &marked("P", 3, 308.0, 660.0, "Mooring place");
    c += "72 520 428 80 re S\n";
    c += &marked("P", 4, 80.0, 580.0, "Prepared by the harbour office");
    c += &marked("P", 5, 80.0, 560.0, "Date and signature");
    let elems: [(&str, &[u32], Option<&str>); 6] = [
        ("H1", &[0], None),
        ("P", &[1], None),
        ("P", &[2], None),
        ("P", &[3], None),
        ("P", &[4], None),
        ("P", &[5], None),
    ];
    for (surface, out) in surfaces(tagged_pdf(&c, &elems)) {
        assert!(
            before(&out, "Boat licence", "Line 7 Length")
                && before(&out, "boat in metres 12", "Prepared by the harbour"),
            "{surface}: the line is read under its heading:\n{out}"
        );
    }
}

#[test]
fn test_a_tagged_line_stitched_across_a_gutter_keeps_every_sequence() {
    // A two-column page; one line's runs, each its own sequence and each a
    // span whose replacement text is its own text, cross the gutter.
    let mut c = String::new();
    let mut elems: Vec<(&str, Vec<u32>, Option<&str>)> = Vec::new();
    let left = ["Pack a coat and a hat", "for the walk up the hill,"];
    let right = ["Take water and some bread", "and a map of the paths."];
    let mut mcid = 0;
    for (i, (l, r)) in left.iter().zip(right.iter()).enumerate() {
        let y = 700.0 - 13.0 * i as f32;
        c += &marked("P", mcid, 72.0, y, l);
        c += &marked("P", mcid + 1, 320.0, y, r);
        elems.push(("P", vec![mcid], None));
        elems.push(("P", vec![mcid + 1], None));
        mcid += 2;
    }
    let pieces = ["Boots,", " ", "gloves, scarves and a warm jumper"];
    let mut x = 200.0;
    for p in pieces {
        c += &marked("Span", mcid, x, 660.0, p);
        elems.push(("Span", vec![mcid], Some(p)));
        mcid += 1;
        x += common::text_pages::width(p, 10.0);
    }
    let refs: Vec<(&str, &[u32], Option<&str>)> = elems
        .iter()
        .map(|(t, m, a)| (*t, m.as_slice(), *a))
        .collect();
    for (surface, out) in surfaces(tagged_pdf(&c, &refs)) {
        assert!(
            reads(&out, "Boots gloves scarves and a warm jumper"),
            "{surface}: every piece of the line is kept:\n{out}"
        );
    }
}

#[test]
fn test_a_word_meeting_the_next_lines_words_on_an_invisible_layer_stays_on_its_line() {
    // A scanned page's invisible text layer set word by word, each word on
    // its line's baseline and scaled to its width, lines closer than their
    // size; one word of the first line begins where a word of the second
    // line ends. The scan is drawn over the whole page afterwards.
    let mut page = String::from("mode\t3\n");
    let first = [
        (72.0, 100.0, "Green"),
        (110.0, 100.0, "and"),
        (136.0, 112.0, "Meadows,"),
        (196.0, 100.0, "hill"),
        (226.0, 100.0, "path"),
    ];
    let second = [
        (72.0, 100.0, "mill"),
        (104.0, 100.0, "on"),
        (124.0, 100.0, "the"),
        (150.0, 100.0, "Stone"),
        (204.0, 100.0, "Bridge"),
    ];
    for (x, tz, w) in first {
        page += &format!("R0\t12\t{tz}\t{x}\t700\t{w}\n");
    }
    for (x, tz, w) in second {
        page += &format!("R0\t13\t{tz}\t{x}\t690\t{w}\n");
    }
    page += "img\t0\t0\t612\t792\n";
    for surface in ["text", "md", "html"] {
        let out = read(&page, surface);
        assert!(
            reads(&out, "Green and Meadows hill path"),
            "{surface}: the word stays on its line:\n{out}"
        );
        assert!(reads(&out, "mill on the Stone Bridge"), "{surface}:\n{out}");
    }
}

/// A page with a label turned up its left margin and a paragraph set beside
/// a figure whose labels are single letters.
fn turned_label_page() -> String {
    let mut c = String::new();
    c += "BT /F1 9 Tf 0 1 -1 0 40 300 Tm (Draft copy for the village newsletter) Tj ET\n";
    // The paragraph, justified to 208 points, stops some fifteen points
    // short of the figure.
    for (i, l) in TURNED_PAGE_PARAGRAPH.iter().enumerate() {
        let scale = 100.0 * 208.0 / common::text_pages::width(l, 10.0);
        c += &format!("BT /F1 10 Tf {scale:.2} Tz 108 {} Td ({l}) Tj ET\n", 700 - 11 * i);
    }
    // The figure: a small title level with the paragraph's second line,
    // then single-letter labels with small marks beside some of them.
    c += "BT /F1 7.4 Tf 331 690 Td (Inlet side) Tj ET\n";
    c += "BT /F1 7.4 Tf 448 690 Td (Outlet side) Tj ET\n";
    c += "0.5 w 335 600 160 80 re S\n";
    for (x, y, l) in [
        (382, 656, "g"),
        (392, 670, "y"),
        (478, 667, "c"),
        (482, 659, "e"),
        (420, 645, "k"),
        (350, 632, "m"),
        (460, 625, "p"),
        (400, 612, "s"),
    ] {
        c += &format!("BT /F1 8 Tf {x} {y} Td ({l}) Tj ET\n");
        c += &format!("BT /F1 6 Tf {} {} Td (-) Tj ET\n", x + 5, y);
    }
    for (i, l) in [
        "Below the figure the text runs across the whole page as one wide line of prose.",
        "It tells how the children clean the pond each spring with the help of parents.",
    ]
    .iter()
    .enumerate()
    {
        c += &format!("BT /F1 10 Tf 108 {} Td ({l}) Tj ET\n", 560 - 11 * i);
    }
    c
}

/// The paragraph set beside the figure, top to bottom.
const TURNED_PAGE_PARAGRAPH: [&str; 9] = [
    "The pond behind the school is fed by",
    "a small stream that runs down from the",
    "beech wood and leaves by a pipe under",
    "the lane to the river below the mill.",
    "In spring the frogs come to lay their",
    "eggs in the shallow end near the reeds,",
    "and the children count them each week.",
    "By June the tadpoles have grown legs and",
    "the first young frogs climb onto the bank.",
];

#[test]
#[ignore = "open: single-letter figure labels beside a paragraph are read between its lines on a page with a turned margin label"]
fn test_a_turned_margin_label_is_read_after_a_paragraph_kept_free_of_figure_labels() {
    let pdf = common::one_page(&turned_label_page());
    // The Markdown and HTML surfaces order the page with the label on it
    // and read the label last. Each paragraph line reads whole and in
    // order, and no single-letter figure label is read between two of
    // them; the figure's title, level with a line, may share its row.
    for (surface, out) in surfaces(pdf).into_iter().filter(|(s, _)| *s != "text") {
        let have = words(&out);
        let mut at = Vec::new();
        for line in TURNED_PAGE_PARAGRAPH {
            let n = word_at(&out, line)
                .unwrap_or_else(|| panic!("{surface}: the line {line:?} reads whole:\n{out}"));
            at.push(n);
        }
        assert!(
            at.windows(2).all(|w| w[0] < w[1]),
            "{surface}: the lines keep their order:\n{out}"
        );
        let (first, last) = (at[0], *at.last().unwrap());
        let woven = have[first..last]
            .iter()
            .any(|w| ["g", "y", "c", "e", "k", "m", "p", "s"].contains(&w.as_str()));
        assert!(!woven, "{surface}: a figure label is read inside the paragraph:\n{out}");
        assert!(
            before(&out, "onto the bank", "Draft copy for the village"),
            "{surface}: the turned label is read after the page:\n{out}"
        );
    }
}
