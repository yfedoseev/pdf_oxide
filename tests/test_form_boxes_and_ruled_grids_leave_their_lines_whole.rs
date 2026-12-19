//! Boxes and rules of a form around text that is no table. A box whose
//! heading runs across the gap between the page's columns reads its heading,
//! then its labels, then the next box, each once. A page drawn over a mesh
//! of more rule strokes than ordering takes reports them unused. On tagged
//! pages, a line running across the edges of boxed fields, and a paragraph
//! line across where a ruled grid's columns part, read whole, once and in
//! no table.

mod common;

use common::sized_page;
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

fn run(x: f32, y: f32, size: f32, text: &str) -> String {
    let text = text.replace('(', "\\(").replace(')', "\\)");
    format!("BT /F1 {size} Tf 1 0 0 1 {x} {y} Tm ({text}) Tj ET\n")
}

/// A column of fields at the left beside a column of directions at the
/// right; two confirmations side by side; a row of signatures; then two
/// boxes across the page, each a heading in a band ruled across the page
/// over a label on each side.
fn form(under: &str) -> Vec<u8> {
    let mut c = String::from(under);
    for k in 0..12 {
        c += &run(40.0, 700.0 - 24.0 * k as f32, 8.0, &format!("BOX {k} (name of the boat)"));
        c += &run(
            322.0,
            700.0 - 9.0 * k as f32,
            8.0,
            "Write clearly in black ink and keep a copy for",
        );
    }
    for k in 0..4 {
        let y = 420.0 - 9.0 * k as f32;
        c += &run(40.0, y, 8.0, &format!("I confirm line {k} of the owner statement"));
        if k < 3 {
            c += &run(322.0, y, 8.0, &format!("Keeper confirms line {k} of the record"));
        }
    }
    for (x, t) in [
        (40.0, "SIGNATURE"),
        (238.0, "DATE"),
        (322.0, "SIGNATURE"),
        (500.0, "DATE"),
    ] {
        c += &run(x, 380.0, 8.0, t);
    }
    for (x, y, t) in [
        (133.0, 350.0, "PART 2"),
        (188.0, 350.0, "(TO BE FILLED IN BY OWNER OR KEEPER)"),
        (40.0, 338.0, "BERTH NAME"),
        (322.0, 338.0, "BERTH STREET"),
        (160.0, 300.0, "PART 3"),
        (215.0, 300.0, "(TO BE FILLED IN BY THE YARD KEEPER)"),
        (40.0, 288.0, "YARD NAME"),
        (322.0, 288.0, "YARD CODE"),
    ] {
        c += &run(x, y, 8.0, t);
    }
    c += "0.5 w 36 361 m 577 361 l S 36 347 m 577 347 l S 36 311 m 577 311 l S 36 297 m 577 297 l S\n";
    sized_page(&c, (612.0, 792.0), "", "", &[])
}

fn flat(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[test]
fn test_a_heading_spanning_a_form_box_reads_before_its_labels() {
    let doc = PdfDocument::from_bytes(form("")).expect("open");
    let opts = ConversionOptions::default();
    for (surface, out) in [
        ("text", doc.extract_text(0).expect("text")),
        ("md", doc.to_markdown(0, &opts).expect("md")),
        ("html", doc.to_html(0, &opts).expect("html")),
    ] {
        let f = flat(&out);
        let at = |n: &str| f.find(n).unwrap_or_else(|| panic!("{surface}: {n}: {out}"));
        let order = [
            "PART 2",
            "BERTH NAME",
            "BERTH STREET",
            "PART 3",
            "YARD NAME",
            "YARD CODE",
        ];
        for w in order.windows(2) {
            assert!(at(w[0]) < at(w[1]), "{surface}: {} before {}: {out}", w[0], w[1]);
        }
        for n in order {
            assert_eq!(f.matches(n).count(), 1, "{surface}: {n} once: {out}");
        }
        let left: Vec<String> = (0..4)
            .map(|k| format!("I confirm line {k} of the owner statement"))
            .collect();
        assert!(f.contains(&left.join(" ")), "{surface}: the left paragraph whole: {out}");
    }
}

#[test]
fn test_a_mesh_of_more_rules_than_ordering_takes_is_reported_unused() {
    let mut mesh = String::from("0.1 w\n");
    for k in 0..20_100 {
        let (x, y) = (4 + (k % 75) * 8, 4 + k / 75);
        mesh.push_str(&format!("{x} {y} m {} {y} l S\n", x + 6));
    }
    let doc = PdfDocument::from_bytes(form(&mesh)).expect("open");
    let text = doc.extract_text(0).expect("text");
    assert!(text.contains("PART 2"), "{text}");
    assert!(
        doc.structured_warnings()
            .iter()
            .any(|w| w.message.contains("rules not used to order its text")),
        "{:?}",
        doc.structured_warnings()
    );
}

/// A tagged page: `drawing` first, then each of `runs` as the marked
/// content of one span of a single paragraph.
fn tagged(drawing: &str, runs: &[String]) -> Vec<u8> {
    let mut c = String::from(drawing);
    for (i, r) in runs.iter().enumerate() {
        c += &format!("/Span <</MCID {i}>> BDC {r}EMC\n");
    }
    let n = runs.len();
    let spans: String = (0..n).map(|i| format!("{} 0 R ", 9 + i)).collect();
    let mut extra = vec![
        "<< /Type /StructTreeRoot /K [7 0 R] /ParentTree 8 0 R >>".to_string(),
        "<< /Type /StructElem /S /P /P 6 0 R /Pg 3 0 R /K [".to_string() + &spans + "] >>",
        format!("<< /Nums [0 [{spans}]] >>"),
    ];
    for i in 0..n {
        extra.push(format!("<< /Type /StructElem /S /Span /P 7 0 R /Pg 3 0 R /K {i} >>"));
    }
    sized_page(
        &c,
        (612.0, 792.0),
        "/StructParents 0",
        "/StructTreeRoot 6 0 R /MarkInfo << /Marked true >>",
        &extra,
    )
}

fn markdown(pdf: Vec<u8>) -> String {
    PdfDocument::from_bytes(pdf)
        .expect("open")
        .to_markdown(0, &ConversionOptions::default())
        .expect("md")
}

#[test]
fn test_a_tagged_line_across_form_boxes_reads_whole_once() {
    let boxes =
        "0.5 w 72 680 120 30 re S 192 680 120 30 re S 312 680 120 30 re S 432 680 120 30 re S\n";
    let first = "Please hand this voucher to the ";
    let second = "harbour office before you leave the ";
    let x2 = 72.0 + common::text_pages::width(first, 9.0);
    let x3 = x2 + common::text_pages::width(second, 9.0);
    let runs = vec![
        run(72.0, 740.0, 12.0, "Harbour fee voucher"),
        run(76.0, 700.0, 9.0, "Boat name"),
        run(196.0, 700.0, 9.0, "Berth"),
        run(316.0, 700.0, 9.0, "Nights"),
        run(436.0, 700.0, 9.0, "Fee"),
        run(72.0, 664.0, 9.0, first.trim_end()),
        run(x2, 664.0, 9.0, second.trim_end()),
        run(x3, 664.0, 9.0, "quay with your boat."),
    ];
    let md = markdown(tagged(boxes, &runs));
    assert!(
        !md.lines()
            .any(|l| l.trim_start().starts_with('|') && l.contains("voucher to the")),
        "{md}"
    );
    assert_eq!(
        flat(&md)
            .matches("hand this voucher to the harbour office before you leave the quay")
            .count(),
        1,
        "{md}"
    );
}

#[test]
fn test_a_ruled_grid_parting_a_tagged_line_is_no_table() {
    let grid = "0.5 w 440 700 m 540 700 l S 440 680 m 540 680 l S 440 660 m 540 660 l S \
                440 660 m 440 700 l S 490 660 m 490 700 l S 540 660 m 540 700 l S\n";
    let runs = vec![
        run(72.0, 686.0, 9.0, "36 Rent paid for the boat shed . . . . . . . . . . . . . ."),
        run(444.0, 686.0, 9.0, "120"),
        run(72.0, 666.0, 9.0, "Add the cost of new ropes and the cost of painting the hull, then write the"),
        run(
            72.0,
            654.0,
            9.0,
            "total of all the costs in the box beside these notes . . . . . . . . . . . . . . .  37",
        ),
        run(72.0, 636.0, 9.0, "38 Projected fees for the next season . . . . . . . . ."),
        run(444.0, 636.0, 9.0, "90"),
    ];
    let md = markdown(tagged(grid, &runs));
    assert!(!md.lines().any(|l| l.trim_start().starts_with('|')), "{md}");
    let f = flat(&md);
    let line = f.find("beside these notes").expect("the line");
    let next = f.find("38 Projected").expect("the next line");
    assert!(line < next, "{md}");
}
