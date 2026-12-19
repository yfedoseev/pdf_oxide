//! A register summary ruled cell by cell is one table with every column.
//!
//! A data sheet's register summary boxes every cell: each register is two
//! sub-rows (its high and low byte), its address, name, reset value and
//! access span both, and a run of reserved bits is one cell across several
//! bit columns. Each vertical rule is drawn a row at a time, ending on the
//! row rules; the row rules run on to the table's edge past the outermost
//! vertical rules, where the address and access columns stand with no
//! frame. Read as a grid of closed cells, the table came apart: every row
//! rule looked like a section divider, the open outer columns were left
//! out, and the spanning cells split the grid into fragments.
//! The page: three registers of two sub-rows, thirteen columns.
//! Expected: one table; each register's address starts a row of it, with its
//! name, reset value and access; every cell's text once.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// Column boundaries: Reg | Name | Bits | Bit 7 … Bit 0 | Reset | RW. The
/// outermost two are where the row rules end; no vertical rule is drawn
/// there.
const XS: [f32; 14] = [
    54.0, 95.0, 160.0, 200.0, 240.0, 280.0, 320.0, 360.0, 400.0, 440.0, 480.0, 520.0, 558.0, 578.0,
];
const ROW: f32 = 14.0;
const TOP: f32 = 700.0;

struct Register {
    address: &'static str,
    name: &'static str,
    reset: &'static str,
    access: &'static str,
    /// Each sub-row's bit cells: (first bit column, columns spanned, text).
    bits: [&'static [(usize, usize, &'static str)]; 2],
}

const REGISTERS: [Register; 3] = [
    Register {
        address: "0x008",
        name: "CHIP_ID",
        reset: "0x00C6",
        access: "R",
        bits: [&[(0, 8, "VERSION")], &[(0, 8, "CHIP_ID_LOW")]],
    },
    Register {
        address: "0x00F",
        name: "SYS_CTL",
        reset: "0x0000",
        access: "R/W",
        bits: [
            &[(0, 6, "RESERVED"), (6, 1, "ALT_CLK"), (7, 1, "LFOSC")],
            &[(0, 1, "SW_RST"), (1, 7, "RESERVED")],
        ],
    },
    Register {
        address: "0x010",
        name: "OPMODE",
        reset: "0x0000",
        access: "R/W",
        bits: [
            &[(0, 8, "RESERVED")],
            &[(0, 7, "RESERVED"), (7, 1, "OP_MODE")],
        ],
    },
];

fn page() -> Vec<u8> {
    let mut c = String::from("0.5 w\n");
    let text = |c: &mut String, t: &str, x: f32, y: f32| {
        c.push_str(&format!("BT /F1 6 Tf {} {} Td ({t}) Tj ET\n", x + 2.0, y));
    };
    // The vertical rules of a row, drawn a row at a time: the inner column
    // boundaries the row's cells draw, never the outermost two.
    let vertical = |c: &mut String, x: f32, top: f32, bottom: f32| {
        c.push_str(&format!("{x} {bottom} m {x} {top} l S\n"));
    };
    let mut top = TOP;
    // A row rule across the whole table at the top.
    c.push_str(&format!("{} {top} m {} {top} l S\n", XS[0], XS[13]));
    for r in &REGISTERS {
        let mid = top - ROW;
        let bottom = top - 2.0 * ROW;
        // Address, name, reset and access span both sub-rows: their
        // boundaries run the register's whole height.
        for x in [XS[1], XS[2], XS[11], XS[12]] {
            vertical(&mut c, x, top, mid);
            vertical(&mut c, x, mid, bottom);
        }
        // The rule between the sub-rows runs from the bits column to the
        // reset column only.
        c.push_str(&format!("{} {mid} m {} {mid} l S\n", XS[2], XS[11]));
        // Bits column and the bit cells' own sides, a sub-row at a time.
        for (k, cells) in r.bits.iter().enumerate() {
            let (t, b) = if k == 0 { (top, mid) } else { (mid, bottom) };
            vertical(&mut c, XS[3], t, b);
            for &(first, span, _) in cells.iter() {
                vertical(&mut c, XS[3 + first + span], t, b);
            }
            text(&mut c, if k == 0 { "[15:8]" } else { "[7:0]" }, XS[2], b + 4.0);
            for &(first, span, label) in cells.iter() {
                let _ = span;
                text(&mut c, label, XS[3 + first], b + 4.0);
            }
        }
        text(&mut c, r.address, XS[0], mid - 3.0);
        text(&mut c, r.name, XS[1], mid - 3.0);
        text(&mut c, r.reset, XS[11], mid - 3.0);
        text(&mut c, r.access, XS[12], mid - 3.0);
        c.push_str(&format!("{} {bottom} m {} {bottom} l S\n", XS[0], XS[13]));
        top = bottom;
    }
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{c}endstream", c.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_string(),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    pdf.extend_from_slice(b"xref\n0 6\n0000000000 65535 f \n");
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

#[test]
fn test_a_register_summary_ruled_cell_by_cell_is_one_table() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let tables = doc.extract_tables(0).expect("tables");
    assert_eq!(tables.len(), 1, "one table: {tables:?}");
    for r in &REGISTERS {
        let row = tables[0]
            .rows
            .iter()
            .find(|row| row.cells.first().is_some_and(|c| c.text == r.address))
            .unwrap_or_else(|| panic!("{} starts a row: {:?}", r.address, tables[0].rows));
        for want in [r.name, r.reset, r.access] {
            assert!(row.cells.iter().any(|c| c.text == want), "{want} in {}'s row", r.address);
        }
    }
    let md = doc
        .to_markdown(0, &ConversionOptions::default())
        .expect("markdown");
    for r in &REGISTERS {
        assert!(
            md.lines()
                .any(|l| l.starts_with(&format!("| {} |", r.address))),
            "{} starts a markdown table row: {md}",
            r.address
        );
    }
    for word in [
        "VERSION",
        "CHIP_ID_LOW",
        "SYS_CTL",
        "ALT_CLK",
        "LFOSC",
        "SW_RST",
        "OP_MODE",
    ] {
        assert_eq!(md.matches(word).count(), 1, "`{word}` once: {md}");
    }
}
